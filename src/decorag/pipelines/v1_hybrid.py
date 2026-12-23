"""Week 2 v1 Hybrid RAG Baseline.

Upgrades over v0 Naive RAG:
- Markdown table/heading-aware parser + SHA-256 ChecksumSyncTracker
- Pre-retrieval ACL enforcement (tenant_id + user_role)
- Static Hybrid Search (BM25 + dense embeddings via RRF k=60, alpha=0.5)
- Lightweight reranking

Still lacks: Q-RRF, SPODEG partial-order conflict guard, 4-CRC abstention, prompt-injection firewall.
"""

from __future__ import annotations

import time

from decorag.ingestion.parser import ChecksumSyncTracker, parse_document_structured
from decorag.pipelines.base import BaseRAGPipeline
from decorag.providers.embeddings import BaseEmbedder
from decorag.providers.llm import BaseLLM
from decorag.retrieval.qrrf import fuse_rrf, rerank_candidates
from decorag.schemas import (
    EpistemicAction,
    EvidenceChunk,
    PipelineResponse,
    QueryRequest,
    SourceDocument,
)
from decorag.storage.memory import MemoryVectorStore
from decorag.telemetry import trace_stage

V1_SYSTEM_PROMPT = (
    "You are a precise enterprise assistant. Answer the user's question strictly using the provided context."
)


class V1HybridRAGPipeline(BaseRAGPipeline):
    """v1 Production Hybrid Baseline (Tables + Checksum Sync + Static RRF + ACL + Rerank)."""

    def __init__(
        self,
        embedder: BaseEmbedder,
        llm: BaseLLM,
        store: MemoryVectorStore,
        rrf_k: int = 60,
        rerank_pool: int = 20,
        neural_reranker: object | None = None,
    ) -> None:
        self.name = "v1_hybrid"
        self._embedder = embedder
        self._llm = llm
        self._store = store
        self._rrf_k = rrf_k
        self._rerank_pool = rerank_pool
        self._neural_reranker = neural_reranker
        self._sync = ChecksumSyncTracker()

    def index_documents(self, documents: list[SourceDocument]) -> int:
        to_reindex, stale_ids = self._sync.diff(documents)
        if stale_ids:
            self._store.delete_by_doc_ids(set(stale_ids))
        if to_reindex:
            new_chunks: list[EvidenceChunk] = []
            for doc in to_reindex:
                new_chunks.extend(parse_document_structured(doc))
            embeddings = self._embedder.embed_texts([c.text for c in new_chunks])
            self._store.add_chunks(new_chunks, embeddings)
        return self._store.count()

    def query(self, request: QueryRequest) -> PipelineResponse:
        total_start = time.perf_counter()
        timings: dict[str, float] = {}

        with trace_stage("embed_query", timings):
            q_vec = self._embedder.embed_query(request.query)

        with trace_stage("hybrid_retrieve", timings):
            dense_hits = self._store.dense_search(
                query_embedding=q_vec,
                top_k=self._rerank_pool,
                tenant_id=request.tenant_id,
                user_role=request.user_role,
                enforce_acl=True,
            )
            bm25_hits = self._store.bm25_search(
                query=request.query,
                top_k=self._rerank_pool,
                tenant_id=request.tenant_id,
                user_role=request.user_role,
                enforce_acl=True,
            )
            fused = fuse_rrf(
                dense_results=dense_hits,
                bm25_results=bm25_hits,
                alpha=0.50,
                k=self._rrf_k,
                use_status_prior=False,
                top_n=self._rerank_pool,
            )

        with trace_stage("rerank", timings):
            df, n_chunks = self._store.document_frequencies()
            reranked = rerank_candidates(
                query=request.query,
                candidates=fused,
                df=df,
                num_chunks=n_chunks,
                top_k=max(10, request.top_k),
                neural_reranker=self._neural_reranker,
            )

        if not reranked:
            total_ms = (time.perf_counter() - total_start) * 1000.0
            return PipelineResponse(
                query_id=request.query_id,
                query=request.query,
                pipeline_name=self.name,
                action=EpistemicAction.ABSTAIN,
                answer="No authorized documents matched your query.",
                retrieved=[],
                latency_ms=total_ms,
                stage_latencies_ms=timings,
            )

        top_ctx = reranked[: min(3, request.top_k)]
        context_block = "\n\n".join(
            f"[{item.chunk.doc_id}] {item.chunk.text}" for item in top_ctx
        )
        user_prompt = f"QUESTION: {request.query}\n\nCONTEXT:\n{context_block}"

        with trace_stage("generate", timings):
            llm_res = self._llm.generate(
                system_prompt=V1_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.0,
            )

        total_ms = (time.perf_counter() - total_start) * 1000.0
        return PipelineResponse(
            query_id=request.query_id,
            query=request.query,
            pipeline_name=self.name,
            action=EpistemicAction.ANSWER,
            answer=llm_res.text,
            retrieved=reranked,
            frontier_chunk_ids=[item.chunk.chunk_id for item in top_ctx],
            latency_ms=total_ms,
            stage_latencies_ms=timings,
            prompt_tokens=llm_res.prompt_tokens,
            completion_tokens=llm_res.completion_tokens,
            estimated_cost_usd=llm_res.estimated_cost_usd,
        )
