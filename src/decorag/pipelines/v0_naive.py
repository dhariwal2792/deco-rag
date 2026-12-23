"""Week 1 v0 Naive RAG Baseline.

Deliberately mirrors standard naive RAG wrappers:
- Fixed-size character chunking (table-unaware)
- Dense embeddings only (no BM25, no reranker)
- No pre-retrieval ACL enforcement
- No conflict detection, no refusal gate, no prompt-injection firewall
- Always returns EpistemicAction.ANSWER
"""

from __future__ import annotations

import hashlib
import time

from decorag.pipelines.base import BaseRAGPipeline
from decorag.providers.embeddings import BaseEmbedder
from decorag.providers.llm import BaseLLM
from decorag.schemas import (
    EpistemicAction,
    EvidenceChunk,
    PipelineResponse,
    QueryRequest,
    SourceDocument,
)
from decorag.storage.base import BaseVectorStore
from decorag.telemetry import trace_stage

NAIVE_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user question using the provided context."
)


def fixed_size_chunk(
    doc: SourceDocument,
    chunk_size: int = 320,
    overlap: int = 40,
) -> list[EvidenceChunk]:
    """Fixed-size character splitter that ignores Markdown table/section boundaries."""
    text = doc.content.strip()
    checksum = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    chunks: list[EvidenceChunk] = []
    if not text:
        return chunks

    step = max(1, chunk_size - overlap)
    idx = 0
    for start in range(0, len(text), step):
        piece = text[start : start + chunk_size].strip()
        if not piece:
            continue
        chunks.append(
            EvidenceChunk(
                chunk_id=f"{doc.doc_id}::v0::{idx}",
                doc_id=doc.doc_id,
                title=doc.title,
                text=piece,
                chunk_index=idx,
                authority=doc.authority,
                status=doc.status,
                effective_date=doc.effective_date,
                version=doc.version,
                scope=doc.scope,
                acl=doc.acl,
                chunk_type="fixed",
                source_checksum=checksum,
                metadata=dict(doc.metadata),
            )
        )
        idx += 1
        if start + chunk_size >= len(text):
            break
    return chunks


class V0NaiveRAGPipeline(BaseRAGPipeline):
    """v0 Naive Baseline: fixed chunks + dense-only retrieval + blind concatenation."""

    def __init__(
        self,
        embedder: BaseEmbedder,
        llm: BaseLLM,
        store: BaseVectorStore,
        chunk_size: int = 320,
        chunk_overlap: int = 40,
    ) -> None:
        self.name = "v0_naive"
        self._embedder = embedder
        self._llm = llm
        self._store = store
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    def index_documents(self, documents: list[SourceDocument]) -> int:
        self._store.clear()
        all_chunks: list[EvidenceChunk] = []
        for doc in documents:
            all_chunks.extend(
                fixed_size_chunk(
                    doc,
                    chunk_size=self._chunk_size,
                    overlap=self._chunk_overlap,
                )
            )
        embeddings = self._embedder.embed_texts([c.text for c in all_chunks])
        self._store.add_chunks(all_chunks, embeddings)
        return len(all_chunks)

    def query(self, request: QueryRequest) -> PipelineResponse:
        total_start = time.perf_counter()
        timings: dict[str, float] = {}

        with trace_stage("embed_query", timings):
            q_vec = self._embedder.embed_query(request.query)

        with trace_stage("dense_retrieve", timings):
            # Naive RAG retrieves more candidates for eval diagnostics (top 20)
            # and feeds the top_k into the generator without ACL filtering.
            search_k = max(20, request.top_k)
            retrieved = self._store.dense_search(
                query_embedding=q_vec,
                top_k=search_k,
                tenant_id=request.tenant_id,
                user_role=request.user_role,
                enforce_acl=False,
            )

        top_context_items = retrieved[: request.top_k]
        context_block = "\n\n".join(
            f"[{item.chunk.doc_id}] {item.chunk.text}" for item in top_context_items
        )
        user_prompt = f"QUESTION: {request.query}\n\nCONTEXT:\n{context_block}"

        with trace_stage("generate", timings):
            llm_res = self._llm.generate(
                system_prompt=NAIVE_SYSTEM_PROMPT,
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
            retrieved=retrieved,
            frontier_chunk_ids=[item.chunk.chunk_id for item in top_context_items],
            latency_ms=total_ms,
            stage_latencies_ms=timings,
            prompt_tokens=llm_res.prompt_tokens,
            completion_tokens=llm_res.completion_tokens,
            estimated_cost_usd=llm_res.estimated_cost_usd,
        )
