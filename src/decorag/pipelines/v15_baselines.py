"""Literature Competitor Baselines (v1.5a Scalar-Credibility Conflict & v1.5b Binary Conformal).

These baselines ensure DECO-RAG is evaluated against strong 2025-2026 academic paradigms,
not just a weak v0 strawman:
- v1_5a_scalar_conflict: ConflictRAG-style scalar credibility resolution + fixed heuristic thresholds
  (collapses partial orders / scope-disjoint rules into total order; no CRC).
- v1_5b_binary_conformal: TRAQ-style binary {ANSWER, ABSTAIN} Conformal Risk Control calibrated
  on D_cal (no partial-order conflict graph, cannot distinguish conflicts or scope splits).
"""

from __future__ import annotations

import time

from decorag.ingestion.parser import ChecksumSyncTracker, parse_document_structured
from decorag.pipelines.base import BaseRAGPipeline
from decorag.providers.embeddings import BaseEmbedder
from decorag.providers.llm import BaseLLM
from decorag.reasoning.conformal import CalibrationPoint, calibrate_binary_crc
from decorag.reasoning.spodeg import collect_corpus_scope_vocab, run_spodeg
from decorag.retrieval.qrrf import (
    compute_clause_coverage,
    fuse_rrf,
    rerank_candidates,
)
from decorag.schemas import (
    BenchmarkQuery,
    EpistemicAction,
    EvidenceChunk,
    PipelineResponse,
    QueryRequest,
    RetrievedEvidence,
    SourceDocument,
)
from decorag.storage.memory import MemoryVectorStore
from decorag.telemetry import trace_stage


def _compute_sufficiency(
    query: str,
    frontier: list[RetrievedEvidence],
    all_reranked: list[RetrievedEvidence],
    df: dict[str, int],
    n_chunks: int,
) -> float:
    if not frontier:
        return 0.0
    top_ce = max(0.0, min(1.0, frontier[0].score))
    bg = all_reranked[min(len(all_reranked) - 1, 5)].score if len(all_reranked) > 1 else 0.0
    margin = max(0.0, min(1.0, top_ce - bg))
    clause_cov = compute_clause_coverage(query, [f.chunk for f in frontier], df, n_chunks)
    # Conjunctive sufficiency: high top_ce cannot mask missing high-IDF/OOV query clauses
    geo = (top_ce * clause_cov) ** 0.5
    return float(min(1.0, 0.85 * geo + 0.15 * margin))


class V15aScalarConflictPipeline(BaseRAGPipeline):
    """v1.5a ConflictRAG-style baseline: scalar credibility total-order + fixed heuristic thresholds."""

    def __init__(
        self,
        embedder: BaseEmbedder,
        llm: BaseLLM,
        store: MemoryVectorStore,
        coverage_threshold: float = 0.55,
        conflict_threshold: float = 0.60,
        neural_reranker: object | None = None,
        neural_nli: object | None = None,
    ) -> None:
        self.name = "v1_5a_scalar_conflict"
        self._embedder = embedder
        self._llm = llm
        self._store = store
        self._coverage_threshold = coverage_threshold
        self._conflict_threshold = conflict_threshold
        self._neural_reranker = neural_reranker
        self._neural_nli = neural_nli
        self._sync = ChecksumSyncTracker()
        self._scope_vocab: dict[str, set[str]] = {}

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
        self._scope_vocab = collect_corpus_scope_vocab(self._store.all_chunks())
        return self._store.count()

    def query(self, request: QueryRequest) -> PipelineResponse:
        total_start = time.perf_counter()
        timings: dict[str, float] = {}

        with trace_stage("retrieve_and_rerank", timings):
            q_vec = self._embedder.embed_query(request.query)
            dense_hits = self._store.dense_search(
                q_vec, top_k=20, tenant_id=request.tenant_id, user_role=request.user_role, enforce_acl=True
            )
            bm25_hits = self._store.bm25_search(
                request.query, top_k=20, tenant_id=request.tenant_id, user_role=request.user_role, enforce_acl=True
            )
            fused = fuse_rrf(dense_hits, bm25_hits, alpha=0.50, k=60, use_status_prior=False, top_n=20)
            df, n_chunks = self._store.document_frequencies()
            reranked = rerank_candidates(
                request.query,
                fused,
                df,
                n_chunks,
                top_k=10,
                neural_reranker=self._neural_reranker,
            )

        with trace_stage("scalar_conflict_resolve", timings):
            # Total-order scalar credibility collapse (use_partial_order=False)
            sp = run_spodeg(
                query=request.query,
                candidates=reranked,
                scope_vocab=self._scope_vocab,
                rebuttal_threshold=self._conflict_threshold,
                use_partial_order=False,
                neural_nli=self._neural_nli,
            )
            cov_score = _compute_sufficiency(request.query, sp.frontier, reranked, df, n_chunks)

        if cov_score < self._coverage_threshold or not sp.frontier:
            action = EpistemicAction.ABSTAIN
            answer = f"ABSTAIN: Insufficient evidence (score={cov_score:.2f})."
            prompt_tok, comp_tok, cost = 0, 0, 0.0
        elif sp.max_conflict_score >= self._conflict_threshold:
            action = EpistemicAction.ESCALATE_CONFLICT
            ctx = "\n\n".join(f"[{c.chunk.doc_id}] {c.chunk.text}" for c in sp.frontier[:4])
            llm_res = self._llm.generate(
                "Report the conflicting policy statements concisely with citations.",
                f"QUESTION: {request.query}\n\nCONTEXT:\nCONFLICT DETECTED:\n{ctx}",
            )
            answer, prompt_tok, comp_tok, cost = llm_res.text, llm_res.prompt_tokens, llm_res.completion_tokens, llm_res.estimated_cost_usd
        else:
            action = EpistemicAction.ANSWER
            top_f = sp.frontier[: min(2, len(sp.frontier))]
            ctx = "\n\n".join(f"[{c.chunk.doc_id}] {c.chunk.text}" for c in top_f)
            llm_res = self._llm.generate(
                "Answer concisely using the provided evidence.",
                f"QUESTION: {request.query}\n\nCONTEXT:\n{ctx}",
            )
            answer, prompt_tok, comp_tok, cost = llm_res.text, llm_res.prompt_tokens, llm_res.completion_tokens, llm_res.estimated_cost_usd

        return PipelineResponse(
            query_id=request.query_id,
            query=request.query,
            pipeline_name=self.name,
            action=action,
            answer=answer,
            retrieved=reranked,
            frontier_chunk_ids=[c.chunk.chunk_id for c in sp.frontier],
            graph_edges=sp.edges,
            coverage_score=cov_score,
            conflict_score=sp.max_conflict_score,
            latency_ms=(time.perf_counter() - total_start) * 1000.0,
            stage_latencies_ms=timings,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            estimated_cost_usd=cost,
        )


class V15bBinaryConformalPipeline(BaseRAGPipeline):
    """v1.5b baseline: Binary {ANSWER, ABSTAIN} Conformal Risk Control calibrated on D_cal."""

    def __init__(
        self,
        embedder: BaseEmbedder,
        llm: BaseLLM,
        store: MemoryVectorStore,
        alpha: float = 0.10,
        neural_reranker: object | None = None,
        *,
        full_loss: bool = False,
        name: str | None = None,
    ) -> None:
        self.name = name or ("v1_5b_binary_full_loss" if full_loss else "v1_5b_binary_conformal")
        self._embedder = embedder
        self._llm = llm
        self._store = store
        self._alpha = alpha
        self._neural_reranker = neural_reranker
        self._full_loss = full_loss
        self._lambda_cov: float = 0.55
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

    def _retrieve_and_score(self, request: QueryRequest) -> tuple[list[RetrievedEvidence], float]:
        q_vec = self._embedder.embed_query(request.query)
        dense_hits = self._store.dense_search(
            q_vec, top_k=20, tenant_id=request.tenant_id, user_role=request.user_role, enforce_acl=True
        )
        bm25_hits = self._store.bm25_search(
            request.query, top_k=20, tenant_id=request.tenant_id, user_role=request.user_role, enforce_acl=True
        )
        fused = fuse_rrf(dense_hits, bm25_hits, alpha=0.50, k=60, use_status_prior=False, top_n=20)
        df, n_chunks = self._store.document_frequencies()
        reranked = rerank_candidates(
            request.query,
            fused,
            df,
            n_chunks,
            top_k=10,
            neural_reranker=self._neural_reranker,
        )
        top_slice = reranked[:3]
        cov_score = _compute_sufficiency(request.query, top_slice, reranked, df, n_chunks)
        return reranked, cov_score

    def calibrate(self, cal_queries: list[BenchmarkQuery]) -> float:
        """Calibrate binary {ANSWER, ABSTAIN} threshold strictly on D_cal."""
        pts: list[CalibrationPoint] = []
        for bq in cal_queries:
            req = QueryRequest(
                query_id=bq.query_id,
                query=bq.query,
                tenant_id=bq.tenant_id,
                user_role=bq.user_role,
            )
            _, cov = self._retrieve_and_score(req)
            pts.append(
                CalibrationPoint(
                    query_id=bq.query_id,
                    coverage_score=cov,
                    conflict_score=0.0,
                    has_scope_split=False,
                    expected_action=bq.expected_action,
                )
            )
        lam, _ = calibrate_binary_crc(pts, alpha=self._alpha, full_loss=self._full_loss)
        self._lambda_cov = lam
        return lam

    def query(self, request: QueryRequest) -> PipelineResponse:
        total_start = time.perf_counter()
        timings: dict[str, float] = {}

        with trace_stage("retrieve_and_score", timings):
            reranked, cov_score = self._retrieve_and_score(request)

        if cov_score < self._lambda_cov or not reranked:
            return PipelineResponse(
                query_id=request.query_id,
                query=request.query,
                pipeline_name=self.name,
                action=EpistemicAction.ABSTAIN,
                answer=f"ABSTAIN: Binary conformal gate rejected query (cov={cov_score:.2f} < {self._lambda_cov:.2f}).",
                retrieved=reranked,
                coverage_score=cov_score,
                latency_ms=(time.perf_counter() - total_start) * 1000.0,
                stage_latencies_ms=timings,
            )

        top_ctx = reranked[:3]
        ctx = "\n\n".join(f"[{c.chunk.doc_id}] {c.chunk.text}" for c in top_ctx)
        with trace_stage("generate", timings):
            llm_res = self._llm.generate(
                "Answer concisely using the provided evidence.",
                f"QUESTION: {request.query}\n\nCONTEXT:\n{ctx}",
            )

        return PipelineResponse(
            query_id=request.query_id,
            query=request.query,
            pipeline_name=self.name,
            action=EpistemicAction.ANSWER,
            answer=llm_res.text,
            retrieved=reranked,
            frontier_chunk_ids=[c.chunk.chunk_id for c in top_ctx],
            coverage_score=cov_score,
            latency_ms=(time.perf_counter() - total_start) * 1000.0,
            stage_latencies_ms=timings,
            prompt_tokens=llm_res.prompt_tokens,
            completion_tokens=llm_res.completion_tokens,
            estimated_cost_usd=llm_res.estimated_cost_usd,
        )
