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
from decorag.reasoning.conformal import (
    CalibrationPoint,
    calibrate_4state_crc,
    calibrate_binary_crc,
    predict_4state_action,
)
from decorag.reasoning.spodeg import (
    SPODEGResult,
    collect_corpus_scope_vocab,
    compute_rebuttal_score,
    extract_content_tokens,
    extract_query_scope,
    run_spodeg,
)
from decorag.retrieval.qrrf import (
    compute_clause_coverage,
    compute_lexical_specificity,
    fuse_rrf,
    rerank_candidates,
)
from decorag.schemas import (
    BenchmarkQuery,
    DocumentStatus,
    EpistemicAction,
    EvidenceChunk,
    GraphEdge,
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


def _run_newest_rule(
    query: str,
    candidates: list[RetrievedEvidence],
    scope_vocab: dict[str, set[str]],
    *,
    drop_non_active: bool,
    rebuttal_threshold: float = 0.55,
    neural_nli: object | None = None,
) -> SPODEGResult:
    """Simple date-precedence conflict resolver (Phase 5A) sharing DECO-RAG's rebuttal detector.

    - newest_only (drop_non_active=False): on any rebutting cross-document pair, keep the later
      effective_date; if dates tie, record an active conflict (ESCALATE_CONFLICT).
    - active_newest (drop_non_active=True): drop draft and deprecated chunks first (when at least
      one active chunk exists in the relevance pool), then apply the same newest-date rule and
      escalate on date ties.
    Neither rule models scope-disjointness (no CONDITIONAL routing) or authority hierarchy.
    """
    q_scope = extract_query_scope(query, scope_vocab)
    if not candidates:
        return SPODEGResult(frontier=[], query_scope=q_scope)

    top_score = candidates[0].score
    rel_floor = max(0.35, 0.55 * top_score)
    pool = [c for c in candidates[:5] if c.score >= rel_floor]
    if not pool:
        pool = candidates[:2]

    edges: list[GraphEdge] = []
    superseded: set[str] = set()

    if drop_non_active:
        active_pool = [c for c in pool if c.chunk.status == DocumentStatus.ACTIVE]
        if active_pool:
            for c in pool:
                if c.chunk.status != DocumentStatus.ACTIVE:
                    superseded.add(c.chunk.chunk_id)
            pool = active_pool

    # Same single-batch NLI scoring as run_spodeg()
    nli_scores: dict[tuple[int, int], float] = {}
    if neural_nli is not None and len(pool) >= 2:
        pair_indices: list[tuple[int, int]] = []
        pair_texts: list[tuple[str, str]] = []
        for idx_i in range(len(pool)):
            for idx_j in range(idx_i + 1, len(pool)):
                ei, ej = pool[idx_i].chunk, pool[idx_j].chunk
                if ei.doc_id == ej.doc_id:
                    continue
                if ei.chunk_type == "table_row" and ej.chunk_type == "table_row":
                    continue
                ti = set(extract_content_tokens(f"{ei.title} {ei.text}"))
                tj = set(extract_content_tokens(f"{ej.title} {ej.text}"))
                if not ti or not tj:
                    continue
                if len(ti & tj) / min(len(ti), len(tj)) >= 0.14:
                    pair_indices.append((idx_i, idx_j))
                    pair_texts.append((ei.text, ej.text))
        if pair_texts:
            probs = neural_nli.contradiction_probs(pair_texts)
            for idx_pair, prob in zip(pair_indices, probs, strict=True):
                nli_scores[idx_pair] = float(prob)

    conflict_pairs: list[tuple[str, str, float]] = []
    for idx_i in range(len(pool)):
        for idx_j in range(idx_i + 1, len(pool)):
            ei, ej = pool[idx_i].chunk, pool[idx_j].chunk
            sym_score, sym_reason = compute_rebuttal_score(ei, ej)
            nli_prob = nli_scores.get((idx_i, idx_j), 0.0)
            c_score = max(nli_prob, sym_score)
            reason = f"neural_nli_contra={nli_prob:.2f}" if nli_prob > sym_score else sym_reason
            if c_score < rebuttal_threshold:
                continue

            if ei.effective_date > ej.effective_date:
                superseded.add(ej.chunk_id)
                edges.append(
                    GraphEdge(
                        source_chunk_id=ei.chunk_id,
                        target_chunk_id=ej.chunk_id,
                        relation="SUPERSEDES",
                        confidence=c_score,
                        reason=f"newest_date; {reason}",
                    )
                )
            elif ej.effective_date > ei.effective_date:
                superseded.add(ei.chunk_id)
                edges.append(
                    GraphEdge(
                        source_chunk_id=ej.chunk_id,
                        target_chunk_id=ei.chunk_id,
                        relation="SUPERSEDES",
                        confidence=c_score,
                        reason=f"newest_date; {reason}",
                    )
                )
            else:
                conflict_pairs.append((ei.chunk_id, ej.chunk_id, c_score))
                edges.append(
                    GraphEdge(
                        source_chunk_id=ei.chunk_id,
                        target_chunk_id=ej.chunk_id,
                        relation="CONTRADICTS",
                        confidence=c_score,
                        reason=f"date_tie; {reason}",
                    )
                )

    frontier = [c for c in pool if c.chunk.chunk_id not in superseded]
    surviving_ids = {c.chunk.chunk_id for c in frontier}
    active_conflicts = [(a, b, s) for a, b, s in conflict_pairs if a in surviving_ids and b in surviving_ids]
    max_conf = max((s for _, _, s in active_conflicts), default=0.0)

    return SPODEGResult(
        frontier=frontier,
        query_scope=q_scope,
        edges=edges,
        superseded_chunk_ids=superseded,
        scope_disjoint_pairs=[],
        active_conflict_pairs=active_conflicts,
        max_conflict_score=max_conf,
    )


class _NewestWinsBasePipeline(BaseRAGPipeline):
    """Shared base for newest_only and active_newest baselines (Phase 5A).

    Uses the exact same Q-RRF retriever, cross-encoder reranker, NLI + symbolic conflict detector,
    and CRC-calibrated coverage/conflict thresholds as DECO-RAG, replacing SPODEG partial-order
    reduction with a simple date-based rule.
    """

    def __init__(
        self,
        embedder: BaseEmbedder,
        llm: BaseLLM,
        store: MemoryVectorStore,
        *,
        name: str,
        drop_non_active: bool,
        alpha: float = 0.05,
        rebuttal_threshold: float = 0.55,
        neural_reranker: object | None = None,
        neural_nli: object | None = None,
    ) -> None:
        self.name = name
        self._embedder = embedder
        self._llm = llm
        self._store = store
        self._drop_non_active = drop_non_active
        self._alpha = alpha
        self._rebuttal_threshold = rebuttal_threshold
        self._neural_reranker = neural_reranker
        self._neural_nli = neural_nli
        self._lambda_cov: float = 0.42
        self._lambda_conf: float = 0.72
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

    def _retrieve_and_resolve(
        self, request: QueryRequest, timings: dict[str, float]
    ) -> tuple[list[RetrievedEvidence], SPODEGResult, float]:
        with trace_stage("qrrf_retrieve", timings):
            q_vec = self._embedder.embed_query(request.query)
            dense_hits = self._store.dense_search(
                q_vec, top_k=20, tenant_id=request.tenant_id, user_role=request.user_role, enforce_acl=True
            )
            bm25_hits = self._store.bm25_search(
                request.query, top_k=20, tenant_id=request.tenant_id, user_role=request.user_role, enforce_acl=True
            )
            df, n_chunks = self._store.document_frequencies()
            alpha_q = compute_lexical_specificity(request.query, df, n_chunks)
            fused = fuse_rrf(
                dense_results=dense_hits,
                bm25_results=bm25_hits,
                alpha=alpha_q,
                k=60,
                use_status_prior=True,
                top_n=20,
            )

        with trace_stage("rerank", timings):
            reranked = rerank_candidates(
                query=request.query,
                candidates=fused,
                df=df,
                num_chunks=n_chunks,
                top_k=10,
                neural_reranker=self._neural_reranker,
            )

        with trace_stage("newest_rule_resolve", timings):
            sp = _run_newest_rule(
                query=request.query,
                candidates=reranked,
                scope_vocab=self._scope_vocab,
                drop_non_active=self._drop_non_active,
                rebuttal_threshold=self._rebuttal_threshold,
                neural_nli=self._neural_nli,
            )
            cov_score = _compute_sufficiency(request.query, sp.frontier, reranked, df, n_chunks)

        return reranked, sp, cov_score

    def calibrate(self, cal_queries: list[BenchmarkQuery]) -> float:
        """Calibrate coverage & conflict thresholds on D_cal using the same 4-CRC procedure as DECO-RAG."""
        pts: list[CalibrationPoint] = []
        for bq in cal_queries:
            req = QueryRequest(
                query_id=bq.query_id,
                query=bq.query,
                tenant_id=bq.tenant_id,
                user_role=bq.user_role,
            )
            _, sp, cov = self._retrieve_and_resolve(req, {})
            pts.append(
                CalibrationPoint(
                    query_id=bq.query_id,
                    coverage_score=cov,
                    conflict_score=sp.max_conflict_score,
                    has_scope_split=False,
                    expected_action=bq.expected_action,
                )
            )
        params = calibrate_4state_crc(pts, alpha=self._alpha)
        self._lambda_cov = params.lambda_cov
        self._lambda_conf = params.lambda_conf
        return params.lambda_hat

    def query(self, request: QueryRequest) -> PipelineResponse:
        total_start = time.perf_counter()
        timings: dict[str, float] = {}

        reranked, sp, cov_score = self._retrieve_and_resolve(request, timings)
        action = (
            EpistemicAction.ABSTAIN
            if not sp.frontier
            else predict_4state_action(
                coverage_score=cov_score,
                conflict_score=sp.max_conflict_score,
                has_scope_split=False,
                lambda_cov=self._lambda_cov,
                lambda_conf=self._lambda_conf,
            )
        )

        if action == EpistemicAction.ABSTAIN:
            answer = f"ABSTAIN: Insufficient evidence (cov={cov_score:.2f} < {self._lambda_cov:.2f})."
            prompt_tok, comp_tok, cost = 0, 0, 0.0
        elif action == EpistemicAction.ESCALATE_CONFLICT:
            ctx = "\n\n".join(f"[{c.chunk.doc_id}] {c.chunk.text}" for c in sp.frontier[:4])
            llm_res = self._llm.generate(
                "Report the conflicting policy statements concisely with citations.",
                f"QUESTION: {request.query}\n\nCONTEXT:\nCONFLICT DETECTED:\n{ctx}",
            )
            answer, prompt_tok, comp_tok, cost = (
                llm_res.text,
                llm_res.prompt_tokens,
                llm_res.completion_tokens,
                llm_res.estimated_cost_usd,
            )
        else:
            top_f = sp.frontier[: min(2, len(sp.frontier))]
            ctx = "\n\n".join(f"[{c.chunk.doc_id}] {c.chunk.text}" for c in top_f)
            llm_res = self._llm.generate(
                "Answer concisely using the provided evidence.",
                f"QUESTION: {request.query}\n\nCONTEXT:\n{ctx}",
            )
            answer, prompt_tok, comp_tok, cost = (
                llm_res.text,
                llm_res.prompt_tokens,
                llm_res.completion_tokens,
                llm_res.estimated_cost_usd,
            )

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


class V15dNewestOnlyPipeline(_NewestWinsBasePipeline):
    """Phase 5A baseline: when two passages conflict, keep the later effective_date; tie -> escalate."""

    def __init__(
        self,
        embedder: BaseEmbedder,
        llm: BaseLLM,
        store: MemoryVectorStore,
        *,
        alpha: float = 0.05,
        rebuttal_threshold: float = 0.55,
        neural_reranker: object | None = None,
        neural_nli: object | None = None,
    ) -> None:
        super().__init__(
            embedder=embedder,
            llm=llm,
            store=store,
            name="newest_only",
            drop_non_active=False,
            alpha=alpha,
            rebuttal_threshold=rebuttal_threshold,
            neural_reranker=neural_reranker,
            neural_nli=neural_nli,
        )


class V15eActiveNewestPipeline(_NewestWinsBasePipeline):
    """Phase 5A baseline: drop draft/deprecated docs first, then keep the later effective_date; tie -> escalate."""

    def __init__(
        self,
        embedder: BaseEmbedder,
        llm: BaseLLM,
        store: MemoryVectorStore,
        *,
        alpha: float = 0.05,
        rebuttal_threshold: float = 0.55,
        neural_reranker: object | None = None,
        neural_nli: object | None = None,
    ) -> None:
        super().__init__(
            embedder=embedder,
            llm=llm,
            store=store,
            name="active_newest",
            drop_non_active=True,
            alpha=alpha,
            rebuttal_threshold=rebuttal_threshold,
            neural_reranker=neural_reranker,
            neural_nli=neural_nli,
        )
