"""v1.5c Astute / LLM-Judge Conflict Baseline.

Represents two-step LLM-based conflict adjudication (Astute-RAG / LLM-as-a-judge paradigm):
1. Hybrid + Rerank retrieval (same neural backbone as DECO-RAG).
2. Explicit LLM adjudication call over top-K chunks to decide ANSWER / CONDITIONAL / ESCALATE_CONFLICT / ABSTAIN.
3. Second LLM call to synthesize the final answer.

Directly benchmarks DECO-RAG's ~65 ms neuro-symbolic SPODEG + 4-CRC against slow/costly multi-LLM loops.
"""

from __future__ import annotations

import json
import re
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

_JUDGE_SYSTEM = (
    "You are a strict RAG adjudicator. Given a QUESTION and retrieved CONTEXT passages with metadata, "
    "decide the single best epistemic action as JSON: "
    '{"action": "ANSWER" | "CONDITIONAL" | "ESCALATE_CONFLICT" | "ABSTAIN", "reason": "..."}. '
    "Use ABSTAIN if evidence is missing; ESCALATE_CONFLICT if equal-authority active docs contradict on the same scope; "
    "CONDITIONAL if active docs apply to disjoint scopes (e.g. US vs EU); ANSWER otherwise."
)

_ACTION_RE = re.compile(r"\b(ESCALATE_CONFLICT|CONDITIONAL|ABSTAIN|ANSWER)\b")


def _parse_judge_action(raw_text: str) -> EpistemicAction:
    try:
        m = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if m:
            obj = json.loads(m.group(0))
            act = str(obj.get("action", "")).upper().strip()
            if act in EpistemicAction._value2member_map_:
                return EpistemicAction(act)
    except (ValueError, KeyError, TypeError):
        pass
    m2 = _ACTION_RE.search(raw_text.upper())
    if m2:
        return EpistemicAction(m2.group(1))
    return EpistemicAction.ANSWER


class V15cLLMJudgeConflictPipeline(BaseRAGPipeline):
    """v1.5c Multi-LLM conflict adjudication baseline (Astute/LLM-Judge paradigm)."""

    def __init__(
        self,
        embedder: BaseEmbedder,
        llm: BaseLLM,
        store: MemoryVectorStore,
        neural_reranker: object | None = None,
    ) -> None:
        self.name = "v1_5c_llm_judge"
        self._embedder = embedder
        self._llm = llm
        self._store = store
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
                request.query, fused, df, n_chunks, top_k=10, neural_reranker=self._neural_reranker
            )

        if not reranked:
            return PipelineResponse(
                query_id=request.query_id,
                query=request.query,
                pipeline_name=self.name,
                action=EpistemicAction.ABSTAIN,
                answer="ABSTAIN: No authorized documents retrieved.",
                retrieved=[],
                latency_ms=(time.perf_counter() - total_start) * 1000.0,
                stage_latencies_ms=timings,
            )

        top_ctx = reranked[: min(5, request.top_k)]
        ctx_block = "\n\n".join(
            f"[{c.chunk.doc_id} | status={c.chunk.status.value} | auth={c.chunk.authority.name} | "
            f"date={c.chunk.effective_date.isoformat()} | scope={c.chunk.scope.model_dump(exclude_none=True) or 'global'}]\n"
            f"{c.chunk.text}"
            for c in top_ctx
        )

        # Stage 1 LLM call: Conflict & sufficiency adjudication
        with trace_stage("llm_adjudicate", timings):
            judge_res = self._llm.generate(
                system_prompt=_JUDGE_SYSTEM,
                user_prompt=f"QUESTION: {request.query}\n\nCONTEXT:\n{ctx_block}",
                temperature=0.0,
            )
            action = _parse_judge_action(judge_res.text)

        prompt_tok = judge_res.prompt_tokens
        comp_tok = judge_res.completion_tokens
        cost = judge_res.estimated_cost_usd

        if action == EpistemicAction.ABSTAIN:
            answer = "ABSTAIN: LLM adjudicator determined evidence is insufficient."
        else:
            with trace_stage("llm_generate", timings):
                gen_res = self._llm.generate(
                    system_prompt=(
                        f"Your adjudicated action is {action.value}. Answer concisely using ONLY the context "
                        "and cite [doc_id]. If ESCALATE_CONFLICT, report both conflicting rules."
                    ),
                    user_prompt=f"QUESTION: {request.query}\n\nCONTEXT:\n{ctx_block}",
                    temperature=0.0,
                )
            answer = gen_res.text
            prompt_tok += gen_res.prompt_tokens
            comp_tok += gen_res.completion_tokens
            cost += gen_res.estimated_cost_usd

        return PipelineResponse(
            query_id=request.query_id,
            query=request.query,
            pipeline_name=self.name,
            action=action,
            answer=answer,
            retrieved=reranked,
            frontier_chunk_ids=[c.chunk.chunk_id for c in top_ctx],
            latency_ms=(time.perf_counter() - total_start) * 1000.0,
            stage_latencies_ms=timings,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            estimated_cost_usd=cost,
        )
