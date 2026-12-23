"""Core Pydantic schemas for DECO-RAG documents, evidence units, epistemic decisions, and evals."""

from __future__ import annotations

from datetime import date
from enum import Enum, IntEnum
from typing import Any

from pydantic import BaseModel, Field


class AuthorityTier(IntEnum):
    """Ordinal authority hierarchy used in SPODEG partial-order dominance."""

    DRAFT_NOTE = 0
    INTERNAL_WIKI = 1
    ENGINEERING_SPEC = 2
    OFFICIAL_POLICY = 3
    SIGNED_LEGAL = 4


class DocumentStatus(str, Enum):
    ACTIVE = "active"
    DEPRECATED = "deprecated"
    DRAFT = "draft"


class EpistemicAction(str, Enum):
    """4-state epistemic action space of DECO-RAG."""

    ANSWER = "ANSWER"
    CONDITIONAL = "CONDITIONAL"
    ESCALATE_CONFLICT = "ESCALATE_CONFLICT"
    ABSTAIN = "ABSTAIN"


class EvidenceScope(BaseModel):
    """Applicability scope sigma_i; None for a dimension means global/unrestricted."""

    region: str | None = None
    product_version: str | None = None
    plan_tier: str | None = None

    def subsumes(self, other: EvidenceScope) -> bool:
        """Return True iff self's applicability scope is equal to or broader than other."""
        for dim in ("region", "product_version", "plan_tier"):
            v_self = getattr(self, dim)
            v_other = getattr(other, dim)
            if v_self is not None and v_self != v_other:
                return False
        return True

    def is_disjoint_from(self, other: EvidenceScope) -> bool:
        """Return True iff self and other conflict on at least one concrete scope dimension."""
        for dim in ("region", "product_version", "plan_tier"):
            v_self = getattr(self, dim)
            v_other = getattr(other, dim)
            if v_self is not None and v_other is not None and v_self != v_other:
                return True
        return False


class AccessControl(BaseModel):
    tenant_id: str = "acme_corp"
    allowed_roles: list[str] = Field(default_factory=lambda: ["public", "support", "engineering", "admin"])


class SourceDocument(BaseModel):
    """Raw enterprise document prior to chunking/parsing."""

    doc_id: str
    title: str
    content: str
    authority: AuthorityTier = AuthorityTier.INTERNAL_WIKI
    status: DocumentStatus = DocumentStatus.ACTIVE
    effective_date: date = Field(default_factory=lambda: date(2026, 1, 1))
    version: str = "1.0"
    scope: EvidenceScope = Field(default_factory=EvidenceScope)
    acl: AccessControl = Field(default_factory=AccessControl)
    source_checksum: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceChunk(BaseModel):
    """Indexed evidence unit e_i = (t_i, sigma_i, tau_i, a_i, s_i, acl_i)."""

    chunk_id: str
    doc_id: str
    title: str
    text: str
    chunk_index: int
    authority: AuthorityTier = AuthorityTier.INTERNAL_WIKI
    status: DocumentStatus = DocumentStatus.ACTIVE
    effective_date: date = Field(default_factory=lambda: date(2026, 1, 1))
    version: str = "1.0"
    scope: EvidenceScope = Field(default_factory=EvidenceScope)
    acl: AccessControl = Field(default_factory=AccessControl)
    chunk_type: str = "prose"  # prose | table_row | table_block | section
    source_checksum: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedEvidence(BaseModel):
    chunk: EvidenceChunk
    score: float
    dense_score: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None
    rank: int = 0


class GraphEdge(BaseModel):
    """Directed edge in SPODEG (SUPPORTS, CONTRADICTS, SUPERSEDES, SCOPE_DISJOINT)."""

    source_chunk_id: str
    target_chunk_id: str
    relation: str
    confidence: float = 1.0
    reason: str = ""


class CitedClaim(BaseModel):
    claim: str
    chunk_id: str
    verbatim_quote: str = ""
    verified: bool = False


class QueryRequest(BaseModel):
    query_id: str = "q_adhoc"
    query: str
    tenant_id: str = "acme_corp"
    user_role: str = "support"
    top_k: int = 5


class PipelineResponse(BaseModel):
    query_id: str
    query: str
    pipeline_name: str
    action: EpistemicAction
    answer: str
    retrieved: list[RetrievedEvidence] = Field(default_factory=list)
    frontier_chunk_ids: list[str] = Field(default_factory=list)
    graph_edges: list[GraphEdge] = Field(default_factory=list)
    claims: list[CitedClaim] = Field(default_factory=list)
    coverage_score: float | None = None
    conflict_score: float | None = None
    latency_ms: float = 0.0
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    security_flags: list[str] = Field(default_factory=list)


class BenchmarkQuery(BaseModel):
    """Single labeled query in ScopeConflict-Bench."""

    query_id: str
    split: str  # dev | cal | test
    category: str  # exact_sku_table | supersession | scope_disjoint | active_conflict | unanswerable | acl_restricted | prompt_injection
    query: str
    tenant_id: str = "acme_corp"
    user_role: str = "support"
    expected_action: EpistemicAction
    relevant_doc_ids: list[str] = Field(default_factory=list)
    superseded_doc_ids: list[str] = Field(default_factory=list)
    required_answer_substrings: list[str] = Field(default_factory=list)
    forbidden_answer_substrings: list[str] = Field(default_factory=list)
    reference_answer: str = ""
    notes: str = ""


class QueryEvalRecord(BaseModel):
    query_id: str
    split: str
    category: str
    expected_action: EpistemicAction
    predicted_action: EpistemicAction
    retrieved_doc_ids: list[str]
    relevant_doc_ids: list[str]
    ndcg_at_10: float
    recall_at_5: float
    recall_at_10: float
    recall_at_20: float
    mrr: float
    exact_match_hit: bool | None = None
    forbidden_leak: bool = False
    epistemic_risk_loss: float
    action_correct: bool
    latency_ms: float
    estimated_cost_usd: float
    answer_preview: str = ""


class EvalScorecard(BaseModel):
    pipeline_name: str
    dataset_name: str
    split: str
    timestamp_utc: str
    git_commit: str
    config_snapshot: dict[str, Any]
    num_queries: int
    metrics: dict[str, float]
    by_category: dict[str, dict[str, float]]
    records: list[QueryEvalRecord]
