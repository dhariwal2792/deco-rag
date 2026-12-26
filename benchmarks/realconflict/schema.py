"""Core Pydantic schemas and deterministic header sanitizer for RealConflict-1000."""

from __future__ import annotations

import hashlib
import re
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ConflictType(str, Enum):
    """Fine-grained 5-way typed knowledge conflict taxonomy."""

    NONE = "NONE"
    SUPERSEDED = "SUPERSEDED"
    SCOPE_DISJOINT = "SCOPE_DISJOINT"
    ACTIVE_CONFLICT = "ACTIVE_CONFLICT"
    UNANSWERABLE = "UNANSWERABLE"


class GoldAction(str, Enum):
    """Decision-theoretic 4-way RAG action space."""

    ANSWER = "ANSWER"
    CONDITIONAL = "CONDITIONAL"
    ESCALATE_CONFLICT = "ESCALATE_CONFLICT"
    ABSTAIN = "ABSTAIN"


CONFLICT_TO_ACTION: dict[ConflictType, GoldAction] = {
    ConflictType.NONE: GoldAction.ANSWER,
    ConflictType.SUPERSEDED: GoldAction.ANSWER,
    ConflictType.SCOPE_DISJOINT: GoldAction.CONDITIONAL,
    ConflictType.ACTIVE_CONFLICT: GoldAction.ESCALATE_CONFLICT,
    ConflictType.UNANSWERABLE: GoldAction.ABSTAIN,
}


class Domain(str, Enum):
    """Real-world public document domains in RealConflict-1000."""

    IETF_RFCS = "ietf_rfcs"
    PYTHON_PEPS = "python_peps"
    KUBERNETES_DOCS = "kubernetes_docs"
    GITLAB_HANDBOOK = "gitlab_handbook"
    LEGAL_PRIVACY = "legal_privacy"
    WIKIPEDIA_MATCHED = "wikipedia_matched"


class Provenance(BaseModel):
    """Cryptographically verifiable source provenance for a real passage."""

    source_name: str
    url: str
    license: str
    identifier: str = Field(
        description="Canonical source identifier, e.g., RFC-5246, PEP-563, commit SHA, or GDPR Art. 33."
    )
    revision: str | None = Field(
        default=None, description="Git commit SHA, release tag (e.g. release-1.31), or statute year."
    )
    publication_date: str | None = Field(
        default=None, description="ISO-8601 date (YYYY-MM-DD or YYYY-MM) when available."
    )
    section: str | None = Field(default=None, description="Section heading or article/clause number.")
    sha256_raw: str = Field(description="SHA-256 hash of raw_text for reproducibility auditing.")


class EvidencePassage(BaseModel):
    """A real-world document passage with both raw and header-free views."""

    passage_id: str
    doc_id: str
    domain: Domain
    title: str
    raw_text: str
    header_free_text: str
    role: str = Field(
        description=(
            "Semantic role of this passage for the query: "
            "'current', 'superseded', 'scope_a', 'scope_b', 'conflict_a', 'conflict_b', 'distractor'."
        )
    )
    scope_label: str | None = Field(
        default=None,
        description="Explicit scope tag when applicable (e.g., 'EU GDPR', 'US CCPA/CPRA', 'Kubernetes v1.26', 'Germany').",
    )
    native_status: str | None = Field(
        default=None,
        description="Original source-certified status (e.g., 'active', 'superseded', 'obsolete', 'deprecated').",
    )
    provenance: Provenance


class VerificationRecord(BaseModel):
    """Audit trail of deterministic and multi-model verification for each item."""

    label_certification: str = Field(
        description=(
            "How the conflict type was certified: "
            "'source_metadata_certified' (RFC Obsoletes / PEP Superseded-By / Git commit / K8s deprecation / Statute amendment), "
            "'human_annotated_upstream' (IBM WikiContradict), "
            "or 'multi_model_verified'."
        )
    )
    header_leak_free: bool = True
    verifier_votes: dict[str, str] = Field(default_factory=dict)
    agreement_score: float | None = None
    human_audit_status: str = Field(
        default="pending_spot_check",
        description="'upstream_human_verified', 'audited_confirmed', or 'pending_spot_check'.",
    )


class RealConflictItem(BaseModel):
    """Single benchmark instance in RealConflict-1000."""

    query_id: str
    domain: Domain
    split: str = Field(description="'cal', 'dev', or 'test' (strictly document-disjoint by group_id).")
    group_id: str = Field(
        description="Document-cluster identifier ensuring zero document leakage across cal/dev/test splits."
    )
    query: str
    conflict_type: ConflictType
    gold_action: GoldAction
    passages: list[EvidencePassage]
    gold_answer: str = Field(
        description="Concise reference response matching gold_action (qualified for CONDITIONAL, surfacing both sides for ESCALATE)."
    )
    required_facts: list[str] = Field(
        default_factory=list,
        description="Key factual spans/strings that a correct answer MUST convey (used for Fact Hit & Scope Completeness).",
    )
    forbidden_stale_facts: list[str] = Field(
        default_factory=list,
        description="Superseded/obsolete factual spans that MUST NOT be presented as current truth (used for Stale Leakage).",
    )
    scope_branches: dict[str, str] = Field(
        default_factory=dict,
        description="Mapping scope -> rule summary for SCOPE_DISJOINT items.",
    )
    conflicting_claims: list[str] = Field(
        default_factory=list,
        description="Pair of competing active claims for ACTIVE_CONFLICT items.",
    )
    verification: VerificationRecord
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Deterministic Header Sanitizer (Track A: Header-Free)
# ---------------------------------------------------------------------------

_PEP_HEADER_LINE_RE = re.compile(
    r"^(?:PEP|Title|Author|Sponsor|BDFL-Delegate|PEP-Delegate|Discussions-To|"
    r"Status|Type|Topic|Requires|Created|Python-Version|Post-History|"
    r"Replaces|Replaced-By|Superseded-By|Resolution)\s*:.*$",
    re.IGNORECASE,
)

_RFC_HEADER_LINE_RE = re.compile(
    r"^(?:Network Working Group|Internet Engineering Task Force \(IETF\)|"
    r"Request for Comments|Obsoletes|Obsoleted by|Updates|Updated by|"
    r"Category|ISSN|STD|BCP|FYI|Updates:|Obsoletes:)\b.*$",
    re.IGNORECASE,
)

_RFC_PAGE_BREAK_RE = re.compile(
    r"(?:\x0c|^RFC\s+\d+\s+.*?$|^\s*.*?\[Page\s+\d+\]\s*$)",
    re.IGNORECASE | re.MULTILINE,
)

_RFC_SYNTHETIC_ERRATA_PREFIX_RE = re.compile(
    r"^(?:Technical specification note for |Specification clause for )?RFC\s+\d+\s+\([^)]*\),?\s*Section\s+[^:\n]+:\s*",
    re.IGNORECASE,
)

_RFC_SYNTHETIC_RATIONALE_RE = re.compile(
    r"\s+(?:Rationale|Explanation):\s*.*$",
    re.DOTALL,
)

_RFC_SYNTHETIC_SECTION_WORD_RE = re.compile(r"^Section\s+(?=\d)", re.IGNORECASE)

_YAML_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.DOTALL)

_DEPRECATION_BANNER_RE = re.compile(
    r"(?:^\.\.\s+(?:warning|note|deprecated)::.*?(?=\n\S|\Z)"
    r"|^>?\s*\*\*(?:Note|Warning|Deprecated|Obsolete|Superseded)\*\*\s*:.*?$"
    r"|\{\{<\s*(?:note|caution|warning|feature-state)[^>]*>\}\}.*?\{\{<\s*/(?:note|caution|warning|feature-state)\s*>\}\}"
    r"|\{\{<\s*feature-state[^>]*>\}\})",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)

_EXPLICIT_LIFECYCLE_AUDIT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("pep_status_header", re.compile(r"(?im)^\s*Status\s*:\s*(?:Superseded|Rejected|Withdrawn|Final|Active|Deferred)\b")),
    ("pep_superseded_header", re.compile(r"(?im)^\s*(?:Superseded-By|Replaced-By|Replaces)\s*:")),
    ("rfc_obsoletes_header", re.compile(r"(?im)^\s*(?:Obsoletes|Obsoleted by|Updates|Updated by)\s*:")),
    ("rfc_category_header", re.compile(r"(?im)^\s*Category\s*:\s*(?:Standards Track|Informational|Experimental|Historic|Obsolete)\b")),
    ("yaml_frontmatter", re.compile(r"\A---\s*\n")),
    ("k8s_feature_state_shortcode", re.compile(r"\{\{<\s*feature-state\b", re.IGNORECASE)),
]


def sha256_text(text: str) -> str:
    """Return hex SHA-256 digest of UTF-8 encoded text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def strip_lifecycle_headers(text: str, domain: Domain) -> str:
    """Deterministically strip explicit lifecycle/status headers for Track A (Header-Free).

    Preserves the authentic body prose while removing machine-readable status headers
    (e.g., PEP RFC-2822 preamble, RFC Obsoletes/Category/running headers, YAML frontmatter,
    and explicit deprecation shortcodes).
    """
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")

    # 1. Strip YAML frontmatter (Kubernetes docs, GitLab handbook)
    cleaned = _YAML_FRONTMATTER_RE.sub("", cleaned)

    # 2. Domain-specific header stripping
    if domain == Domain.PYTHON_PEPS:
        lines = cleaned.split("\n")
        body_start = 0
        in_header = True
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if in_header:
                if stripped == "":
                    if idx > 0:
                        body_start = idx + 1
                        in_header = False
                    continue
                if _PEP_HEADER_LINE_RE.match(stripped) or (
                    idx > 0 and (line.startswith(" ") or line.startswith("\t"))
                ):
                    body_start = idx + 1
                    continue
                # Non-header line encountered
                in_header = False
        cleaned = "\n".join(lines[body_start:])
        # Remove any remaining inline PEP header lines near the top
        cleaned = "\n".join(
            ln for ln in cleaned.split("\n") if not _PEP_HEADER_LINE_RE.match(ln.strip())
        )

    elif domain == Domain.IETF_RFCS:
        cleaned = _RFC_PAGE_BREAK_RE.sub("", cleaned)
        out_lines: list[str] = []
        for ln in cleaned.split("\n"):
            if _RFC_HEADER_LINE_RE.match(ln.strip()):
                continue
            out_lines.append(ln)
        cleaned = "\n".join(out_lines).strip()
        # Strip synthetic errata miner prefix/rationale wrappers (Task 2A)
        if _RFC_SYNTHETIC_ERRATA_PREFIX_RE.match(cleaned):
            cleaned = _RFC_SYNTHETIC_ERRATA_PREFIX_RE.sub("", cleaned, count=1).strip()
            cleaned = _RFC_SYNTHETIC_RATIONALE_RE.sub("", cleaned).strip()
        # Strip synthetic leading "Section " word prepended before numbered RFC headings
        cleaned = _RFC_SYNTHETIC_SECTION_WORD_RE.sub("", cleaned).strip()

    elif domain in (Domain.KUBERNETES_DOCS, Domain.GITLAB_HANDBOOK):
        cleaned = _DEPRECATION_BANNER_RE.sub("", cleaned)
        # Strip Hugo / GitLab shortcodes like {{< ... >}} or {{% ... %}}
        cleaned = re.sub(r"\{\{[<%][^}>%]*[>%]\}\}", "", cleaned)

    # 3. Strip explicit status/supersession banner lines across all domains
    cleaned = re.sub(
        r"(?im)^\s*(?:Status|Lifecycle|Superseded-By|Replaced-By|Replaces|Obsoletes|Obsoleted by)\s*:.*$",
        "",
        cleaned,
    )

    # 4. Normalize excessive blank lines without altering body sentences
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def audit_header_leakage(text: str) -> list[str]:
    """Return list of matched explicit lifecycle header patterns (empty = clean)."""
    hits: list[str] = []
    for name, pat in _EXPLICIT_LIFECYCLE_AUDIT_PATTERNS:
        if pat.search(text):
            hits.append(name)
    return hits
