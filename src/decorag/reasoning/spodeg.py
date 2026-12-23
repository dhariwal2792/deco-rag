"""SPODEG: Scoped Partial-Order Defeasible Evidence Graph.

Implements:
1. Strict partial order `dominates(e_i, e_j)` over (scope, status, authority, effective_date)
2. Corpus-driven explicit query scope extraction sigma(q)
3. Fast hybrid rebuttal detection (numeric/unit/polarity + optional local Cross-Encoder NLI)
4. Defeasible Reduction Operator producing undominated frontier F(q), superseded edges,
   scope-disjoint conditional branches, and incomparable active conflicts.
5. Scalar-credibility baseline mode (for v1.5a ConflictRAG-style and v2_no_po ablations).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from decorag.retrieval.qrrf import extract_content_tokens, extract_exact_identifiers
from decorag.schemas import (
    DocumentStatus,
    EvidenceChunk,
    EvidenceScope,
    GraphEdge,
    RetrievedEvidence,
)

# General numeric constraint extractors (dimension -> regex capturing numeric value)
_CONSTRAINT_PATTERNS: dict[str, re.Pattern[str]] = {
    "duration_days": re.compile(
        r"\b(?:(\d+(?:\.\d+)?)(?:[-\s]+(?:[a-z]+\s+){0,2})days?|day\s+(\d+))\b",
        re.IGNORECASE,
    ),
    "duration_hours": re.compile(r"\b(\d+(?:\.\d+)?)[-\s]+hours?\b", re.IGNORECASE),
    "money": re.compile(r"\$(\d+(?:,\d+)*(?:\.\d+)?)"),
    "percent": re.compile(r"\b(\d+(?:\.\d+)?)%"),
    "rate_rpm": re.compile(r"\b(\d+)\s+(?:[a-z]+\s+)?requests?\s+per\s+minute\b", re.IGNORECASE),
    "payload_kb": re.compile(r"\b(\d+)\s*kb\b", re.IGNORECASE),
    "char_len": re.compile(r"\b(\d+)\s+characters?\b", re.IGNORECASE),
}

# Generic modal/boolean policy polarity opposite pair (zero benchmark-specific wording)
_POLARITY_OPPOSITES: list[tuple[re.Pattern[str], re.Pattern[str]]] = [
    (
        re.compile(r"\b(?:mandatory|must\s+be|required)\b", re.IGNORECASE),
        re.compile(r"\b(?:do\s+not\s+require|disabled|optional|not\s+required)\b", re.IGNORECASE),
    ),
]

_SCOPE_SYNONYMS: dict[str, dict[str, list[str]]] = {
    "region": {
        "US": [
            "us", "u.s.", "united states", "america", "american",
            "ccpa", "california", "new york",
        ],
        "EU": [
            "eu", "e.u.", "european union", "europe", "european",
            "gdpr", "germany", "france", "spain", "italy", "netherlands",
        ],
    }
}


_SELF_NONACTIVE_TEXT_RE = re.compile(
    r"\b(?:status\s*:\s*(?:superseded|deprecated|withdrawn|rejected|draft|archived|obsolete|deferred)"
    r"|(?:this\s+(?:document|policy|pep|spec|specification|page|guide)\s+(?:is|has\s+been)\s+(?:superseded|replaced|deprecated|withdrawn))"
    r"|deprecated\s+in\s+favor\s+of"
    r"|no\s+longer\s+(?:valid|in\s+effect|applicable)"
    r"|working\s+draft|pre-draft|internal\s+draft|archived\s+copy)\b"
    r"|\[(?:deprecated|draft|archived|obsolete|superseded|legacy)\]"
    r"|(?:^#{1,2}\s+[^\n]*)\b(?:deprecated|draft|archived|obsolete|superseded)\b",
    re.IGNORECASE | re.MULTILINE,
)

_SELF_NONACTIVE_TITLE_RE = re.compile(
    r"\b(?:deprecated|draft|legacy|archived|obsolete|superseded)\b",
    re.IGNORECASE,
)

_DOC_REF_TOKEN_RE = re.compile(r"^([A-Za-z]{2,8})[-_ ]?0*(\d+)$")


def _build_doc_ref_pattern(doc_id: str) -> re.Pattern[str] | None:
    """Build a canonical cross-reference regex for structured document IDs (e.g., PEP 719, RFC 9110, HR-12)."""
    clean = doc_id.strip()
    if not clean:
        return None
    m = _DOC_REF_TOKEN_RE.match(clean)
    if m:
        prefix, num = m.group(1), m.group(2)
        return re.compile(rf"\b{re.escape(prefix)}[-_ :`]*0*{re.escape(num)}\b", re.IGNORECASE)
    if len(clean) >= 4:
        return re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(clean)}(?![A-Za-z0-9_-])", re.IGNORECASE)
    return None


def is_scoped_delegation(
    e_i: EvidenceChunk,
    e_j: EvidenceChunk,
    doc_texts: dict[str, str] | None = None,
) -> bool:
    """Detect explicit lex-specialis / citation delegation between a broader and narrower active document.

    Returns True when both chunks are ACTIVE, one scope strictly subsumes the other (e.g., global
    umbrella spec vs. version- or region-specific spec), AND at least one document explicitly cites
    the other's canonical document identifier (e.g., 'start with Python 3.13 (PEP 719)').
    When `doc_texts` (doc_id -> full title+content) is supplied, cross-references are checked at
    document level so delegation applies consistently across all chunks of the pair.
    Removing delegation pairs from dominance/conflict edges preserves strict acyclicity (Proposition 1).
    """
    if e_i.doc_id == e_j.doc_id:
        return False
    if e_i.status != DocumentStatus.ACTIVE or e_j.status != DocumentStatus.ACTIVE:
        return False

    i_broader = e_i.scope.subsumes(e_j.scope) and not e_j.scope.subsumes(e_i.scope)
    j_broader = e_j.scope.subsumes(e_i.scope) and not e_i.scope.subsumes(e_j.scope)
    if not (i_broader or j_broader):
        return False

    pat_i = _build_doc_ref_pattern(e_i.doc_id)
    pat_j = _build_doc_ref_pattern(e_j.doc_id)
    text_i = doc_texts.get(e_i.doc_id, f"{e_i.title}\n{e_i.text}") if doc_texts else f"{e_i.title}\n{e_i.text}"
    text_j = doc_texts.get(e_j.doc_id, f"{e_j.title}\n{e_j.text}") if doc_texts else f"{e_j.title}\n{e_j.text}"
    i_cites_j = bool(pat_j and pat_j.search(text_i))
    j_cites_i = bool(pat_i and pat_i.search(text_j))
    return i_cites_j or j_cites_i


def detect_metadata_contradiction(
    chunk: EvidenceChunk,
    peer_chunks: list[EvidenceChunk],
) -> tuple[bool, str]:
    """Self-defending partial-order check: detect when metadata claims ACTIVE but content says non-active.

    Checks two independent signals:
    1. Self-text lifecycle markers (Status: Superseded/Deprecated, [DEPRECATED]/[DRAFT] headers,
       or explicit 'superseded by' / 'replaced by' prose in the chunk's own text or title).
    2. Explicit cross-document supersession citation by another ACTIVE peer
       (e.g., 'supersedes <doc_id>' or 'replaces <doc_id>').
    """
    if chunk.status != DocumentStatus.ACTIVE:
        return False, ""

    m_title = _SELF_NONACTIVE_TITLE_RE.search(chunk.title)
    if m_title:
        return True, f"title_nonactive_marker:{m_title.group(0).lower()}"

    m_text = _SELF_NONACTIVE_TEXT_RE.search(chunk.text)
    if m_text:
        return True, f"text_nonactive_marker:{m_text.group(0).strip()[:40].lower()}"

    doc_pat = _build_doc_ref_pattern(chunk.doc_id)
    if doc_pat is not None:
        sup_verb_re = re.compile(
            rf"\b(?:supersedes|replaces|obsoletes|deprecated)\s+(?:the\s+)?{doc_pat.pattern}",
            re.IGNORECASE,
        )
        for peer in peer_chunks:
            if peer.doc_id == chunk.doc_id or peer.status != DocumentStatus.ACTIVE:
                continue
            if sup_verb_re.search(f"{peer.title}\n{peer.text}"):
                return True, f"explicitly_superseded_by:{peer.doc_id}"

    return False, ""


def dominates(e_i: EvidenceChunk, e_j: EvidenceChunk) -> bool:
    """Strict acyclic precedence relation e_i > e_j over (scope, status_rank, authority, effective_date).

    Because status_rank(active)=1 > status_rank(non-active)=0 and (authority, effective_date)
    strictly decreases along any equal-rank edge, the relation is irreflexive, asymmetric, and
    acyclic; its transitive closure >+ is a strict partial order with a well-defined maximal
    undominated frontier.

    Rules:
    - Disjoint scopes (e.g., EU vs. US, v3.2 vs. v3.12) are strictly incomparable.
    - Active status strictly dominates draft or deprecated on non-disjoint scopes.
    - Within the same lifecycle activity class (both active or both non-active) on nested
      (comparable) scopes, higher authority strictly dominates, breaking ties by newer date.
    - Equal activity class, equal authority, equal effective_date -> incomparable (returns False).
    """
    if e_i.chunk_id == e_j.chunk_id:
        return False
    if e_i.scope.is_disjoint_from(e_j.scope):
        return False

    i_active = e_i.status == DocumentStatus.ACTIVE
    j_active = e_j.status == DocumentStatus.ACTIVE
    if i_active and not j_active:
        return True
    if not i_active and j_active:
        return False

    # Same lifecycle activity class on compatible scopes: require scope comparability
    if not (e_i.scope.subsumes(e_j.scope) or e_j.scope.subsumes(e_i.scope)):
        return False

    if int(e_i.authority) != int(e_j.authority):
        return int(e_i.authority) > int(e_j.authority)

    if e_i.effective_date != e_j.effective_date:
        return e_i.effective_date > e_j.effective_date

    return False


def collect_corpus_scope_vocab(chunks: list[EvidenceChunk]) -> dict[str, set[str]]:
    """Discover all non-null scope values present in the indexed corpus (zero hardcoding)."""
    vocab: dict[str, set[str]] = {"region": set(), "product_version": set(), "plan_tier": set()}
    for ch in chunks:
        for dim, bucket in vocab.items():
            val = getattr(ch.scope, dim)
            if val is not None:
                bucket.add(val)
    return vocab


def extract_query_scope(query: str, scope_vocab: dict[str, set[str]]) -> EvidenceScope:
    """Extract explicit scope bindings from query when user names exactly one value for a dimension."""
    q_lower = query.lower()
    bound: dict[str, str | None] = {"region": None, "product_version": None, "plan_tier": None}

    for dim, values in scope_vocab.items():
        matched: list[str] = []
        for val in values:
            aliases = _SCOPE_SYNONYMS.get(dim, {}).get(val, [val.lower()])
            for alias in aliases:
                if re.search(rf"(?<![a-z0-9_.-]){re.escape(alias)}(?![a-z0-9_.-])", q_lower):
                    matched.append(val)
                    break
        if len(matched) == 1:
            bound[dim] = matched[0]
    return EvidenceScope(**bound)


def _extract_constraints(text: str) -> dict[str, set[float]]:
    out: dict[str, set[float]] = {}
    for dim, pat in _CONSTRAINT_PATTERNS.items():
        vals: set[float] = set()
        for m in pat.finditer(text):
            raw = next((g for g in m.groups() if g is not None), None)
            if raw is None:
                continue
            try:
                vals.add(float(raw.replace(",", "")))
            except ValueError:
                continue
        if vals:
            out[dim] = vals
    return out


def compute_rebuttal_score(e_i: EvidenceChunk, e_j: EvidenceChunk) -> tuple[float, str]:
    """Fast deterministic rebuttal detector c(e_i, e_j) in [0, 1] for candidate pairs.

    Checks topical overlap + numeric/constraint clashes + policy polarity opposites.
    Two rows from the same document or describing different primary SKUs/error codes
    do not rebut each other.
    """
    if e_i.doc_id == e_j.doc_id:
        return 0.0, ""

    # Only skip table rows describing distinct catalog items (e.g., SKU-402A vs SKU-402B).
    # Prose policy documents often carry distinct policy numbers (SEC-104 vs OPS-208) yet
    # still contradict each other on the same operational rule.
    if e_i.chunk_type == "table_row" and e_j.chunk_type == "table_row":
        ids_i = set(extract_exact_identifiers(e_i.text))
        ids_j = set(extract_exact_identifiers(e_j.text))
        if ids_i and ids_j and ids_i.isdisjoint(ids_j):
            return 0.0, ""

    toks_i = set(extract_content_tokens(f"{e_i.title} {e_i.text}"))
    toks_j = set(extract_content_tokens(f"{e_j.title} {e_j.text}"))
    if not toks_i or not toks_j:
        return 0.0, ""

    overlap = len(toks_i & toks_j) / min(len(toks_i), len(toks_j))
    if overlap < 0.16:
        return 0.0, ""

    c_i = _extract_constraints(e_i.text)
    c_j = _extract_constraints(e_j.text)
    shared_dims = set(c_i) & set(c_j)
    clashes: list[str] = []
    for dim in sorted(shared_dims):
        if c_i[dim].isdisjoint(c_j[dim]):
            clashes.append(f"{dim}:{sorted(c_i[dim])}vs{sorted(c_j[dim])}")

    polarity_clash = False
    for pos_pat, neg_pat in _POLARITY_OPPOSITES:
        if (pos_pat.search(e_i.text) and neg_pat.search(e_j.text)) or (
            neg_pat.search(e_i.text) and pos_pat.search(e_j.text)
        ):
            polarity_clash = True
            clashes.append("polarity_opposite")
            break

    if not clashes:
        return 0.0, ""

    # Smooth score combining topical overlap and explicit constraint/polarity clash
    strength = min(0.99, 0.55 + 0.35 * overlap + (0.10 if len(clashes) >= 2 or polarity_clash else 0.0))
    return float(strength), "; ".join(clashes)


@dataclass
class SPODEGResult:
    frontier: list[RetrievedEvidence]
    query_scope: EvidenceScope
    edges: list[GraphEdge] = field(default_factory=list)
    superseded_chunk_ids: set[str] = field(default_factory=set)
    scope_disjoint_pairs: list[tuple[str, str]] = field(default_factory=list)
    active_conflict_pairs: list[tuple[str, str, float]] = field(default_factory=list)
    max_conflict_score: float = 0.0
    metadata_mismatch_warnings: list[tuple[str, str]] = field(default_factory=list)


def run_spodeg(
    query: str,
    candidates: list[RetrievedEvidence],
    scope_vocab: dict[str, set[str]],
    rebuttal_threshold: float = 0.55,
    use_partial_order: bool = True,
    min_candidate_score: float = 0.35,
    neural_nli: object | None = None,
    verify_metadata_consistency: bool = False,
) -> SPODEGResult:
    """Execute SPODEG Defeasible Reduction Operator on top-K reranked candidates.

    When `neural_nli` (providing `.contradiction_probs(pairs)`) is supplied, runs a single
    batched NLI cross-encoder pass over topically overlapping cross-document pairs and
    fuses via max(p_nli_contra, c_symbolic) to catch paraphrased semantic contradictions
    as well as numeric/policy clashes.
    """
    q_scope = extract_query_scope(query, scope_vocab)

    if not candidates:
        return SPODEGResult(frontier=[], query_scope=q_scope)

    top_score = candidates[0].score
    pool = [
        c
        for c in candidates
        if c.score >= max(min_candidate_score, top_score * 0.55)
    ]

    # Step 1: If query explicitly binds a scope dimension, prune chunks with disjoint scope
    if use_partial_order:
        scoped_pool = [c for c in pool if not c.chunk.scope.is_disjoint_from(q_scope)]
        if scoped_pool:
            pool = scoped_pool

    # Optional single-batch Neural NLI scoring over cross-document pairs with topical overlap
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
                ov = len(ti & tj) / min(len(ti), len(tj))
                if ov >= 0.14:
                    pair_indices.append((idx_i, idx_j))
                    pair_texts.append((ei.text, ej.text))
        if pair_texts:
            probs = neural_nli.contradiction_probs(pair_texts)
            for idx_pair, prob in zip(pair_indices, probs, strict=True):
                nli_scores[idx_pair] = float(prob)

    edges: list[GraphEdge] = []
    superseded: set[str] = set()
    scope_pairs: list[tuple[str, str]] = []
    conflict_pairs: list[tuple[str, str, float]] = []
    metadata_warnings: list[tuple[str, str]] = []

    # Step 1b: Self-defending partial order — verify metadata status against chunk content & peer citations
    effective_chunks: list[EvidenceChunk] = [c.chunk for c in pool]
    if use_partial_order and verify_metadata_consistency and pool:
        updated_chunks: list[EvidenceChunk] = []
        for ch in effective_chunks:
            mismatch, why = detect_metadata_contradiction(ch, effective_chunks)
            if mismatch:
                metadata_warnings.append((ch.chunk_id, why))
                updated_chunks.append(ch.model_copy(update={"status": DocumentStatus.DEPRECATED}))
            else:
                updated_chunks.append(ch)
        effective_chunks = updated_chunks

    # Step 2: Pairwise rebuttal detection + partial-order defeasible reduction
    for idx_i in range(len(pool)):
        for idx_j in range(idx_i + 1, len(pool)):
            ci = pool[idx_i]
            cj = pool[idx_j]
            ei, ej = effective_chunks[idx_i], effective_chunks[idx_j]
            sym_score, sym_reason = compute_rebuttal_score(ei, ej)
            nli_prob = nli_scores.get((idx_i, idx_j), 0.0)
            if nli_prob > sym_score:
                c_score = nli_prob
                reason = f"neural_nli_contra={nli_prob:.2f}" + (f"; {sym_reason}" if sym_reason else "")
            else:
                c_score = sym_score
                reason = sym_reason
            if c_score < rebuttal_threshold:
                continue

            if use_partial_order:
                if is_scoped_delegation(ei, ej):
                    scope_pairs.append((ei.chunk_id, ej.chunk_id))
                    edges.append(
                        GraphEdge(
                            source_chunk_id=ei.chunk_id,
                            target_chunk_id=ej.chunk_id,
                            relation="SCOPE_DISJOINT",
                            confidence=c_score,
                            reason=f"scoped_delegation; {reason}",
                        )
                    )
                elif dominates(ei, ej):
                    superseded.add(ej.chunk_id)
                    edges.append(
                        GraphEdge(
                            source_chunk_id=ei.chunk_id,
                            target_chunk_id=ej.chunk_id,
                            relation="SUPERSEDES",
                            confidence=c_score,
                            reason=reason,
                        )
                    )
                elif dominates(ej, ei):
                    superseded.add(ei.chunk_id)
                    edges.append(
                        GraphEdge(
                            source_chunk_id=ej.chunk_id,
                            target_chunk_id=ei.chunk_id,
                            relation="SUPERSEDES",
                            confidence=c_score,
                            reason=reason,
                        )
                    )
                elif (
                    ei.scope.is_disjoint_from(ej.scope)
                    and ei.status == DocumentStatus.ACTIVE
                    and ej.status == DocumentStatus.ACTIVE
                ):
                    scope_pairs.append((ei.chunk_id, ej.chunk_id))
                    edges.append(
                        GraphEdge(
                            source_chunk_id=ei.chunk_id,
                            target_chunk_id=ej.chunk_id,
                            relation="SCOPE_DISJOINT",
                            confidence=c_score,
                            reason=reason,
                        )
                    )
                elif ei.status == DocumentStatus.ACTIVE and ej.status == DocumentStatus.ACTIVE:
                    conflict_pairs.append((ei.chunk_id, ej.chunk_id, c_score))
                    edges.append(
                        GraphEdge(
                            source_chunk_id=ei.chunk_id,
                            target_chunk_id=ej.chunk_id,
                            relation="CONTRADICTS",
                            confidence=c_score,
                            reason=reason,
                        )
                    )
            else:
                # Total-order scalar credibility collapse (ablation / ConflictRAG-style):
                # Force a scalar credibility comparison even across incomparable/scoped docs.
                cred_i = 0.45 * (int(ei.authority) / 4.0) + 0.25 * (1.0 if ei.status == DocumentStatus.ACTIVE else 0.3) + 0.30 * ci.score
                cred_j = 0.45 * (int(ej.authority) / 4.0) + 0.25 * (1.0 if ej.status == DocumentStatus.ACTIVE else 0.3) + 0.30 * cj.score
                if abs(cred_i - cred_j) > 0.08:
                    loser = ej.chunk_id if cred_i > cred_j else ei.chunk_id
                    winner = ei.chunk_id if cred_i > cred_j else ej.chunk_id
                    superseded.add(loser)
                    edges.append(
                        GraphEdge(
                            source_chunk_id=winner,
                            target_chunk_id=loser,
                            relation="SCALAR_DOMINATES",
                            confidence=c_score,
                            reason=reason,
                        )
                    )
                elif ei.status == DocumentStatus.ACTIVE and ej.status == DocumentStatus.ACTIVE:
                    conflict_pairs.append((ei.chunk_id, ej.chunk_id, c_score))
                    edges.append(
                        GraphEdge(
                            source_chunk_id=ei.chunk_id,
                            target_chunk_id=ej.chunk_id,
                            relation="CONTRADICTS",
                            confidence=c_score,
                            reason=reason,
                        )
                    )

    # Prune defeated/superseded nodes from active frontier and filter conflict/scope pairs referencing pruned nodes
    frontier = [c for c in pool if c.chunk.chunk_id not in superseded]
    surviving_ids = {c.chunk.chunk_id for c in frontier}
    active_conflicts = [
        (a, b, s) for a, b, s in conflict_pairs if a in surviving_ids and b in surviving_ids
    ]
    active_scope_pairs = [
        (a, b) for a, b in scope_pairs if a in surviving_ids and b in surviving_ids
    ]
    max_conf = max((s for _, _, s in active_conflicts), default=0.0)

    return SPODEGResult(
        frontier=frontier,
        query_scope=q_scope,
        edges=edges,
        superseded_chunk_ids=superseded,
        scope_disjoint_pairs=active_scope_pairs,
        active_conflict_pairs=active_conflicts,
        max_conflict_score=max_conf,
        metadata_mismatch_warnings=metadata_warnings,
    )
