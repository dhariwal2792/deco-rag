"""Offline Corpus Conflict, Stale-Policy, and Scope-Split Auditor (`decorag audit`).

Scans an entire knowledge base offline using sub-quadratic dense neighbor indexing
plus SPODEG partial-order reasoning + hybrid symbolic/neural NLI rebuttal detection
(and optional borderline LLM verification), producing structured JSON, Markdown, and
standalone executive HTML audit reports.
"""

from __future__ import annotations

import difflib
import html
import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from decorag.audit.audit_rules import (
    audit_supersedes,
    compute_audit_rebuttal_score,
    doc_has_real_date,
)
from decorag.ingestion.parser import parse_document_structured
from decorag.providers.embeddings import BaseEmbedder
from decorag.providers.llm import BaseLLM
from decorag.reasoning.spodeg import (
    compute_rebuttal_score,
    detect_metadata_contradiction,
    dominates,
    is_scoped_delegation,
)
from decorag.retrieval.qrrf import extract_content_tokens
from decorag.schemas import DocumentStatus, EvidenceChunk, SourceDocument


@dataclass
class AuditFinding:
    finding_id: str
    finding_type: str  # ACTIVE_CONFLICT | STALE_SUPERSEDED | SCOPE_SPLIT | METADATA_WARNING
    severity: str  # HIGH | MEDIUM | LOW
    doc_a_id: str
    doc_a_title: str
    doc_b_id: str
    doc_b_title: str
    confidence: float
    reason: str
    excerpt_a: str
    excerpt_b: str
    scope_a: dict[str, Any] = field(default_factory=dict)
    scope_b: dict[str, Any] = field(default_factory=dict)
    recommendation: str = ""


@dataclass
class CorpusAuditReport:
    corpus_name: str
    total_docs: int
    total_chunks: int
    candidate_pairs_checked: int
    audit_time_ms: float
    summary_counts: dict[str, int]
    findings: list[AuditFinding] = field(default_factory=list)
    metadata_warnings: list[dict[str, Any]] = field(default_factory=list)
    model_name: str | None = None
    dropped_wrong_quotes: int = 0
    report_date: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "corpus_name": self.corpus_name,
            "total_docs": self.total_docs,
            "total_chunks": self.total_chunks,
            "candidate_pairs_checked": self.candidate_pairs_checked,
            "audit_time_ms": round(self.audit_time_ms, 2),
            "summary_counts": self.summary_counts,
            "findings": [asdict(f) for f in self.findings],
            "metadata_warnings": self.metadata_warnings,
        }
        if self.model_name is not None:
            out["model_name"] = self.model_name
        if self.dropped_wrong_quotes:
            out["dropped_wrong_quotes"] = self.dropped_wrong_quotes
        if self.report_date is not None:
            out["report_date"] = self.report_date
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CorpusAuditReport:
        raw_findings = data.get("findings") or []
        findings: list[AuditFinding] = []
        for item in raw_findings:
            if not isinstance(item, dict):
                continue
            findings.append(
                AuditFinding(
                    finding_id=str(item.get("finding_id") or ""),
                    finding_type=str(item.get("finding_type") or "ACTIVE_CONFLICT"),
                    severity=str(item.get("severity") or "HIGH"),
                    doc_a_id=str(item.get("doc_a_id") or ""),
                    doc_a_title=str(item.get("doc_a_title") or ""),
                    doc_b_id=str(item.get("doc_b_id") or ""),
                    doc_b_title=str(item.get("doc_b_title") or ""),
                    confidence=float(item.get("confidence", 1.0)),
                    reason=str(item.get("reason") or ""),
                    excerpt_a=str(item.get("excerpt_a") or ""),
                    excerpt_b=str(item.get("excerpt_b") or ""),
                    scope_a=dict(item.get("scope_a") or {}),
                    scope_b=dict(item.get("scope_b") or {}),
                    recommendation=str(item.get("recommendation") or ""),
                )
            )
        return cls(
            corpus_name=str(data.get("corpus_name") or "Shop Audit"),
            total_docs=int(data.get("total_docs", 0)),
            total_chunks=int(data.get("total_chunks", 0)),
            candidate_pairs_checked=int(data.get("candidate_pairs_checked", 0)),
            audit_time_ms=float(data.get("audit_time_ms", 0.0)),
            summary_counts=dict(data.get("summary_counts") or {}),
            findings=findings,
            metadata_warnings=list(data.get("metadata_warnings") or []),
            model_name=data.get("model_name"),
            dropped_wrong_quotes=int(data.get("dropped_wrong_quotes", 0)),
            report_date=data.get("report_date"),
        )


def _scope_dict(ch: EvidenceChunk) -> dict[str, Any]:
    return ch.scope.model_dump(exclude_none=True) or {"scope": "global"}


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")
_BOILERPLATE_LINE_RE = re.compile(
    r"^(?:PEP|Title|Author|Sponsor|BDFL-Delegate|Discussions-To|Status|Type|Topic|Requires|"
    r"Created|Python-Version|Post-History|Resolution|Replaces|Superseded-By|Content-Type)\s*:",
    re.IGNORECASE,
)


def extract_aligned_sentence_pairs(
    text_a: str,
    text_b: str,
    *,
    min_shared_tokens: int = 2,
    min_overlap: float = 0.25,
    max_pairs: int = 2,
) -> list[tuple[str, str]]:
    """Select declarative sentence pairs across two chunks that share subject/claim vocabulary.

    Prevents cross-topic NLI false alarms caused by scoring unrelated 500-char paragraphs.
    """
    def _clean_sents(txt: str) -> list[tuple[str, set[str]]]:
        cleaned_lines = [ln for ln in txt.splitlines() if not _BOILERPLATE_LINE_RE.match(ln.strip())]
        cleaned = "\n".join(cleaned_lines)
        out: list[tuple[str, set[str]]] = []
        for raw in _SENT_SPLIT_RE.split(cleaned):
            s = " ".join(raw.split()).strip()
            if len(s) < 25 or len(s) > 420:
                continue
            toks = set(extract_content_tokens(s))
            if len(toks) >= 3:
                out.append((s, toks))
        return out[:14]

    sents_a = _clean_sents(text_a)
    sents_b = _clean_sents(text_b)
    if not sents_a or not sents_b:
        return []

    scored: list[tuple[float, str, str]] = []
    for sa, ta in sents_a:
        for sb, tb in sents_b:
            shared = len(ta & tb)
            if shared < min_shared_tokens:
                continue
            ov = shared / min(len(ta), len(tb))
            if ov >= min_overlap:
                scored.append((ov, sa, sb))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [(sa, sb) for _, sa, sb in scored[:max_pairs]]


def _llm_verify_contradiction(ch_a: EvidenceChunk, ch_b: EvidenceChunk, llm: BaseLLM) -> tuple[bool, str]:
    """Strict 3-way LLM verifier distinguishing true direct contradictions from compatible/scoped/unrelated text.

    Intentionally omits lifecycle status headers from the prompt so verification is grounded in
    document content rather than circularly echoing status labels.
    """
    prompt = (
        f"DOCUMENT A [{ch_a.doc_id}] ({ch_a.title}):\n{ch_a.text[:700]}\n\n"
        f"DOCUMENT B [{ch_b.doc_id}] ({ch_b.title}):\n{ch_b.text[:700]}\n\n"
        "Classify the relationship between Document A and Document B into ONE label:\n"
        "- CONTRADICTS: They make mutually incompatible rules, numbers, requirements, or technical mechanisms on the exact same subject (including when one explicitly replaces the other's mechanism).\n"
        "- COMPATIBLE: They agree, reference each other consistently, or cover compatible version/region timelines without contradicting.\n"
        "- UNRELATED: They cover different subjects or rules.\n\n"
        "Reply with ONLY the label (CONTRADICTS, COMPATIBLE, or UNRELATED) followed by a colon and one brief sentence."
    )
    res = llm.generate(
        system_prompt="You are a strict technical and compliance auditor. Only output CONTRADICTS when two documents make directly incompatible claims or one directly supersedes the other's rule.",
        user_prompt=prompt,
        temperature=0.0,
    )
    txt = res.text.strip()
    return txt.upper().startswith("CONTRADICTS"), txt


def audit_corpus(
    documents: list[SourceDocument],
    embedder: BaseEmbedder,
    *,
    corpus_name: str = "Enterprise Corpus",
    neural_nli: object | None = None,
    llm_verifier: BaseLLM | None = None,
    top_k_neighbors: int = 8,
    min_cosine: float = 0.74,
    rebuttal_threshold: float = 0.55,
    sentence_aligned_nli: bool = True,
    nli_aggregation: str = "min",
    verify_all_flagged_with_llm: bool = False,
    verify_metadata_consistency: bool = False,
    metadata_warnings: list[dict[str, Any]] | None = None,
    shop_rules: bool = False,
    explicit_date_doc_ids: set[str] | None = None,
    keep_faq_qa_together: bool = False,
) -> CorpusAuditReport:
    """Run offline conflict, supersession, and scope-split audit across an entire document corpus."""
    t0 = time.perf_counter()
    chunks: list[EvidenceChunk] = []
    for doc in documents:
        chunks.extend(parse_document_structured(doc, keep_faq_qa_together=keep_faq_qa_together))

    if len(chunks) < 2:
        return CorpusAuditReport(
            corpus_name=corpus_name,
            total_docs=len(documents),
            total_chunks=len(chunks),
            candidate_pairs_checked=0,
            audit_time_ms=(time.perf_counter() - t0) * 1000.0,
            summary_counts={"ACTIVE_CONFLICT": 0, "STALE_SUPERSEDED": 0, "SCOPE_SPLIT": 0},
            findings=[],
            metadata_warnings=metadata_warnings or [],
        )

    # 1. Embed all chunks & compute normalized cosine similarity for top-K cross-doc neighbor discovery
    vecs = np.asarray(embedder.embed_texts([f"{c.title}\n{c.text}" for c in chunks]), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    vecs = vecs / norms

    sim_matrix = vecs @ vecs.T
    seen_pairs: set[tuple[int, int]] = set()
    candidate_pairs: list[tuple[int, int, float]] = []

    for i in range(len(chunks)):
        row = sim_matrix[i]
        # Exclude self and pick top neighbors above min_cosine
        order = np.argsort(row)[::-1]
        picked = 0
        for j in order:
            j_idx = int(j)
            if j_idx == i:
                continue
            sim = float(row[j_idx])
            if sim < min_cosine:
                break
            if chunks[i].doc_id == chunks[j_idx].doc_id:
                continue
            if chunks[i].chunk_type == "table_row" and chunks[j_idx].chunk_type == "table_row":
                continue
            pair_key = (min(i, j_idx), max(i, j_idx))
            if pair_key not in seen_pairs:
                seen_pairs.add(pair_key)
                candidate_pairs.append((pair_key[0], pair_key[1], sim))
            picked += 1
            if picked >= top_k_neighbors:
                break

    # 2. Batched neural NLI scoring on subject-aligned sentence pairs (high precision!) or full chunks
    nli_scores: dict[tuple[int, int], float] = {}
    if neural_nli is not None and candidate_pairs:
        nli_keys: list[tuple[int, int]] = []
        nli_texts: list[tuple[str, str]] = []
        for i, j, _ in candidate_pairs:
            if sentence_aligned_nli:
                aligned = extract_aligned_sentence_pairs(chunks[i].text, chunks[j].text, max_pairs=2)
                for sa, sb in aligned:
                    nli_keys.append((i, j))
                    nli_texts.append((sa, sb))
            else:
                ti = set(extract_content_tokens(f"{chunks[i].title} {chunks[i].text}"))
                tj = set(extract_content_tokens(f"{chunks[j].title} {chunks[j].text}"))
                if not ti or not tj:
                    continue
                if len(ti & tj) / min(len(ti), len(tj)) >= 0.22:
                    nli_keys.append((i, j))
                    nli_texts.append((chunks[i].text[:500], chunks[j].text[:500]))
        if nli_texts:
            try:
                probs = neural_nli.contradiction_probs(nli_texts, aggregation=nli_aggregation)
            except TypeError:
                probs = neural_nli.contradiction_probs(nli_texts)
            for k, p in zip(nli_keys, probs, strict=True):
                nli_scores[k] = max(nli_scores.get(k, 0.0), float(p))

    # 2b. Optional opt-in self-defending metadata-content consistency check + doc-level citation map
    doc_full_texts: dict[str, str] = {doc.doc_id: f"{doc.title}\n{doc.content}" for doc in documents}
    real_date_doc_ids: set[str] = (
        set(explicit_date_doc_ids)
        if explicit_date_doc_ids is not None
        else {doc.doc_id for doc in documents if doc_has_real_date(doc)}
    )
    all_warnings: list[dict[str, Any]] = list(metadata_warnings or [])
    effective_chunks: list[EvidenceChunk] = []
    warned_docs: set[str] = set()
    for ch in chunks:
        if verify_metadata_consistency:
            mismatch, why = detect_metadata_contradiction(ch, chunks)
            if mismatch:
                if ch.doc_id not in warned_docs:
                    warned_docs.add(ch.doc_id)
                    all_warnings.append({"doc_id": ch.doc_id, "title": ch.title, "warning": why})
                effective_chunks.append(ch.model_copy(update={"status": DocumentStatus.DEPRECATED}))
                continue
        effective_chunks.append(ch)

    # 3. Classify each detected clash using SPODEG partial order (default) or shop-audit rules (opt-in)
    best_by_doc_pair: dict[tuple[str, str, str], AuditFinding] = {}
    for i, j, sim in candidate_pairs:
        ei, ej = effective_chunks[i], effective_chunks[j]
        if shop_rules:
            sym_score, sym_reason, disjoint_typed_slots = compute_audit_rebuttal_score(ei, ej)
            nli_prob = 0.0 if disjoint_typed_slots else nli_scores.get((i, j), 0.0)
        else:
            sym_score, sym_reason = compute_rebuttal_score(ei, ej)
            nli_prob = nli_scores.get((i, j), 0.0)
        c_score = max(sym_score, nli_prob)

        reason_parts = []
        if sym_reason:
            reason_parts.append(sym_reason)
        if nli_prob >= 0.35:
            reason_parts.append(f"nli_contra={nli_prob:.2f}")
        reason_parts.append(f"sim={sim:.2f}")

        # Optional LLM verification on borderline scores (or every flagged pair when verify_all_flagged_with_llm=True)
        if llm_verifier is not None and (
            (verify_all_flagged_with_llm and c_score >= 0.35)
            or (not verify_all_flagged_with_llm and 0.30 <= c_score < 0.85)
        ):
            confirmed, llm_note = _llm_verify_contradiction(ei, ej, llm_verifier)
            if confirmed:
                c_score = max(c_score, 0.85)
                reason_parts.append(f"llm_confirmed: {llm_note[:100]}")
            else:
                continue

        if c_score < rebuttal_threshold:
            continue

        if shop_rules:
            sup_ij, sup_why_ij = audit_supersedes(ei, ej, real_date_doc_ids=real_date_doc_ids)
            sup_ji, sup_why_ji = audit_supersedes(ej, ei, real_date_doc_ids=real_date_doc_ids)
        else:
            sup_ij, sup_why_ij = dominates(ei, ej), ""
            sup_ji, sup_why_ji = dominates(ej, ei), ""

        if is_scoped_delegation(ei, ej, doc_texts=doc_full_texts):
            ftype, sev = "SCOPE_SPLIT", "LOW"
            winner, loser = ei, ej
            reason_parts.append("scoped_delegation")
            rec = f"Explicit scoped delegation detected between '{ei.doc_id}' ({_scope_dict(ei)}) and '{ej.doc_id}' ({_scope_dict(ej)}); preserve both scope branches."
        elif sup_ij:
            ftype, sev = "STALE_SUPERSEDED", "MEDIUM"
            winner, loser = ei, ej
            if shop_rules:
                reason_parts.append(sup_why_ij)
                rec = f"Archive or update '{loser.doc_id}' ({loser.status.value}) which is superseded by '{winner.doc_id}' ({sup_why_ij})."
            else:
                rec = f"Archive or update '{loser.doc_id}' ({loser.status.value}, {loser.authority.name}) which is superseded by '{winner.doc_id}'."
        elif sup_ji:
            ftype, sev = "STALE_SUPERSEDED", "MEDIUM"
            winner, loser = ej, ei
            if shop_rules:
                reason_parts.append(sup_why_ji)
                rec = f"Archive or update '{loser.doc_id}' ({loser.status.value}) which is superseded by '{winner.doc_id}' ({sup_why_ji})."
            else:
                rec = f"Archive or update '{loser.doc_id}' ({loser.status.value}, {loser.authority.name}) which is superseded by '{winner.doc_id}'."
        elif (
            ei.scope.is_disjoint_from(ej.scope)
            and ei.status == DocumentStatus.ACTIVE
            and ej.status == DocumentStatus.ACTIVE
        ):
            ftype, sev = "SCOPE_SPLIT", "LOW"
            winner, loser = ei, ej
            rec = f"Verify explicit scope labeling between '{ei.doc_id}' ({_scope_dict(ei)}) and '{ej.doc_id}' ({_scope_dict(ej)})."
        elif ei.status == DocumentStatus.ACTIVE and ej.status == DocumentStatus.ACTIVE:
            ftype, sev = "ACTIVE_CONFLICT", "HIGH"
            winner, loser = ei, ej
            rec = (
                f"Escalate to policy owners to reconcile active contradiction between '{ei.doc_id}' and '{ej.doc_id}'."
                if shop_rules
                else f"Escalate to policy owners to reconcile active equal-authority contradiction between '{ei.doc_id}' and '{ej.doc_id}'."
            )
        else:
            continue

        doc_pair_key = (min(winner.doc_id, loser.doc_id), max(winner.doc_id, loser.doc_id), ftype)
        prev = best_by_doc_pair.get(doc_pair_key)
        if prev is None or c_score > prev.confidence:
            best_by_doc_pair[doc_pair_key] = AuditFinding(
                finding_id="",
                finding_type=ftype,
                severity=sev,
                doc_a_id=winner.doc_id,
                doc_a_title=winner.title,
                doc_b_id=loser.doc_id,
                doc_b_title=loser.title,
                confidence=round(c_score, 3),
                reason="; ".join(reason_parts),
                excerpt_a=winner.text[:260].replace("\n", " "),
                excerpt_b=loser.text[:260].replace("\n", " "),
                scope_a=_scope_dict(winner),
                scope_b=_scope_dict(loser),
                recommendation=rec,
            )

    sev_rank = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    findings = sorted(best_by_doc_pair.values(), key=lambda f: (sev_rank[f.severity], -f.confidence, f.doc_a_id))
    for idx, f in enumerate(findings, start=1):
        f.finding_id = f"AUD-{idx:03d}"

    counts = {
        "ACTIVE_CONFLICT": sum(1 for f in findings if f.finding_type == "ACTIVE_CONFLICT"),
        "STALE_SUPERSEDED": sum(1 for f in findings if f.finding_type == "STALE_SUPERSEDED"),
        "SCOPE_SPLIT": sum(1 for f in findings if f.finding_type == "SCOPE_SPLIT"),
    }

    return CorpusAuditReport(
        corpus_name=corpus_name,
        total_docs=len(documents),
        total_chunks=len(chunks),
        candidate_pairs_checked=len(candidate_pairs),
        audit_time_ms=(time.perf_counter() - t0) * 1000.0,
        summary_counts=counts,
        findings=findings,
        metadata_warnings=all_warnings,
    )


_MAX_REPORT_QUOTE_CHARS = 400
_TITLE_URL_RE = re.compile(r"^(.*?)\s*\((https?://[^)\s]+)\)\s*$")
_WORD_SPAN_RE = re.compile(r"[A-Za-z0-9£$€%]+")
_DISAGREE_SIGNAL_RE = re.compile(
    r"(?:\d+|£|\$|€|%|\b(?:not|no|never|cannot|can't|free|fee|paid|only|except|unless|lifetime|unopened|opened|non-?refundable)\b)",
    re.IGNORECASE,
)
_STOPWORDS_BRIEF = frozenset(
    {
        "the", "and", "for", "that", "with", "this", "from", "your", "you", "our", "are", "was",
        "were", "have", "has", "had", "will", "would", "can", "may", "all", "any", "but", "not",
        "into", "over", "upon", "more", "than", "when", "where", "which", "who", "what", "how",
        "its", "their", "them", "they", "these", "those", "also", "just", "very", "such", "each",
    }
)
_FINDING_TYPE_ORDER = {
    "ACTIVE_CONFLICT": 0,
    "STALE_SUPERSEDED": 1,
    "SCOPE_SPLIT": 2,
    "NOT_SORTED": 3,
}


def _clean_quote_text(text: str) -> str:
    clean = " ".join(text.split()).strip()
    if clean.startswith("[") and "] " in clean[:120]:
        clean = clean.split("] ", 1)[1].strip()
    return clean


def _quote_group_key(text: str) -> str:
    """Normalize a quote for grouping by ignoring case and all whitespace."""
    return "".join(ch.lower() for ch in _clean_quote_text(text) if not ch.isspace())


def _is_internal_engine_reason(reason: str) -> bool:
    r = reason.strip()
    if not r:
        return True
    low = r.lower()
    return (
        low.startswith("spodeg")
        or "nli_contra=" in low
        or "rebuttal=" in low
        or "strictly dominates" in low
    )


def _plain_reason(finding: AuditFinding) -> str:
    """Return a shop-owner-safe reason string (omitting internal SPODEG/NLI telemetry)."""
    if finding.reason and not _is_internal_engine_reason(finding.reason):
        return finding.reason.strip()
    return ""


def _split_title_and_url(raw_title: str) -> tuple[str, str | None]:
    """Extract clean page title and optional HTTP(S) URL from titles like 'Returns (https://...)'."""
    t = raw_title.strip()
    m = _TITLE_URL_RE.match(t)
    if m:
        clean = m.group(1).strip()
        url = m.group(2).strip()
        return (clean or url), url
    if t.startswith(("http://", "https://")):
        return t, t
    return t, None


def _clip_window_word_boundaries(text: str, start: int, end: int, limit: int) -> str:
    """Clip `text` to at most `limit` characters centered around `[start, end]`, breaking on words."""
    n = len(text)
    if n <= limit:
        return text

    anchor_mid = (start + end) // 2
    # Reserve room for leading/trailing ellipsis if clipped
    inner_limit = max(20, limit - 6)
    win_start = max(0, anchor_mid - inner_limit // 2)
    win_end = min(n, win_start + inner_limit)
    if win_end - win_start < inner_limit:
        win_start = max(0, win_end - inner_limit)

    # Ensure the anchor start is inside the window when possible
    if start < win_start:
        win_start = max(0, start - 20)
        win_end = min(n, win_start + inner_limit)
    elif end > win_end and (end - start) <= inner_limit:
        win_end = min(n, end + 20)
        win_start = max(0, win_end - inner_limit)

    # Snap to word boundaries without dropping the anchor
    if win_start > 0:
        sp = text.find(" ", win_start)
        if sp != -1 and sp < start and (win_end - (sp + 1)) >= 40:
            win_start = sp + 1
    if win_end < n:
        sp = text.rfind(" ", win_start, win_end)
        if sp != -1 and sp >= end and (sp - win_start) >= 40:
            win_end = sp

    prefix = "..." if win_start > 0 else ""
    suffix = "..." if win_end < n else ""
    snippet = text[win_start:win_end].strip()
    out = f"{prefix}{snippet}{suffix}"
    if len(out) > limit:
        max_body = max(10, limit - len(prefix) - len(suffix))
        body = snippet[:max_body].rsplit(" ", 1)[0].strip() or snippet[:max_body].strip()
        out = f"{prefix}{body}{suffix}"
    return out


def format_quote_for_report(quote: str, other_quote: str = "", *, limit: int = _MAX_REPORT_QUOTE_CHARS) -> str:
    """Show `quote` in full up to `limit` chars (400); if longer, keep the part that disagrees."""
    clean = _clean_quote_text(quote)
    if len(clean) <= limit:
        return clean

    other = _clean_quote_text(other_quote)
    if not other:
        return _clip_window_word_boundaries(clean, 0, min(len(clean), limit), limit)

    # 1. If the two quotes share substantial wording, center on the disagreeing diff hunk
    toks_a = [(m.start(), m.end(), m.group(0).lower()) for m in _WORD_SPAN_RE.finditer(clean)]
    toks_b = [m.group(0).lower() for m in _WORD_SPAN_RE.finditer(other)]
    words_a = [t[2] for t in toks_a]
    if words_a and toks_b:
        sm = difflib.SequenceMatcher(None, words_a, toks_b, autojunk=False)
        if sm.ratio() >= 0.35:
            best_hunk: tuple[int, int, int, int] | None = None
            for tag, i1, i2, _j1, _j2 in sm.get_opcodes():
                if tag in ("replace", "delete") and i2 > i1:
                    h_start = toks_a[i1][0]
                    h_end = toks_a[i2 - 1][1]
                    h_text = clean[h_start:h_end]
                    sig_hits = len(_DISAGREE_SIGNAL_RE.findall(h_text))
                    score = (sig_hits, i2 - i1)
                    if best_hunk is None or score > (best_hunk[0], best_hunk[1]):
                        best_hunk = (score[0], score[1], h_start, h_end)
            if best_hunk is not None:
                return _clip_window_word_boundaries(clean, best_hunk[2], best_hunk[3], limit)

    # 2. Otherwise locate the sentence in `clean` that shares topic words with `other` and disagrees
    other_words = {w for w in toks_b if len(w) >= 3 and w not in _STOPWORDS_BRIEF}
    other_sigs = {m.group(0).lower() for m in _DISAGREE_SIGNAL_RE.finditer(other)}

    sent_spans: list[tuple[int, int, str]] = []
    pos = 0
    for m in re.finditer(r"(?<=[.!?])\s+", clean):
        sent_spans.append((pos, m.start(), clean[pos : m.start()]))
        pos = m.end()
    sent_spans.append((pos, len(clean), clean[pos:]))

    best_sent: tuple[tuple[int, int, int, int], int, int] | None = None
    for s0, s1, stxt in sent_spans:
        if not stxt.strip():
            continue
        sw = {w.lower() for w in _WORD_SPAN_RE.findall(stxt) if len(w) >= 3 and w.lower() not in _STOPWORDS_BRIEF}
        shared = len(sw & other_words)
        diff_w = len(sw - other_words)
        s_sigs = {m.group(0).lower() for m in _DISAGREE_SIGNAL_RE.finditer(stxt)}
        diff_sigs = len(s_sigs - other_sigs)
        key = (1 if shared > 0 else 0, diff_sigs, shared, diff_w)
        if best_sent is None or key > best_sent[0]:
            best_sent = (key, s0, s1)

    if best_sent is not None:
        return _clip_window_word_boundaries(clean, best_sent[1], best_sent[2], limit)
    return _clip_window_word_boundaries(clean, 0, min(len(clean), limit), limit)


def _short_quote(text: str, limit: int = _MAX_REPORT_QUOTE_CHARS, other_text: str = "") -> str:
    return format_quote_for_report(text, other_text, limit=limit)


def _format_scope_label(scope: dict[str, Any]) -> str:
    parts = [f"{k}={v}" for k, v in scope.items() if k != "scope" and v]
    return ", ".join(parts) if parts else "all customers"


def _ordered_indexed_findings(report: CorpusAuditReport) -> list[tuple[int, AuditFinding]]:
    """Return 1-based `(finding_number, AuditFinding)` pairs preserving exact JSON finding indices."""
    return [(idx, f) for idx, f in enumerate(report.findings, start=1)]


def group_findings_by_shared_quote(
    indexed_findings: list[tuple[int, AuditFinding]],
) -> list[list[tuple[int, AuditFinding]]]:
    """Group findings that share a quote (ignoring case and whitespace) via connected components.

    Preserves first-appearance order while leaving the underlying JSON findings list unchanged.
    """
    m = len(indexed_findings)
    if m <= 1:
        return [[item] for item in indexed_findings]

    parent = list(range(m))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    quote_owner: dict[str, int] = {}
    for idx, (_num, finding) in enumerate(indexed_findings):
        for q in (finding.excerpt_a, finding.excerpt_b):
            key = _quote_group_key(q)
            if not key:
                continue
            prev = quote_owner.get(key)
            if prev is None:
                quote_owner[key] = idx
            else:
                _union(prev, idx)

    buckets: dict[int, list[tuple[int, AuditFinding]]] = {}
    order: list[int] = []
    for idx, item in enumerate(indexed_findings):
        root = _find(idx)
        if root not in buckets:
            buckets[root] = []
            order.append(root)
        buckets[root].append(item)
    return [buckets[r] for r in order]


def _collect_group_entries(
    group: list[tuple[int, AuditFinding]],
) -> tuple[list[tuple[str, str | None, str, str]], list[str]]:
    """Collect unique `(page_title, page_url, quote, peer_quote)` items and distinct plain reasons for a group."""
    entries: list[tuple[str, str | None, str, str]] = []
    seen_entries: set[tuple[str, str]] = set()
    reasons: list[str] = []
    seen_reasons: set[str] = set()

    for _num, f in group:
        title_a, url_a = _split_title_and_url(f.doc_a_title)
        title_b, url_b = _split_title_and_url(f.doc_b_title)
        for title, url, doc_id, quote, peer in (
            (title_a, url_a, f.doc_a_id, f.excerpt_a, f.excerpt_b),
            (title_b, url_b, f.doc_b_id, f.excerpt_b, f.excerpt_a),
        ):
            ekey = (doc_id.lower() or title.lower(), _quote_group_key(quote))
            if ekey not in seen_entries:
                seen_entries.add(ekey)
                entries.append((title, url, quote, peer))
        r = _plain_reason(f)
        if r and r.lower() not in seen_reasons:
            seen_reasons.add(r.lower())
            reasons.append(r)

    return entries, reasons


def _group_number_label(group: list[tuple[int, AuditFinding]]) -> str:
    nums = [str(num) for num, _ in group]
    if len(nums) == 1:
        return nums[0]
    return ", ".join(nums)


def load_audit_report(path: Path | str) -> CorpusAuditReport:
    """Load an existing `audit_report.json` file into a `CorpusAuditReport`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return CorpusAuditReport.from_dict(data)


def edit_audit_report(
    report: CorpusAuditReport,
    *,
    remove_numbers: list[int] | None = None,
    replace_reasons: dict[int, str] | None = None,
) -> CorpusAuditReport:
    """Rebuild a `CorpusAuditReport` with selected 1-based findings removed and/or reasons replaced.

    Both `remove_numbers` and `replace_reasons` use the original 1-based finding indices
    (`1..len(report.findings)`) so combined edits never shift each other's targets.
    """
    total = len(report.findings)
    to_remove: set[int] = set()
    for n in remove_numbers or []:
        if n < 1 or n > total:
            raise ValueError(f"Finding number {n} is out of range (report has {total} finding(s)).")
        to_remove.add(n)

    replacements: dict[int, str] = {}
    for n, new_reason in (replace_reasons or {}).items():
        if n < 1 or n > total:
            raise ValueError(f"Finding number {n} is out of range (report has {total} finding(s)).")
        replacements[n] = new_reason.strip()

    kept: list[AuditFinding] = []
    for idx, f in enumerate(report.findings, start=1):
        if idx in to_remove:
            continue
        updated_reason = replacements.get(idx, f.reason)
        updated_rec = replacements.get(idx, f.recommendation)
        kept.append(
            AuditFinding(
                finding_id=f"AUD-{len(kept) + 1:03d}",
                finding_type=f.finding_type,
                severity=f.severity,
                doc_a_id=f.doc_a_id,
                doc_a_title=f.doc_a_title,
                doc_b_id=f.doc_b_id,
                doc_b_title=f.doc_b_title,
                confidence=f.confidence,
                reason=updated_reason,
                excerpt_a=f.excerpt_a,
                excerpt_b=f.excerpt_b,
                scope_a=dict(f.scope_a),
                scope_b=dict(f.scope_b),
                recommendation=updated_rec,
            )
        )

    counts: dict[str, int] = {
        "ACTIVE_CONFLICT": sum(1 for f in kept if f.finding_type == "ACTIVE_CONFLICT"),
        "STALE_SUPERSEDED": sum(1 for f in kept if f.finding_type == "STALE_SUPERSEDED"),
        "SCOPE_SPLIT": sum(1 for f in kept if f.finding_type == "SCOPE_SPLIT"),
    }
    n_not_sorted = sum(1 for f in kept if f.finding_type == "NOT_SORTED")
    if n_not_sorted:
        counts["NOT_SORTED"] = n_not_sorted

    return CorpusAuditReport(
        corpus_name=report.corpus_name,
        total_docs=report.total_docs,
        total_chunks=report.total_chunks,
        candidate_pairs_checked=report.candidate_pairs_checked,
        audit_time_ms=report.audit_time_ms,
        summary_counts=counts,
        findings=kept,
        metadata_warnings=list(report.metadata_warnings),
        model_name=report.model_name,
        dropped_wrong_quotes=report.dropped_wrong_quotes,
        report_date=report.report_date,
    )


def render_audit_summary(report: CorpusAuditReport) -> str:
    """Render a short, plain-English audit summary written for a shop or site owner."""
    indexed = _ordered_indexed_findings(report)
    conflicts = [(n, f) for n, f in indexed if f.finding_type == "ACTIVE_CONFLICT"]
    outdated = [(n, f) for n, f in indexed if f.finding_type == "STALE_SUPERSEDED"]
    regional = [(n, f) for n, f in indexed if f.finding_type == "SCOPE_SPLIT"]
    not_sorted = [(n, f) for n, f in indexed if f.finding_type == "NOT_SORTED"]

    lines = [
        f"# Policy Check Summary: {report.corpus_name}",
        "",
    ]
    if report.model_name:
        lines.extend([f"**Model:** `{report.model_name}`", ""])
    summary_line = (
        f"Checked **{report.total_docs} pages**. "
        f"Found **{len(conflicts)} contradiction(s) to fix**, "
        f"**{len(outdated)} outdated page(s) to update**, and "
        f"**{len(regional)} region/plan difference(s) that look intentional**"
    )
    if not_sorted:
        summary_line += f", plus **{len(not_sorted)} not sorted item(s) to review**"
    summary_line += "."
    lines.extend([summary_line, ""])

    if not conflicts and not outdated and not regional and not not_sorted:
        lines.append("This check found no contradictions. It can miss some.")
        return "\n".join(lines)

    if conflicts:
        lines.extend(["## Fix These First (Pages That Disagree)", ""])
        for group in group_findings_by_shared_quote(conflicts):
            if len(group) == 1:
                num, f = group[0]
                qa = format_quote_for_report(f.excerpt_a, f.excerpt_b)
                qb = format_quote_for_report(f.excerpt_b, f.excerpt_a)
                reason = _plain_reason(f)
                if f.doc_a_id == f.doc_b_id:
                    lines.extend(
                        [
                            f"{num}. **{f.doc_a_title}** (contradiction on the same page)",
                            f'   - Quote 1: "{qa}"',
                            f'   - Quote 2: "{qb}"',
                        ]
                    )
                    if reason:
                        lines.append(f"   - **Reason:** {reason}")
                    lines.extend(
                        [
                            "   - **What to do:** Pick the rule you want customers to follow and update this page so it does not contradict itself.",
                            "",
                        ]
                    )
                else:
                    lines.extend(
                        [
                            f"{num}. **{f.doc_a_title}** vs. **{f.doc_b_title}**",
                            f'   - Page 1 says: "{qa}"',
                            f'   - Page 2 says: "{qb}"',
                        ]
                    )
                    if reason:
                        lines.append(f"   - **Reason:** {reason}")
                    lines.extend(
                        [
                            "   - **What to do:** Pick the rule you want customers to follow and update the other page so both match.",
                            "",
                        ]
                    )
            else:
                entries, reasons = _collect_group_entries(group)
                first_num = group[0][0]
                nums_label = _group_number_label(group)
                page_titles = ", ".join(dict.fromkeys(f"**{t}**" for t, _, _, _ in entries))
                lines.append(f"{first_num}. {page_titles} (grouped findings #{nums_label})")
                for title, _url, quote, peer in entries:
                    lines.append(f'   - **{title}** says: "{format_quote_for_report(quote, peer)}"')
                if reasons:
                    for r in reasons:
                        lines.append(f"   - **Reason:** {r}")
                lines.extend(
                    [
                        "   - **What to do:** Pick one rule you want customers to follow and update the other pages so they all match.",
                        "",
                    ]
                )
    else:
        lines.extend(["## Contradictions to Fix", "", "This check found no contradictions. It can miss some.", ""])

    if outdated:
        lines.extend(["## Outdated Pages to Archive or Update", ""])
        for group in group_findings_by_shared_quote(outdated):
            if len(group) == 1:
                num, f = group[0]
                qa = format_quote_for_report(f.excerpt_a, f.excerpt_b)
                qb = format_quote_for_report(f.excerpt_b, f.excerpt_a)
                reason = _plain_reason(f)
                lines.append(
                    f"{num}. **{f.doc_b_title}** looks older than **{f.doc_a_title}** — remove or update the older page so shoppers don't see old terms."
                )
                if qa:
                    lines.append(f'   - Newer page says: "{qa}"')
                if qb:
                    lines.append(f'   - Older page says: "{qb}"')
                if reason:
                    lines.append(f"   - **Reason:** {reason}")
                lines.append("")
            else:
                entries, reasons = _collect_group_entries(group)
                first_num = group[0][0]
                nums_label = _group_number_label(group)
                page_titles = ", ".join(dict.fromkeys(f"**{t}**" for t, _, _, _ in entries))
                lines.append(f"{first_num}. {page_titles} (grouped outdated findings #{nums_label})")
                for title, _url, quote, peer in entries:
                    lines.append(f'   - **{title}** says: "{format_quote_for_report(quote, peer)}"')
                for r in reasons:
                    lines.append(f"   - **Reason:** {r}")
                lines.append("")

    if regional:
        lines.extend(["## Different Rules That Look OK (Region or Plan Specific)", ""])
        for group in group_findings_by_shared_quote(regional):
            if len(group) == 1:
                num, f = group[0]
                has_scope_tags = any(k != "scope" and v for k, v in f.scope_a.items()) or any(
                    k != "scope" and v for k, v in f.scope_b.items()
                )
                reason = _plain_reason(f)
                if has_scope_tags:
                    lines.append(
                        f"{num}. **{f.doc_a_title}** ({_format_scope_label(f.scope_a)}) vs. **{f.doc_b_title}** ({_format_scope_label(f.scope_b)}) — different rules for different regions/plans; just check that both are clearly labeled."
                    )
                else:
                    note = reason or f.recommendation or "different rules for different regions, plans, or products; just check that both are clearly labeled."
                    lines.append(f"{num}. **{f.doc_a_title}** vs. **{f.doc_b_title}** — {note}")
                if reason and has_scope_tags:
                    lines.append(f"   - **Reason:** {reason}")
            else:
                entries, reasons = _collect_group_entries(group)
                first_num = group[0][0]
                nums_label = _group_number_label(group)
                page_titles = ", ".join(dict.fromkeys(f"**{t}**" for t, _, _, _ in entries))
                lines.append(f"{first_num}. {page_titles} (grouped findings #{nums_label})")
                for title, _url, quote, peer in entries:
                    lines.append(f'   - **{title}** says: "{format_quote_for_report(quote, peer)}"')
                for r in reasons:
                    lines.append(f"   - **Reason:** {r}")
        lines.append("")

    if not_sorted:
        lines.extend(["## Not Sorted (Needs Manual Review)", ""])
        for group in group_findings_by_shared_quote(not_sorted):
            if len(group) == 1:
                num, f = group[0]
                qa = format_quote_for_report(f.excerpt_a, f.excerpt_b)
                qb = format_quote_for_report(f.excerpt_b, f.excerpt_a)
                reason = _plain_reason(f)
                lines.extend(
                    [
                        f"{num}. **{f.doc_a_title}** vs. **{f.doc_b_title}** (not sorted)",
                        f'   - Page 1 says: "{qa}"',
                        f'   - Page 2 says: "{qb}"',
                    ]
                )
                if reason:
                    lines.append(f"   - **Reason:** {reason}")
                lines.append("")
            else:
                entries, reasons = _collect_group_entries(group)
                first_num = group[0][0]
                nums_label = _group_number_label(group)
                page_titles = ", ".join(dict.fromkeys(f"**{t}**" for t, _, _, _ in entries))
                lines.append(f"{first_num}. {page_titles} (not sorted, grouped findings #{nums_label})")
                for title, _url, quote, peer in entries:
                    lines.append(f'   - **{title}** says: "{format_quote_for_report(quote, peer)}"')
                for r in reasons:
                    lines.append(f"   - **Reason:** {r}")
                lines.append("")

    return "\n".join(lines).strip() + "\n"


def render_audit_client_html(
    report: CorpusAuditReport,
    *,
    report_date: str | None = None,
) -> str:
    """Render a plain-English, client-ready HTML report for shop owners.

    Includes shop name, date, pages checked, numbered findings (grouped when sharing a quote)
    with quotes up to 400 chars (keeping the disagreeing part if longer), clickable page links,
    what to fix, and a clear notice that the check can miss some contradictions.
    Excludes scores, run time, raw `{}` dicts, and internal page/finding IDs.
    """
    display_date = report_date or report.report_date or date.today().strftime("%B %d, %Y")
    indexed = _ordered_indexed_findings(report)
    conflicts = [(n, f) for n, f in indexed if f.finding_type == "ACTIVE_CONFLICT"]
    outdated = [(n, f) for n, f in indexed if f.finding_type == "STALE_SUPERSEDED"]
    regional = [(n, f) for n, f in indexed if f.finding_type == "SCOPE_SPLIT"]
    not_sorted = [(n, f) for n, f in indexed if f.finding_type == "NOT_SORTED"]

    def _page_link_html(title: str, url: str | None) -> str:
        safe_title = html.escape(title)
        if url:
            safe_url = html.escape(url, quote=True)
            return f'<a href="{safe_url}" target="_blank" rel="noopener noreferrer">{safe_title}</a>'
        return f"<strong>{safe_title}</strong>"

    def _render_section(
        heading: str,
        subtitle: str,
        items: list[tuple[int, AuditFinding]],
        default_action: str,
    ) -> str:
        if not items:
            return ""
        cards: list[str] = []
        for group in group_findings_by_shared_quote(items):
            entries, reasons = _collect_group_entries(group)
            num_badge = _group_number_label(group)
            unique_pages: list[str] = []
            seen_pages: set[tuple[str, str | None]] = set()
            for title, url, _q, _p in entries:
                pk = (title.lower(), url)
                if pk not in seen_pages:
                    seen_pages.add(pk)
                    unique_pages.append(_page_link_html(title, url))

            if len(group) == 1 and group[0][1].doc_a_id == group[0][1].doc_b_id:
                page_header = f"{unique_pages[0]} <span class=\"same-page\">(two places on the same page)</span>"
            elif len(unique_pages) == 2:
                page_header = f"{unique_pages[0]} and {unique_pages[1]}"
            else:
                page_header = ", ".join(unique_pages)

            quote_blocks: list[str] = []
            for title, url, quote, peer in entries:
                shown_quote = format_quote_for_report(quote, peer, limit=_MAX_REPORT_QUOTE_CHARS)
                quote_blocks.append(
                    "<div class=\"quote-item\">"
                    f"<div class=\"quote-page\">{_page_link_html(title, url)}</div>"
                    f"<blockquote>&ldquo;{html.escape(shown_quote)}&rdquo;</blockquote>"
                    "</div>"
                )

            if reasons:
                reasons_html = "".join(f"<li>{html.escape(r)}</li>" for r in reasons)
                fix_html = (
                    f"<ul class=\"reason-list\">{reasons_html}</ul>"
                    f"<p class=\"fix-guide\">{html.escape(default_action)}</p>"
                )
            else:
                fix_html = f"<p class=\"fix-guide\">{html.escape(default_action)}</p>"

            cards.append(
                "<article class=\"card\">"
                "<div class=\"card-head\">"
                f"<span class=\"num\">#{html.escape(num_badge)}</span>"
                f"<div class=\"pages\">{page_header}</div>"
                "</div>"
                f"<div class=\"quotes\">{''.join(quote_blocks)}</div>"
                f"<div class=\"fix-box\"><div class=\"fix-label\">What to fix</div>{fix_html}</div>"
                "</article>"
            )

        return (
            "<section class=\"section\">"
            f"<h2>{html.escape(heading)}</h2>"
            f"<p class=\"section-sub\">{html.escape(subtitle)}</p>"
            f"{''.join(cards)}"
            "</section>"
        )

    sections_html = "".join(
        [
            _render_section(
                "Pages That Disagree",
                "These pages tell customers different things about the same rule. Update them so every page matches.",
                conflicts,
                "Pick the rule you want customers to follow and update the other page so both say the same thing.",
            ),
            _render_section(
                "Outdated Pages",
                "One page appears older or archived compared to another page.",
                outdated,
                "Update or remove the older page so customers do not see old terms.",
            ),
            _render_section(
                "Different Rules That May Be Intentional",
                "These differences look specific to a region, plan, or product type.",
                regional,
                "Make sure both pages clearly state who or which products each rule applies to.",
            ),
            _render_section(
                "Needs a Quick Manual Check",
                "We flagged these statements for review but could not sort them automatically.",
                not_sorted,
                "Check both pages to confirm whether the rules should match or stay separate.",
            ),
        ]
    )

    if not sections_html:
        body_main = (
            "<div class=\"empty-state\">"
            "<p><strong>This check found no contradictions. It can miss some.</strong></p>"
            "<p>Review key return, shipping, and warranty pages periodically as your policies change.</p>"
            "</div>"
        )
    else:
        body_main = sections_html

    total_issues = len(conflicts) + len(outdated) + len(regional) + len(not_sorted)
    summary_parts = [f"{report.total_docs} pages checked"]
    if len(conflicts):
        summary_parts.append(f"{len(conflicts)} disagreement(s) to fix")
    if len(outdated):
        summary_parts.append(f"{len(outdated)} outdated page(s)")
    if len(regional):
        summary_parts.append(f"{len(regional)} intentional exception(s)")
    if len(not_sorted):
        summary_parts.append(f"{len(not_sorted)} item(s) to review")
    if total_issues == 0:
        summary_parts.append("0 contradictions found")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Policy Check Report — {html.escape(report.corpus_name)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background: #fafaf9; color: #1c1917; margin: 0; padding: 32px 20px; line-height: 1.55; }}
  .wrap {{ max-width: 860px; margin: 0 auto; }}
  header.hero {{ background: #ffffff; border: 1px solid #e7e5e4; border-radius: 14px; padding: 24px 28px; margin-bottom: 24px; }}
  header.hero h1 {{ margin: 0 0 8px 0; font-size: 26px; font-weight: 700; color: #0c0a09; }}
  .meta-row {{ color: #57534e; font-size: 14px; display: flex; flex-wrap: wrap; gap: 10px 20px; }}
  .notice {{ margin-top: 14px; padding: 10px 14px; background: #fefce8; border: 1px solid #fde047; border-radius: 8px; font-size: 13px; color: #713f12; }}
  .section {{ margin-bottom: 28px; }}
  .section h2 {{ margin: 0 0 4px 0; font-size: 20px; color: #0c0a09; }}
  .section-sub {{ margin: 0 0 14px 0; font-size: 14px; color: #57534e; }}
  .card {{ background: #ffffff; border: 1px solid #e7e5e4; border-radius: 12px; padding: 20px; margin-bottom: 16px; }}
  .card-head {{ display: flex; align-items: baseline; gap: 10px; margin-bottom: 14px; }}
  .num {{ display: inline-block; background: #1c1917; color: #ffffff; font-size: 13px; font-weight: 700; padding: 2px 9px; border-radius: 999px; white-space: nowrap; }}
  .pages {{ font-size: 16px; font-weight: 600; color: #1c1917; }}
  .pages a, .quote-page a {{ color: #0f766e; text-decoration: underline; text-underline-offset: 2px; }}
  .same-page {{ font-weight: 400; font-size: 14px; color: #57534e; }}
  .quotes {{ display: grid; gap: 10px; margin-bottom: 14px; }}
  .quote-item {{ background: #f5f5f4; border-left: 3px solid #a8a29e; border-radius: 6px; padding: 10px 14px; }}
  .quote-page {{ font-size: 13px; font-weight: 600; color: #44403c; margin-bottom: 4px; }}
  blockquote {{ margin: 0; font-size: 14px; color: #1c1917; }}
  .fix-box {{ background: #f0fdfa; border: 1px solid #ccfbf1; border-radius: 8px; padding: 12px 14px; }}
  .fix-label {{ font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: #115e59; margin-bottom: 6px; }}
  .reason-list {{ margin: 0 0 8px 0; padding-left: 18px; font-size: 14px; color: #134e4a; }}
  .fix-guide {{ margin: 0; font-size: 14px; color: #134e4a; }}
  .empty-state {{ background: #ffffff; border: 1px solid #e7e5e4; border-radius: 12px; padding: 24px; text-align: center; color: #44403c; }}
  footer {{ margin-top: 28px; font-size: 13px; color: #78716c; text-align: center; }}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <h1>{html.escape(report.corpus_name)} — Policy Check</h1>
    <div class="meta-row">
      <span><strong>Date:</strong> {html.escape(display_date)}</span>
      <span><strong>Scope:</strong> {html.escape(" · ".join(summary_parts))}</span>
    </div>
    <div class="notice">Note: This check can miss some contradictions. Please review critical policy pages directly as well.</div>
  </header>
  {body_main}
  <footer>This check can miss some contradictions.</footer>
</div>
</body>
</html>"""


def render_audit_markdown(report: CorpusAuditReport) -> str:
    """Render an executive-ready Markdown conflict & stale-policy audit report."""
    lines = [
        f"# DECO-RAG Corpus Conflict Audit: {report.corpus_name}",
        "",
    ]
    if report.model_name:
        lines.append(f"- **Model:** `{report.model_name}`")
    lines.extend(
        [
            f"- **Documents Scanned:** {report.total_docs} ({report.total_chunks} chunks)",
            f"- **Semantic Candidate Pairs Evaluated:** {report.candidate_pairs_checked}",
            f"- **Audit Runtime:** {report.audit_time_ms:.1f} ms",
            f"- **Active Equal-Authority Conflicts (HIGH):** {report.summary_counts.get('ACTIVE_CONFLICT', 0)}",
            f"- **Stale / Superseded Contradictions (MEDIUM):** {report.summary_counts.get('STALE_SUPERSEDED', 0)}",
            f"- **Scope-Disjoint Policy Splits (LOW / Info):** {report.summary_counts.get('SCOPE_SPLIT', 0)}",
            "",
        ]
    )
    if not report.findings:
        lines.append("No contradictions or superseded policy clashes detected above threshold.")
        return "\n".join(lines)

    lines.extend(
        [
            "## Findings",
            "",
            "| ID | Severity | Type | Document A | Document B | Score | Signal |",
            "| :--- | :---: | :--- | :--- | :--- | :---: | :--- |",
        ]
    )
    for f in report.findings:
        lines.append(
            f"| `{f.finding_id}` | **{f.severity}** | `{f.finding_type}` | `{f.doc_a_id}` | `{f.doc_b_id}` | {f.confidence:.2f} | {f.reason} |"
        )

    lines.extend(["", "## Detailed Action Items", ""])
    for f in report.findings:
        lines.extend(
            [
                f"### {f.finding_id} [{f.severity}] {f.finding_type}: `{f.doc_a_id}` vs. `{f.doc_b_id}`",
                f"- **Recommendation:** {f.recommendation}",
                f"- **Doc A (`{f.doc_a_id}`, scope `{f.scope_a}`):** {f.excerpt_a}",
                f"- **Doc B (`{f.doc_b_id}`, scope `{f.scope_b}`):** {f.excerpt_b}",
                "",
            ]
        )
    return "\n".join(lines)


def render_audit_html(report: CorpusAuditReport) -> str:
    """Render a standalone, client-deliverable HTML audit report."""
    cards = []
    badge_colors = {"HIGH": "#dc2626", "MEDIUM": "#d97706", "LOW": "#2563eb"}
    for f in report.findings:
        color = badge_colors.get(f.severity, "#475569")
        cards.append(
            f"""
            <div class="finding">
              <div class="finding-hdr">
                <span class="badge" style="background:{color}">{html.escape(f.severity)}</span>
                <span class="ftype">{html.escape(f.finding_type)}</span>
                <strong>{html.escape(f.finding_id)}: {html.escape(f.doc_a_id)} vs. {html.escape(f.doc_b_id)}</strong>
                <span class="score">score {f.confidence:.2f}</span>
              </div>
              <p class="rec"><strong>Action:</strong> {html.escape(f.recommendation)}</p>
              <div class="grid">
                <div class="box"><div class="lbl">Document A: {html.escape(f.doc_a_title)} ({html.escape(str(f.scope_a))})</div>{html.escape(f.excerpt_a)}</div>
                <div class="box"><div class="lbl">Document B: {html.escape(f.doc_b_title)} ({html.escape(str(f.scope_b))})</div>{html.escape(f.excerpt_b)}</div>
              </div>
              <div class="meta">Signal: {html.escape(f.reason)}</div>
            </div>
            """
        )

    findings_html = "\n".join(cards) if cards else "<p>No conflicts detected above threshold.</p>"
    model_sub = f" &bull; Model: {html.escape(report.model_name)}" if report.model_name else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>DECO-RAG Audit Report — {html.escape(report.corpus_name)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 32px; }}
  .wrap {{ max-width: 1020px; margin: 0 auto; }}
  h1 {{ margin: 0 0 8px 0; font-size: 26px; }}
  .sub {{ color: #475569; margin-bottom: 24px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 28px; }}
  .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; }}
  .kpi .num {{ font-size: 28px; font-weight: 700; }}
  .kpi .cap {{ font-size: 13px; color: #64748b; margin-top: 4px; }}
  .finding {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 16px; }}
  .finding-hdr {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }}
  .badge {{ color: #fff; font-size: 11px; font-weight: 700; padding: 3px 8px; border-radius: 999px; }}
  .ftype {{ font-family: monospace; font-size: 12px; background: #f1f5f9; padding: 2px 7px; border-radius: 6px; }}
  .score {{ margin-left: auto; font-size: 12px; color: #475569; font-family: monospace; }}
  .rec {{ margin: 0 0 12px 0; font-size: 14px; color: #1e293b; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  .box {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; font-size: 13px; line-height: 1.45; }}
  .lbl {{ font-weight: 600; font-size: 12px; color: #334155; margin-bottom: 6px; }}
  .meta {{ margin-top: 10px; font-size: 12px; color: #64748b; font-family: monospace; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>DECO-RAG Corpus Conflict Audit</h1>
  <div class="sub">{html.escape(report.corpus_name)}{model_sub} &bull; {report.total_docs} documents ({report.total_chunks} chunks) &bull; {report.candidate_pairs_checked} candidate pairs checked in {report.audit_time_ms:.1f} ms</div>
  <div class="kpis">
    <div class="kpi"><div class="num" style="color:#dc2626">{report.summary_counts.get('ACTIVE_CONFLICT', 0)}</div><div class="cap">Active Conflicts (HIGH)</div></div>
    <div class="kpi"><div class="num" style="color:#d97706">{report.summary_counts.get('STALE_SUPERSEDED', 0)}</div><div class="cap">Stale / Superseded (MEDIUM)</div></div>
    <div class="kpi"><div class="num" style="color:#2563eb">{report.summary_counts.get('SCOPE_SPLIT', 0)}</div><div class="cap">Scope Splits (LOW)</div></div>
    <div class="kpi"><div class="num">{report.total_docs}</div><div class="cap">Documents Audited</div></div>
  </div>
  {findings_html}
</div>
</body>
</html>"""
