"""Audit-only metadata, supersession, and contextual numeric comparison rules.

Kept strictly inside `decorag.audit` so core DECO-RAG pipelines, SPODEG, and
published paper evaluations remain completely untouched.
"""

from __future__ import annotations

import math
import re
from datetime import date
from pathlib import Path
from typing import Any

from decorag.ingestion.metadata_extractor import (
    ExtractedMetadata,
    _parse_date_string,
    _parse_frontmatter,
    extract_metadata_fast,
    extract_metadata_llm,
)
from decorag.providers.llm import BaseLLM
from decorag.retrieval.qrrf import extract_content_tokens, extract_exact_identifiers
from decorag.schemas import DocumentStatus, EvidenceChunk, EvidenceScope, SourceDocument

# ---------------------------------------------------------------------------
# 1. Real-date detection & safe region extraction (audit-only)
# ---------------------------------------------------------------------------

_EXPLICIT_FULL_DATE_RE = re.compile(
    r"\b(?:20\d{2}[-/](?:0[1-9]|1[0-2])[-/](?:0[1-9]|[12]\d|3[01])|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+"
    r"\d{1,2},?\s+20\d{2})\b",
    re.IGNORECASE,
)

_DATE_QUALIFIED_YEAR_RE = re.compile(
    r"(?:\b(?:effective|updated|revised|published|last\s+updated|last\s+modified|as\s+of|dated|archive(?:d)?|deprecated|policy)\b"
    r"[^.\n]{0,24}\b(20(?:1\d|2\d))\b)|(?:\((20(?:1\d|2\d))\))|(?:^#+\s+[^\n]*\b(20(?:1\d|2\d))\b)",
    re.IGNORECASE | re.MULTILINE,
)

_FM_DATE_KEYS = ("effective_date", "date", "updated", "last_modified", "created")

_REGION_UNAMBIGUOUS_PATTERNS: dict[str, re.Pattern[str]] = {
    "EU": re.compile(r"\b(?:eu|european\s+union|europe|gdpr|eea)\b", re.IGNORECASE),
    "US": re.compile(r"\b(?:u\.s\.a?\.?|united\s+states|ccpa|california)\b", re.IGNORECASE),
    "UK": re.compile(r"\b(?:uk|united\s+kingdom|uk\s+gdpr)\b", re.IGNORECASE),
    "APAC": re.compile(r"\b(?:apac|asia[-\s]+pacific|singapore|japan|australia)\b", re.IGNORECASE),
    "CA": re.compile(r"\b(?:canada|pipeda)\b", re.IGNORECASE),
}

# Words immediately preceding bare uppercase "US" that indicate the English pronoun ("CONTACT US", "EMAIL US", etc.)
_PRONOUN_US_PRECEDING_RE = re.compile(
    r"\b(?:contact|email|e-mail|call|tell|ask|join|about|with|for|let|give|send|show|help|"
    r"reach|message|write|visit|follow|notify|why|trust|choose|meet|ping|chat|text|dm|hear\s+from|"
    r"talk\s+to|write\s+to|back\s+to|return\s+to|ship\s+back\s+to|support)\s+US\b",
    re.IGNORECASE,
)

# Bare uppercase "US" (case-sensitive!) — lowercase "us" is NEVER treated as country code US.
_UPPER_US_RE = re.compile(r"(?<![A-Za-z])US(?![A-Za-z])")

# Explicit region prefixes/segments allowed from doc_id (never matching contact_us / about_us / email_us)
_DOC_ID_REGION_PATTERNS: dict[str, re.Pattern[str]] = {
    "EU": re.compile(r"(?:^|[_-])eu(?:[_-]|$)", re.IGNORECASE),
    "US": re.compile(
        r"(?:^us[_-]|[_-]us[_-](?:policy|returns|warranty|shipping|privacy|store|terms|orders|duties|cookies|storefront)|"
        r"(?:refund|return|returns|warranty|shipping|privacy|cookie|cookies|duties|store|policy)[_-]us$)",
        re.IGNORECASE,
    ),
    "UK": re.compile(r"(?:^|[_-])uk(?:[_-]|$)", re.IGNORECASE),
    "APAC": re.compile(r"(?:^|[_-])apac(?:[_-]|$)", re.IGNORECASE),
    "CA": re.compile(r"(?:^|[_-])canada(?:[_-]|$)", re.IGNORECASE),
}


def has_real_date_in_text(title: str, content: str) -> bool:
    """Return True only if frontmatter or header/title contains an explicit date or date-qualified year."""
    fm, body = _parse_frontmatter(content)
    for key in _FM_DATE_KEYS:
        if key in fm and _parse_date_string(fm[key]) is not None:
            return True
    header = f"{title}\n{body[:500]}"
    if _EXPLICIT_FULL_DATE_RE.search(header):
        return True
    return bool(_DATE_QUALIFIED_YEAR_RE.search(header))


def doc_has_real_date(doc: SourceDocument) -> bool:
    """Infer whether a `SourceDocument` carries a real date rather than the default placeholder."""
    if has_real_date_in_text(doc.title, doc.content):
        return True
    # When constructed programmatically with an explicit non-default date (e.g. JSON corpus),
    # treat non-placeholder dates as real dates.
    return doc.effective_date != date(2025, 1, 1)


def _text_mentions_us_region(text: str) -> bool:
    if _REGION_UNAMBIGUOUS_PATTERNS["US"].search(text):
        return True
    # Scrub pronoun phrases like "CONTACT US", "EMAIL US", "ABOUT US" before checking bare uppercase "US"
    scrubbed = _PRONOUN_US_PRECEDING_RE.sub(" ", text)
    return bool(_UPPER_US_RE.search(scrubbed))


def extract_audit_region(title: str, body: str, *, doc_id: str = "", frontmatter: dict[str, str] | None = None) -> str | None:
    """Extract unambiguous region scope without letting 'Contact us' / 'email us' / 'CONTACT US' set US."""
    fm = frontmatter or {}
    if fm.get("region"):
        return fm["region"].strip()

    window = f"{title}\n{body[:350]}"
    hits: list[str] = []
    for reg, pat in _REGION_UNAMBIGUOUS_PATTERNS.items():
        if reg == "US":
            matched = _text_mentions_us_region(window) or bool(_DOC_ID_REGION_PATTERNS["US"].search(doc_id))
        else:
            matched = bool(pat.search(window)) or bool(_DOC_ID_REGION_PATTERNS[reg].search(doc_id))
        if matched:
            hits.append(reg)
    return hits[0] if len(hits) == 1 else None


def extract_audit_metadata(
    title: str,
    content: str,
    *,
    doc_id: str = "",
    mode: str = "fast",
    llm: BaseLLM | None = None,
) -> tuple[ExtractedMetadata, bool]:
    """Audit-specific metadata extraction with safe region parsing and explicit real-date tracking."""
    fm, body = _parse_frontmatter(content)
    if mode == "llm" and llm is not None:
        meta = extract_metadata_llm(title, content, llm, doc_id=doc_id)
    else:
        meta = extract_metadata_fast(title, content, doc_id=doc_id)

    has_real_date = has_real_date_in_text(title, content)
    safe_region = extract_audit_region(title, body, doc_id=doc_id, frontmatter=fm)
    safe_scope = EvidenceScope(
        region=safe_region,
        product_version=meta.scope.product_version,
        plan_tier=meta.scope.plan_tier,
    )
    meta = ExtractedMetadata(
        status=meta.status,
        authority=meta.authority,
        effective_date=meta.effective_date if has_real_date else date(2025, 1, 1),
        scope=safe_scope,
        confidence=meta.confidence,
        signals=meta.signals,
        warnings=meta.warnings,
        cleaned_content=meta.cleaned_content,
    )
    return meta, has_real_date


def load_audit_directory(
    input_dir: Path,
    *,
    mode: str = "fast",
    llm: BaseLLM | None = None,
) -> tuple[list[SourceDocument], list[dict[str, Any]], set[str]]:
    """Load raw Markdown/text files for `decorag audit` using safe audit metadata rules."""
    docs: list[SourceDocument] = []
    extraction_log: list[dict[str, Any]] = []
    real_date_ids: set[str] = set()

    files = sorted(
        p
        for p in input_dir.rglob("*")
        if p.is_file() and not p.name.startswith("._") and p.suffix.lower() in (".md", ".markdown", ".txt", ".rst")
    )
    for path in files:
        raw_text = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(input_dir)
        doc_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(rel.with_suffix(""))).strip("_")

        m_rst_title = re.search(r"^Title:\s*(.+)$", raw_text[:1500], re.MULTILINE)
        m_rst_pep = re.search(r"^PEP:\s*(\d+)$", raw_text[:1500], re.MULTILINE)
        m_h1 = re.search(r"^#\s+(.+)$", raw_text, re.MULTILINE)
        if m_rst_title:
            title = (
                f"PEP {m_rst_pep.group(1).strip()}: {m_rst_title.group(1).strip()}"
                if m_rst_pep
                else m_rst_title.group(1).strip()
            )
        elif m_h1:
            title = m_h1.group(1).strip()
        else:
            title = path.stem.replace("_", " ").replace("-", " ").title()

        meta, has_real_date = extract_audit_metadata(title, raw_text, doc_id=doc_id, mode=mode, llm=llm)
        if has_real_date:
            real_date_ids.add(doc_id)

        docs.append(
            SourceDocument(
                doc_id=doc_id,
                title=title,
                content=meta.cleaned_content,
                authority=meta.authority,
                status=meta.status,
                effective_date=meta.effective_date,
                scope=meta.scope,
            )
        )
        extraction_log.append(
            {
                "doc_id": doc_id,
                "path": str(rel),
                "title": title,
                "status": meta.status.value,
                "authority": meta.authority.name,
                "effective_date": meta.effective_date.isoformat() if has_real_date else None,
                "has_real_date": has_real_date,
                "scope": meta.scope.model_dump(exclude_none=True),
                "confidence": meta.confidence,
                "signals": meta.signals,
                "warnings": meta.warnings,
            }
        )

    return docs, extraction_log, real_date_ids


# ---------------------------------------------------------------------------
# 2. Audit-only supersession rule (NO default date, NO guessed authority!)
# ---------------------------------------------------------------------------


def audit_supersedes(
    e_i: EvidenceChunk,
    e_j: EvidenceChunk,
    *,
    real_date_doc_ids: set[str],
) -> tuple[bool, str]:
    """Return (True, reason) iff `e_i` strictly supersedes `e_j` for `decorag audit`.

    Only calls `e_j` older/outdated when:
      1. `e_i` is ACTIVE and `e_j` is explicitly marked archived/deprecated/draft, OR
      2. Both are ACTIVE on comparable scopes, BOTH pages have real dates, and `e_i.effective_date > e_j.effective_date`.

    Never uses default placeholder dates or guessed authority levels.
    """
    if e_i.chunk_id == e_j.chunk_id or e_i.doc_id == e_j.doc_id:
        return False, ""
    if e_i.scope.is_disjoint_from(e_j.scope):
        return False, ""

    i_active = e_i.status == DocumentStatus.ACTIVE
    j_active = e_j.status == DocumentStatus.ACTIVE
    if i_active and not j_active:
        return True, "archived_status"
    if not i_active:
        return False, ""

    # Both active: require comparable scopes AND real dates on BOTH documents
    if not (e_i.scope.subsumes(e_j.scope) or e_j.scope.subsumes(e_i.scope)):
        return False, ""
    if (
        e_i.doc_id in real_date_doc_ids
        and e_j.doc_id in real_date_doc_ids
        and e_i.effective_date > e_j.effective_date
    ):
        return True, "newer_real_date"
    return False, ""


# ---------------------------------------------------------------------------
# 3. Contextual numeric comparison (compare numbers by what they describe)
# ---------------------------------------------------------------------------

_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n+")

_DURATION_RE = re.compile(
    r"\b(?:"
    r"(\d+(?:\.\d+)?)(?:[-\s]+(?:[a-z]+\s+){0,2})(days?|hours?|months?|years?)|"
    r"(\d+(?:\.\d+)?)[-\s]+(day|hour|month|year)(?=\s+[a-z])|"
    r"day\s+(\d+)"
    r")\b",
    re.IGNORECASE,
)

_LIFETIME_WARRANTY_RE = re.compile(r"\blifetime\s+(?:limited\s+)?(?:warranty|guarantee)\b", re.IGNORECASE)
_NEVER_EXPIRE_RE = re.compile(r"\bnever\s+expires?\b|\bno\s+expiration\b", re.IGNORECASE)
_MONEY_RE = re.compile(r"\$(\d+(?:,\d+)*(?:\.\d+)?)")
_PERCENT_RE = re.compile(r"\b(\d+(?:\.\d+)?)%")
_RATE_RPM_RE = re.compile(r"\b(\d+)\s+(?:[a-z]+\s+)?requests?\s+per\s+minute\b", re.IGNORECASE)
_PAYLOAD_KB_RE = re.compile(r"\b(\d+)\s*kb\b", re.IGNORECASE)
_CHAR_LEN_RE = re.compile(r"\b(\d+)\s+characters?\b", re.IGNORECASE)

_AUDIT_POLARITY_OPPOSITES: list[tuple[re.Pattern[str], re.Pattern[str]]] = [
    (
        re.compile(r"\b(?:mandatory|must\s+be|required)\b", re.IGNORECASE),
        re.compile(r"\b(?:do\s+not\s+require|disabled|optional|not\s+required)\b", re.IGNORECASE),
    ),
]


def _normalize_duration_to_days(val: float, unit: str) -> float:
    u = unit.lower().rstrip("s")
    if u == "hour":
        return round(val / 24.0, 6)
    if u == "day":
        return val
    if u == "month":
        return round(val * 30.0, 4)
    if u == "year":
        return round(val * 360.0, 4)  # 1 year == 12 months == 360 normalized days -> 2 years == 24 months!
    return val


def _classify_duration_slot(clause: str, doc_context: str) -> str:
    """Classify what a duration value in `clause` describes."""
    c = clause.lower()
    ctx = f"{c} {doc_context.lower()}"

    if re.search(r"\b(?:pto|carry\s*over|carryover|vacation|leave)\b", ctx):
        return "pto_carryover_days"
    if re.search(r"\b(?:warrant(?:y|ies|ed)?|legal\s+guarantee|mechanical|electrical|manufacturing\s+defect|repair\s+or\s+replace)\b", c):
        return "warranty_duration"
    if re.search(r"\b(?:damage|damaged|broken|transit)\b", c) and re.search(r"\b(?:report(?:ed|ing)?|claims?|contact(?:ing)?|photos?)\b", c):
        return "damage_claim_window"
    if re.search(r"\b(?:in[-\s]?store\s+pickup|curbside|held\s+at|hold\s+your|store\s+counter|ready[-\s]for[-\s]pickup)\b", c):
        return "pickup_hold_time"
    if re.search(r"\b(?:subscription|auto[-\s]?ship|renewal|billing\s+date)\b", c) and re.search(r"\b(?:cancel(?:lation|ed|ing)?|pause|notice)\b", c):
        return "subscription_cancel_notice"
    if re.search(r"\b(?:cancel|canceling|cancellation|canceled)\b", c) and not re.search(r"\b(?:pickup|hold)\b", c):
        return "order_cancel_window"
    if re.search(r"\b(?:expir(?:e|es|ed|ing|ation)|inactivity|remain\s+valid|stay\s+active|loyalty\s+points?|gift\s+cards?)\b", c):
        return "expiry_duration"
    if re.search(r"\b(?:price\s+match|price\s+adjustment)\b", c):
        return "price_match_window"
    if re.search(r"\b(?:net[-\s]*\d+|invoice\s+terms?)\b", c):
        return "invoice_terms"

    # Crucial separation: refund processing time vs. return eligibility window!
    is_refund_proc = bool(
        re.search(
            r"\brefunds?\s+(?:are|will\s+be|appear|take|typically)?\s*(?:issued|processed|credited|completed|sent|appear|take)|"
            r"\ballow\s+(?:up\s+to\s+)?\d+[^.]{0,30}refund|"
            r"\b(?:inspection|warehouse\s+receives|return\s+arrives|return\s+is\s+approved)[^.]{0,60}refund|"
            r"\bhow\s+long\s+refunds?\s+take|\brefund\s+timeline\b",
            c,
        )
    )
    if is_refund_proc:
        return "refund_time"

    if re.search(r"\b(?:return|returns|returned|send\s+back|sent\s+back|withdrawal|exchange)\b", c):
        return "return_window"

    if re.search(r"\b(?:deliver|delivers|arrives?|takes?\s+\d|shipping|dispatch|transit|ground|express)\b", c):
        return "shipping_delivery_time"

    # Fall back to document title cues only when clause itself is terse
    if re.search(r"\b(?:warrant(?:y|ies|ed)?|guarantee)\b", doc_context.lower()):
        return "warranty_duration"
    if re.search(r"\brefund\s+(?:timeline|speed|processing)\b", doc_context.lower()):
        return "refund_time"
    if re.search(r"\breturn\b", doc_context.lower()):
        return "return_window"
    return "generic_duration"


def _classify_money_slot(clause: str, match_start: int) -> str:
    """Classify what a dollar amount in `clause` describes (threshold vs shipping fee vs voucher, etc.)."""
    # Use a local window around the dollar figure so "$50 free shipping; $7 flat rate" stays separated
    lo = max(0, match_start - 55)
    hi = min(len(clause), match_start + 55)
    local = clause[lo:hi].lower()
    c = clause.lower()

    if re.search(r"\b(?:flat\s+rate|shipping\s+charge|shipping\s+costs?|costs?\s+\$|fee\s+of|pickup\s+fee)\b", local):
        return "shipping_cost"
    if re.search(
        r"\b(?:free|complimentary|no\s+extra\s+charge|on\s+us)\b[^.]{0,50}\bshipping\b|"
        r"\b(?:orders?\s+(?:of|over|under|below|totaling|reaching)|spend\s+at\s+least|minimum\s+spend|cart\s+reaches)\b",
        local,
    ):
        return "free_shipping_threshold"
    if re.search(r"\b(?:voucher|coupon|credit|points)\b", local):
        return "voucher_value"
    if re.search(r"\b(?:shipping\s+costs?|express\s+.*costs?|delivery\s+costs?|flat\s+rate)\b", c):
        return "shipping_cost"
    if re.search(r"\b(?:free\s+.*shipping|complimentary\s+.*shipping|minimum\s+spend)\b", c):
        return "free_shipping_threshold"
    return "generic_money"


def _classify_percent_slot(clause: str) -> str:
    c = clause.lower()
    if re.search(r"\b(?:restocking|pickup\s+fee|deducted)\b", c):
        return "restocking_fee_pct"
    if re.search(r"\b(?:wholesale|discount|off\s+suggested|promo)\b", c):
        return "wholesale_discount_pct"
    if re.search(r"\b(?:service\s+credit|sla|downtime)\b", c):
        return "sla_credit_pct"
    if re.search(r"\b100%\s*(?:of\s+your\s+money\s+back|refund)\b", c):
        return "refund_pct"
    return "generic_percent"


def extract_contextual_numbers(text: str, *, title: str = "") -> dict[str, set[float]]:
    """Extract numeric rules grouped by what they describe (return_window, refund_time, price, etc.)."""
    # Strip leading `[Doc Title]` prefix added by structured chunking before splitting clauses
    clean = text
    if clean.startswith("[") and "] " in clean[:120]:
        clean = clean.split("] ", 1)[1]

    out: dict[str, set[float]] = {}
    clauses = [cl.strip() for cl in _CLAUSE_SPLIT_RE.split(clean) if cl.strip()]

    for clause in clauses:
        # 1. Durations (normalized to days so 2 years == 24 months, 24 hours == 1 day, etc.)
        for m in _DURATION_RE.finditer(clause):
            if m.group(1) is not None and m.group(2) is not None:
                val, unit = float(m.group(1)), m.group(2)
            elif m.group(3) is not None and m.group(4) is not None:
                val, unit = float(m.group(3)), m.group(4)
            elif m.group(5) is not None:
                val, unit = float(m.group(5)), "day"
            else:
                continue
            slot = _classify_duration_slot(clause, title)
            out.setdefault(slot, set()).add(_normalize_duration_to_days(val, unit))

        # Special infinite-duration rules (lifetime warranty, never-expiring gift card)
        if _LIFETIME_WARRANTY_RE.search(clause):
            out.setdefault("warranty_duration", set()).add(math.inf)
        if _NEVER_EXPIRE_RE.search(clause):
            out.setdefault("expiry_duration", set()).add(math.inf)

        # 2. Money values tagged by what the price/threshold describes
        for m in _MONEY_RE.finditer(clause):
            try:
                val = float(m.group(1).replace(",", ""))
            except ValueError:
                continue
            slot = _classify_money_slot(clause, m.start())
            out.setdefault(slot, set()).add(val)

        # 3. Percentages tagged by what the percentage describes
        for m in _PERCENT_RE.finditer(clause):
            try:
                val = float(m.group(1))
            except ValueError:
                continue
            slot = _classify_percent_slot(clause)
            out.setdefault(slot, set()).add(val)

        # 4. Technical dimensions preserved for non-shop enterprise docs
        for slot, pat in (
            ("rate_rpm", _RATE_RPM_RE),
            ("payload_kb", _PAYLOAD_KB_RE),
            ("char_len", _CHAR_LEN_RE),
        ):
            for m in pat.finditer(clause):
                out.setdefault(slot, set()).add(float(m.group(1)))

    return out


def _format_val_set(vals: set[float]) -> list[str | float]:
    out: list[str | float] = []
    for v in sorted(vals):
        out.append("inf" if math.isinf(v) else v)
    return out


_DURATION_SLOTS = frozenset(
    {
        "return_window",
        "refund_time",
        "shipping_delivery_time",
        "warranty_duration",
        "order_cancel_window",
        "subscription_cancel_notice",
        "damage_claim_window",
        "pickup_hold_time",
        "expiry_duration",
        "price_match_window",
        "invoice_terms",
        "pto_carryover_days",
    }
)


def compute_audit_rebuttal_score(e_i: EvidenceChunk, e_j: EvidenceChunk) -> tuple[float, str, bool]:
    """Audit-specific contextual numeric + polarity rebuttal detector.

    Returns `(score, reason, disjoint_typed_slots)`:
    - Compares numbers slot-by-slot (e.g. `return_window` vs `return_window`, `refund_time` vs `refund_time`,
      `free_shipping_threshold` vs `free_shipping_threshold`).
    - Catches 30 vs 60 day returns even when both pages also say 5-day refunds.
    - Does NOT flag a 30-day return window against a 3-day refund time (`disjoint_typed_slots=True`).
    """
    if e_i.doc_id == e_j.doc_id:
        return 0.0, "", False

    if e_i.chunk_type == "table_row" and e_j.chunk_type == "table_row":
        ids_i = set(extract_exact_identifiers(e_i.text))
        ids_j = set(extract_exact_identifiers(e_j.text))
        if ids_i and ids_j and ids_i.isdisjoint(ids_j):
            return 0.0, "", False

    toks_i = set(extract_content_tokens(f"{e_i.title} {e_i.text}"))
    toks_j = set(extract_content_tokens(f"{e_j.title} {e_j.text}"))
    if not toks_i or not toks_j:
        return 0.0, "", False

    overlap = len(toks_i & toks_j) / min(len(toks_i), len(toks_j))
    if overlap < 0.16:
        return 0.0, "", False

    c_i = extract_contextual_numbers(e_i.text, title=e_i.title)
    c_j = extract_contextual_numbers(e_j.text, title=e_j.title)
    shared_slots = set(c_i) & set(c_j)

    clashes: list[str] = []
    for slot in sorted(shared_slots):
        # Never compare generic fallback buckets blindly across unrelated topics unless overlap is strong
        if slot.startswith("generic_") and overlap < 0.35:
            continue
        if c_i[slot].isdisjoint(c_j[slot]):
            clashes.append(f"{slot}:{_format_val_set(c_i[slot])}vs{_format_val_set(c_j[slot])}")

    polarity_clash = False
    for pos_pat, neg_pat in _AUDIT_POLARITY_OPPOSITES:
        if (pos_pat.search(e_i.text) and neg_pat.search(e_j.text)) or (
            neg_pat.search(e_i.text) and pos_pat.search(e_j.text)
        ):
            polarity_clash = True
            clashes.append("polarity_opposite")
            break

    # Detect when both chunks describe ONLY disjoint specific duration slots (e.g., return_window vs refund_time)
    typed_dur_i = set(c_i) & _DURATION_SLOTS
    typed_dur_j = set(c_j) & _DURATION_SLOTS
    disjoint_typed_slots = (
        bool(typed_dur_i)
        and bool(typed_dur_j)
        and typed_dur_i.isdisjoint(typed_dur_j)
        and not clashes
    )

    if not clashes:
        return 0.0, "", disjoint_typed_slots

    strength = min(0.99, 0.55 + 0.35 * overlap + (0.10 if len(clashes) >= 2 or polarity_clash else 0.0))
    return float(strength), "; ".join(clashes), False
