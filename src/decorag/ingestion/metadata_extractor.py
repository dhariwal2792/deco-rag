"""Ingest-time automatic metadata & applicability-scope extraction for unstructured corpora.

Supports:
1. `extract_metadata_fast`: Deterministic zero-LLM extractor parsing YAML frontmatter,
   lifecycle banners, authority cues, dates, and single-value scope bindings.
2. `extract_metadata_llm`: Optional LLM-assisted JSON metadata extractor with strict
   schema validation and safe fallback to `extract_metadata_fast`.
3. `load_raw_directory`: Recursively ingests raw Markdown/text folders into structured
   `SourceDocument` instances ready for `decorag audit` or live DECO-RAG indexing.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from decorag.providers.llm import BaseLLM
from decorag.schemas import AuthorityTier, DocumentStatus, EvidenceScope, SourceDocument

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_ISO_DATE_RE = re.compile(r"\b(20\d{2})[-/](0[1-9]|1[0-2])[-/](0[1-9]|[12]\d|3[01])\b")
_MONTH_DATE_RE = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+"
    r"(\d{1,2}),?\s+(20\d{2})\b",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(20(?:1\d|2\d))\b")

_DEPRECATED_RE = re.compile(
    r"\b(?:deprecated|superseded|obsolete|archived|retired|legacy|no\s+longer\s+valid|outdated)\b",
    re.IGNORECASE,
)
_DRAFT_RE = re.compile(
    r"(?:^#*\s*draft\b|\bstatus:\s*draft\b|\bdraft\s+(?:policy|proposal|rfc|spec(?:ification)?|note|document|telemetry|disaster)\b|"
    r"\[draft\]|\bwip\b|\bwork\s+in\s+progress\b|\bunapproved\b|\bscratchpad\b|"
    r"\btentative\b[^.\n]{0,40}\b(?:note|policy|draft)\b)",
    re.IGNORECASE | re.MULTILINE,
)

_AUTHORITY_PATTERNS: list[tuple[AuthorityTier, re.Pattern[str]]] = [
    (
        AuthorityTier.SIGNED_LEGAL,
        re.compile(
            r"\b(?:master\s+services\s+agreement|msa|signed\s+legal|legal\s+agreement|"
            r"terms\s+of\s+service|statutory|contract|binding\s+agreement|dpa|gdpr\s+addendum|"
            r"signed\s+policy|regulation|directive)\b",
            re.IGNORECASE,
        ),
    ),
    (
        AuthorityTier.OFFICIAL_POLICY,
        re.compile(
            r"\b(?:official\s+policy|policy|handbook|standard\s+operating\s+procedure|sop|"
            r"compliance|hr-\d+|iam-\d+|sec-\d+|ops-\d+|fin-\d+|sla|guidelines?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        AuthorityTier.ENGINEERING_SPEC,
        re.compile(
            r"\b(?:specification|spec|architecture|api\s+reference|release\s+notes|"
            r"datasheet|catalog|firmware|changelog|pep\s*\d+|documentation|manual)\b",
            re.IGNORECASE,
        ),
    ),
    (
        AuthorityTier.DRAFT_NOTE,
        re.compile(
            r"\b(?:draft\s+note|scratchpad|meeting\s+notes|memo|brainstorm|wip)\b",
            re.IGNORECASE,
        ),
    ),
    (
        AuthorityTier.INTERNAL_WIKI,
        re.compile(
            r"\b(?:wiki|faq|confluence|notion|knowledge\s+base|kb|runbook|ticket|notes)\b",
            re.IGNORECASE,
        ),
    ),
]

_REGION_PATTERNS: dict[str, re.Pattern[str]] = {
    "EU": re.compile(r"\b(?:eu|european\s+union|europe|gdpr|eea)\b", re.IGNORECASE),
    "US": re.compile(r"\b(?:us|u\.s\.|united\s+states|ccpa|california)\b", re.IGNORECASE),
    "UK": re.compile(r"\b(?:uk|united\s+kingdom|uk\s+gdpr)\b", re.IGNORECASE),
    "APAC": re.compile(r"\b(?:apac|asia[-\s]+pacific|singapore|japan|australia)\b", re.IGNORECASE),
    "CA": re.compile(r"\b(?:canada|pipeda)\b", re.IGNORECASE),
}

_VERSION_RE = re.compile(r"\b(?:v|version\s+|python\s+|k8s\s+|kubernetes\s+)(\d+\.\d+(?:\.\d+)?)\b", re.IGNORECASE)

_PLAN_PATTERNS: dict[str, re.Pattern[str]] = {
    "Enterprise": re.compile(r"\benterprise\b", re.IGNORECASE),
    "Pro": re.compile(r"\b(?:pro|professional|business)\s+(?:plan|tier)\b", re.IGNORECASE),
    "Starter": re.compile(r"\b(?:starter|basic|free)\s+(?:plan|tier)\b|\bstarter\b", re.IGNORECASE),
}

_MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


@dataclass
class ExtractedMetadata:
    status: DocumentStatus
    authority: AuthorityTier
    effective_date: date
    scope: EvidenceScope
    confidence: float
    signals: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    cleaned_content: str = ""


def _parse_frontmatter(content: str) -> tuple[dict[str, str], str]:
    """Parse lightweight key: value YAML frontmatter without requiring PyYAML."""
    m = _FRONTMATTER_RE.match(content)
    if not m:
        return {}, content
    raw_fm = m.group(1)
    body = content[m.end() :]
    meta: dict[str, str] = {}
    for line in raw_fm.splitlines():
        if ":" not in line or line.lstrip().startswith("#"):
            continue
        k, v = line.split(":", 1)
        meta[k.strip().lower()] = v.strip().strip("\"'")
    return meta, body


def _parse_date_string(raw: str) -> date | None:
    m_iso = _ISO_DATE_RE.search(raw)
    if m_iso:
        try:
            return date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
        except ValueError:
            pass
    m_mon = _MONTH_DATE_RE.search(raw)
    if m_mon:
        mon = _MONTH_MAP.get(m_mon.group(1)[:3].lower())
        if mon:
            try:
                return date(int(m_mon.group(3)), mon, int(m_mon.group(2)))
            except ValueError:
                pass
    try:
        return datetime.fromisoformat(raw[:10]).date()
    except ValueError:
        return None


def extract_metadata_fast(
    title: str,
    content: str,
    *,
    doc_id: str = "",
    default_date: date | None = None,
) -> ExtractedMetadata:
    """Extract (status, authority, effective_date, scope) deterministically from raw text."""
    fm, body = _parse_frontmatter(content)
    header_window = f"{doc_id} {title}\n{body[:500]}"
    signals: list[str] = []
    warnings: list[str] = []
    conf = 0.55

    # 1. Lifecycle status
    fm_status = fm.get("status", "").lower()
    body_has_dep = bool(_DEPRECATED_RE.search(header_window))
    body_has_draft = bool(_DRAFT_RE.search(header_window))

    if fm_status in ("deprecated", "obsolete", "archived", "superseded"):
        status = DocumentStatus.DEPRECATED
        signals.append(f"frontmatter_status={fm_status}")
        conf += 0.20
    elif fm_status in ("draft", "wip", "proposal"):
        status = DocumentStatus.DRAFT
        signals.append(f"frontmatter_status={fm_status}")
        conf += 0.20
    elif fm_status == "active":
        status = DocumentStatus.ACTIVE
        signals.append("frontmatter_status=active")
        conf += 0.15
        if body_has_dep:
            warnings.append("Conflicting lifecycle cue: frontmatter says active but header mentions deprecated/superseded.")
    elif body_has_dep:
        status = DocumentStatus.DEPRECATED
        signals.append("header_banner=deprecated")
        conf += 0.15
    elif body_has_draft:
        status = DocumentStatus.DRAFT
        signals.append("header_banner=draft")
        conf += 0.12
    else:
        status = DocumentStatus.ACTIVE
        signals.append("default_status=active")

    # 2. Authority tier
    authority = AuthorityTier.OFFICIAL_POLICY
    fm_auth = fm.get("authority", "").upper()
    matched_auth = False
    if fm_auth in AuthorityTier.__members__:
        authority = AuthorityTier[fm_auth]
        signals.append(f"frontmatter_authority={fm_auth}")
        conf += 0.15
        matched_auth = True
    else:
        for tier, pat in _AUTHORITY_PATTERNS:
            if pat.search(header_window):
                authority = tier
                signals.append(f"header_authority={tier.name}")
                conf += 0.10
                matched_auth = True
                break
    if not matched_auth and status == DocumentStatus.DRAFT:
        authority = AuthorityTier.DRAFT_NOTE

    # 3. Effective date
    eff_date = default_date or date(2025, 1, 1)
    for key in ("effective_date", "date", "updated", "last_modified", "created"):
        if key in fm:
            parsed = _parse_date_string(fm[key])
            if parsed:
                eff_date = parsed
                signals.append(f"frontmatter_date={parsed.isoformat()}")
                conf += 0.10
                break
    else:
        parsed_hdr = _parse_date_string(header_window)
        if parsed_hdr:
            eff_date = parsed_hdr
            signals.append(f"header_date={parsed_hdr.isoformat()}")
            conf += 0.08
        else:
            years = [int(y) for y in _YEAR_RE.findall(header_window)]
            if years:
                eff_date = date(max(years), 1, 1)
                signals.append(f"header_year={max(years)}")

    # 4. Applicability scope (only bind when a dimension has a single unambiguous scope in title/frontmatter/header)
    region = fm.get("region") or None
    if not region:
        reg_hits = [r for r, pat in _REGION_PATTERNS.items() if pat.search(f"{doc_id} {title}\n{body[:250]}")]
        if len(reg_hits) == 1:
            region = reg_hits[0]
            signals.append(f"scope_region={region}")

    product_version = fm.get("product_version") or fm.get("version") or None
    if not product_version:
        ver_hits = sorted({f"v{m.group(1)}" for m in _VERSION_RE.finditer(f"{doc_id} {title}\n{body[:250]}")})
        if len(ver_hits) == 1:
            product_version = ver_hits[0]
            signals.append(f"scope_version={product_version}")

    plan_tier = fm.get("plan_tier") or fm.get("tier") or None
    if not plan_tier:
        plan_hits = [p for p, pat in _PLAN_PATTERNS.items() if pat.search(f"{doc_id} {title}\n{body[:250]}")]
        if len(plan_hits) == 1:
            plan_tier = plan_hits[0]
            signals.append(f"scope_plan={plan_tier}")

    return ExtractedMetadata(
        status=status,
        authority=authority,
        effective_date=eff_date,
        scope=EvidenceScope(region=region, product_version=product_version, plan_tier=plan_tier),
        confidence=min(0.99, conf),
        signals=signals,
        warnings=warnings,
        cleaned_content=body.strip(),
    )


_LLM_META_SYSTEM = (
    "Extract document governance metadata as strict JSON with keys: "
    "status ('active'|'deprecated'|'draft'), "
    "authority ('SIGNED_LEGAL'|'OFFICIAL_POLICY'|'ENGINEERING_SPEC'|'INTERNAL_WIKI'|'DRAFT_NOTE'), "
    "effective_date ('YYYY-MM-DD' or null), "
    "region (string or null), product_version (string or null), plan_tier (string or null). "
    "Return ONLY valid JSON."
)


def extract_metadata_llm(
    title: str,
    content: str,
    llm: BaseLLM,
    *,
    doc_id: str = "",
) -> ExtractedMetadata:
    """LLM-assisted metadata extraction with deterministic fallback on parse/schema errors."""
    fallback = extract_metadata_fast(title, content, doc_id=doc_id)
    try:
        res = llm.generate(
            system_prompt=_LLM_META_SYSTEM,
            user_prompt=f"TITLE: {title}\nDOC_ID: {doc_id}\nEXCERPT:\n{fallback.cleaned_content[:1500]}",
            temperature=0.0,
        )
        raw = res.text.strip()
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end == -1:
            return fallback
        parsed = json.loads(raw[start : end + 1])

        st_raw = str(parsed.get("status", "")).lower()
        status = DocumentStatus(st_raw) if st_raw in ("active", "deprecated", "draft") else fallback.status

        au_raw = str(parsed.get("authority", "")).upper()
        authority = AuthorityTier[au_raw] if au_raw in AuthorityTier.__members__ else fallback.authority

        dt_raw = parsed.get("effective_date")
        eff_date = _parse_date_string(str(dt_raw)) if dt_raw else None
        eff_date = eff_date or fallback.effective_date

        scope = EvidenceScope(
            region=parsed.get("region") or fallback.scope.region,
            product_version=parsed.get("product_version") or fallback.scope.product_version,
            plan_tier=parsed.get("plan_tier") or fallback.scope.plan_tier,
        )
        return ExtractedMetadata(
            status=status,
            authority=authority,
            effective_date=eff_date,
            scope=scope,
            confidence=0.85,
            signals=fallback.signals + ["llm_extracted"],
            warnings=fallback.warnings,
            cleaned_content=fallback.cleaned_content,
        )
    except (ValueError, KeyError, TypeError, json.JSONDecodeError, RuntimeError):
        return fallback


def load_raw_directory(
    input_dir: Path,
    *,
    mode: str = "fast",
    llm: BaseLLM | None = None,
) -> tuple[list[SourceDocument], list[dict[str, Any]]]:
    """Ingest raw Markdown/text files from a directory and extract structured governance metadata."""
    docs: list[SourceDocument] = []
    extraction_log: list[dict[str, Any]] = []

    files = sorted(
        p
        for p in input_dir.rglob("*")
        if p.is_file() and not p.name.startswith("._") and p.suffix.lower() in (".md", ".markdown", ".txt", ".rst")
    )
    for path in files:
        raw_text = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(input_dir)
        doc_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(rel.with_suffix(""))).strip("_")

        # Derive title from PEP/RST Title: header, first Markdown H1, or filename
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

        if mode == "llm" and llm is not None:
            meta = extract_metadata_llm(title, raw_text, llm, doc_id=doc_id)
        else:
            meta = extract_metadata_fast(title, raw_text, doc_id=doc_id)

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
                "effective_date": meta.effective_date.isoformat(),
                "scope": meta.scope.model_dump(exclude_none=True),
                "confidence": meta.confidence,
                "signals": meta.signals,
                "warnings": meta.warnings,
            }
        )

    return docs, extraction_log
