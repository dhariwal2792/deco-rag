"""Shared helpers for RealConflict-1000 deterministic evidence miners."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from benchmarks.realconflict.schema import (
    ConflictType,
    Domain,
    EvidencePassage,
    Provenance,
    audit_header_leakage,
    sha256_text,
    strip_lifecycle_headers,
)

RAW_DIR = Path("data/realconflict_raw")
CAND_DIR = Path("data/realconflict_raw/candidates")


def make_passage(
    *,
    passage_id: str,
    doc_id: str,
    domain: Domain,
    title: str,
    raw_text: str,
    role: str,
    source_name: str,
    url: str,
    license_name: str,
    identifier: str,
    revision: str | None = None,
    publication_date: str | None = None,
    section: str | None = None,
    scope_label: str | None = None,
    native_status: str | None = None,
) -> EvidencePassage | None:
    """Create a validated, header-free-audited EvidencePassage."""
    raw_clean = raw_text.strip()
    if len(raw_clean) < 100:
        return None
    hf = strip_lifecycle_headers(raw_clean, domain)
    # Truncate overly long passages cleanly on paragraph/sentence boundary
    if len(hf) > 1800:
        cut = hf[:1800]
        last_nl = cut.rfind("\n")
        last_dot = cut.rfind(". ")
        split_at = max(last_nl, last_dot + 1)
        hf = cut[: split_at if split_at > 600 else 1800].strip()
    if len(hf) < 90:
        return None
    leaks = audit_header_leakage(hf)
    if leaks:
        return None
    return EvidencePassage(
        passage_id=passage_id,
        doc_id=doc_id,
        domain=domain,
        title=title,
        raw_text=raw_clean[:2500],
        header_free_text=hf,
        role=role,
        scope_label=scope_label,
        native_status=native_status,
        provenance=Provenance(
            source_name=source_name,
            url=url,
            license=license_name,
            identifier=identifier,
            revision=revision,
            publication_date=publication_date,
            section=section,
            sha256_raw=sha256_text(raw_clean[:2500]),
        ),
    )


def save_candidates(domain_name: str, cases: list[dict[str, Any]]) -> Path:
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    out = CAND_DIR / f"{domain_name}_candidates.json"
    out.write_text(json.dumps(cases, indent=2), encoding="utf-8")
    from collections import Counter

    counts = Counter(c["conflict_type"] for c in cases)
    print(f"[{domain_name}] saved {len(cases)} candidate cases -> {out} | {dict(counts)}")
    return out


def clean_markdown(text: str) -> str:
    """Lightly clean markdown links/badges while keeping authentic prose intact."""
    text = re.sub(r"!\[[^\]]*\]\([^\)]+\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    text = re.sub(r"\{\{<\s*[^>]+\s*>\}\}", "", text)
    text = re.sub(r"\{\{%\s*[^%]+\s*%\}\}", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (heading, body) sections."""
    # Remove YAML frontmatter first
    body = re.sub(r"\A---\s*\n.*?\n---\s*\n", "", text, flags=re.DOTALL)
    parts = re.split(r"(?m)^(#{1,4}\s+.+)$", body)
    sections: list[tuple[str, str]] = []
    curr_h = "Overview"
    buf: list[str] = []
    for p in parts:
        if re.match(r"^#{1,4}\s+", p):
            joined = "\n".join(buf).strip()
            if len(joined) >= 140:
                sections.append((curr_h, joined))
            curr_h = p.lstrip("#").strip()
            buf = []
        else:
            buf.append(p)
    joined = "\n".join(buf).strip()
    if len(joined) >= 140:
        sections.append((curr_h, joined))
    return sections


def make_candidate_case(
    *,
    case_id: str,
    domain: Domain,
    group_id: str,
    conflict_type: ConflictType,
    passages: list[EvidencePassage],
    label_certification: str,
    generation_hint: str,
    known_query: str | None = None,
    known_answers: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "domain": domain.value,
        "group_id": group_id,
        "conflict_type": conflict_type.value,
        "label_certification": label_certification,
        "generation_hint": generation_hint,
        "known_query": known_query,
        "known_answers": known_answers or [],
        "passages": [p.model_dump() for p in passages],
        "extra": extra or {},
    }
