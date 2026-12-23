"""Unit tests for auto-metadata extraction and offline corpus conflict auditing."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from decorag.audit import audit_corpus, render_audit_html, render_audit_markdown
from decorag.ingestion.metadata_extractor import extract_metadata_fast, load_raw_directory
from decorag.providers.embeddings import LocalHashEmbedder
from decorag.schemas import AuthorityTier, DocumentStatus, EvidenceScope, SourceDocument


def test_fast_metadata_extractor_frontmatter_and_banners() -> None:
    raw_dep = """---
title: Legacy Refund Wiki
status: deprecated
effective_date: 2024-03-10
region: US
---
# Legacy Refund Wiki
Customers in the US receive a 45-day refund window.
"""
    m1 = extract_metadata_fast("Legacy Refund Wiki", raw_dep, doc_id="wiki_refund_2024")
    assert m1.status == DocumentStatus.DEPRECATED
    assert m1.authority == AuthorityTier.INTERNAL_WIKI
    assert m1.effective_date == date(2024, 3, 10)
    assert m1.scope.region == "US"

    raw_eu = """# Master Services Agreement - EU Privacy Addendum (2026)
Under GDPR, EU customers receive a 14-day statutory withdrawal period with 0% restocking fee.
"""
    m2 = extract_metadata_fast("Master Services Agreement - EU Privacy Addendum (2026)", raw_eu)
    assert m2.status == DocumentStatus.ACTIVE
    assert m2.authority == AuthorityTier.SIGNED_LEGAL
    assert m2.effective_date == date(2026, 1, 1)
    assert m2.scope.region == "EU"


def test_offline_corpus_auditor_separates_conflict_supersession_and_scope(tmp_path: Path) -> None:
    (tmp_path / "hr_handbook.md").write_text(
        "# Employee Handbook PTO Policy\nEffective 2026-01-01.\nEmployees may carry over a maximum of 5 unused PTO days per year.\n",
        encoding="utf-8",
    )
    (tmp_path / "hr_12_policy.md").write_text(
        "# Policy HR-12 PTO Carryover\nEffective 2026-01-01.\nEmployees may carry over up to 10 unused PTO days per year.\n",
        encoding="utf-8",
    )
    (tmp_path / "legacy_sla_draft.md").write_text(
        "# DRAFT Legacy SLA Notes (Deprecated 2024)\nEnterprise SLA provides a 10% service credit for downtime.\n",
        encoding="utf-8",
    )
    (tmp_path / "sla_msa_2026.md").write_text(
        "# Master Services Agreement SLA (2026)\nEnterprise SLA provides a 15% service credit for downtime.\n",
        encoding="utf-8",
    )
    (tmp_path / "refund_eu.md").write_text(
        "# EU Refund Policy (2026)\nOpened EU hardware orders carry a 0% restocking fee.\n",
        encoding="utf-8",
    )
    (tmp_path / "refund_us.md").write_text(
        "# US Refund Policy (2026)\nOpened US hardware orders carry a 10% restocking fee.\n",
        encoding="utf-8",
    )

    docs, log = load_raw_directory(tmp_path, mode="fast")
    assert len(docs) == 6
    assert len(log) == 6

    report = audit_corpus(
        documents=docs,
        embedder=LocalHashEmbedder(dim=256),
        corpus_name="Test Corp",
        min_cosine=0.15,
        rebuttal_threshold=0.55,
    )
    assert report.summary_counts["ACTIVE_CONFLICT"] >= 1
    assert report.summary_counts["STALE_SUPERSEDED"] >= 1
    assert report.summary_counts["SCOPE_SPLIT"] >= 1

    md = render_audit_markdown(report)
    html_out = render_audit_html(report)
    assert "ACTIVE_CONFLICT" in md
    assert "STALE_SUPERSEDED" in md
    assert "SCOPE_SPLIT" in md
    assert "<!DOCTYPE html>" in html_out


def test_audit_handles_explicit_mislabeled_warning() -> None:
    raw_bad = """---
status: active
---
# Deprecated Onboarding Policy
DEPRECATED: This policy is obsolete and superseded by HR-2026.
"""
    m = extract_metadata_fast("Deprecated Onboarding Policy", raw_bad)
    assert m.warnings, "Expected warning when frontmatter says active but header says deprecated"
    doc = SourceDocument(
        doc_id="d1",
        title="t1",
        content=m.cleaned_content,
        authority=m.authority,
        status=m.status,
        scope=EvidenceScope(),
    )
    assert doc.status == DocumentStatus.ACTIVE
