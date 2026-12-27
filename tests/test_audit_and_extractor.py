"""Unit tests for auto-metadata extraction and offline corpus conflict auditing."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import httpx
from typer.testing import CliRunner

from decorag.audit import (
    audit_corpus,
    is_website_url,
    load_website_url,
    render_audit_html,
    render_audit_markdown,
    render_audit_summary,
)
from decorag.cli import app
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


def test_audit_cli_plain_install_fallback_and_install_message(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "returns.md").write_text(
        "# Returns Policy\nUnused items may be returned within 30 days of delivery for a full refund.\n",
        encoding="utf-8",
    )
    (tmp_path / "guide.md").write_text(
        "# Shipping and Returns Guide\nUnused items may be returned within 60 days of delivery for a full refund.\n",
        encoding="utf-8",
    )

    monkeypatch.setattr("decorag.cli._has_local_ml", lambda: False)
    runner = CliRunner()
    out_dir = tmp_path / "audit_out"

    # Default invocation works after a plain install without crashing
    res_plain = runner.invoke(app, ["audit", str(tmp_path), "--out-dir", str(out_dir)])
    assert res_plain.exit_code == 0, res_plain.output
    assert 'pip install "deco-rag[local-ml]"' in res_plain.output
    assert "Fix These First" in res_plain.output
    assert (out_dir / "audit_summary.md").exists()

    # Explicitly asking for --neural without local-ml gives clear install instructions
    res_neural = runner.invoke(app, ["audit", str(tmp_path), "--neural", "--out-dir", str(out_dir)])
    assert res_neural.exit_code == 2
    assert 'pip install "deco-rag[local-ml]"' in res_neural.output
    assert "--no-neural" in res_neural.output


def test_web_loader_crawls_same_host_policy_pages_and_splits_single_page() -> None:
    assert is_website_url("https://shop.example.com")
    assert is_website_url("http://localhost:8000/returns")
    assert not is_website_url("data/policies")

    pages = {
        "https://shop.example.com/": (
            "<html><head><title>Acme Shop</title></head><body>"
            "<nav><a href='/returns'>Returns</a><a href='/shipping'>Shipping</a>"
            "<a href='https://other.example.org/returns'>External</a></nav>"
            "<h1>Welcome to Acme Shop</h1><p>Quality outdoor gear shipped directly to your door.</p>"
            "</body></html>"
        ),
        "https://shop.example.com/returns": (
            "<html><head><title>Returns Policy</title></head><body>"
            "<h1>Returns Policy</h1>"
            "<p>Unused items may be returned within 30 days of delivery for a full refund.</p>"
            "</body></html>"
        ),
        "https://shop.example.com/shipping": (
            "<html><head><title>Shipping and Returns</title></head><body>"
            "<h1>Shipping and Returns</h1>"
            "<p>Unused items may be returned within 60 days of delivery for a full refund.</p>"
            "</body></html>"
        ),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        body = pages.get(str(request.url))
        if body is None:
            return httpx.Response(404, text="Not found")
        return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, text=body)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        docs, log = load_website_url("https://shop.example.com/", max_pages=10, client=client)

    assert len(docs) == 3
    assert len(log) == 3
    assert all("other.example.org" not in d.title for d in docs)

    report = audit_corpus(
        documents=docs,
        embedder=LocalHashEmbedder(dim=384),
        corpus_name="https://shop.example.com/",
        min_cosine=0.25,
        rebuttal_threshold=0.55,
    )
    assert report.summary_counts["ACTIVE_CONFLICT"] >= 1
    summary = render_audit_summary(report)
    assert "Fix These First" in summary
    assert "SPODEG" not in summary
    assert "nli_contra" not in summary

    # Single-page URL with multiple H2 sections splits into separate section docs
    single_html = (
        "<html><head><title>Policies</title></head><body>"
        "<h1>Store Policies</h1>"
        "<h2>Returns Window</h2><p>Customers may return unused items within 30 days of delivery for a full refund.</p>"
        "<h2>Holiday FAQ</h2><p>Customers may return unused items within 60 days of delivery for a full refund.</p>"
        "</body></html>"
    )
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, headers={"content-type": "text/html"}, text=single_html)
        )
    ) as client:
        sec_docs, _ = load_website_url("https://shop.example.com/policies", max_pages=1, client=client)
    assert len(sec_docs) == 2


def test_audit_cli_accepts_website_url(tmp_path: Path, monkeypatch) -> None:
    docs = [
        SourceDocument(
            doc_id="returns",
            title="Returns Policy (https://shop.example.com/returns)",
            content="Unused items may be returned within 30 days of delivery for a full refund.",
            authority=AuthorityTier.OFFICIAL_POLICY,
            status=DocumentStatus.ACTIVE,
            scope=EvidenceScope(),
        ),
        SourceDocument(
            doc_id="guide",
            title="Returns Guide (https://shop.example.com/guide)",
            content="Unused items may be returned within 60 days of delivery for a full refund.",
            authority=AuthorityTier.OFFICIAL_POLICY,
            status=DocumentStatus.ACTIVE,
            scope=EvidenceScope(),
        ),
    ]
    monkeypatch.setattr("decorag.cli._has_local_ml", lambda: False)
    monkeypatch.setattr(
        "decorag.cli.load_website_url",
        lambda url, max_pages=20, mode="fast", llm=None: (docs, []),
    )
    runner = CliRunner()
    out_dir = tmp_path / "web_audit"
    res = runner.invoke(app, ["audit", "https://shop.example.com", "--out-dir", str(out_dir)])
    assert res.exit_code == 0, res.output
    assert "Policy Check Summary: https://shop.example.com" in res.output
    assert "1 contradiction(s) to fix" in res.output


def test_shop_40_benchmark_structure() -> None:
    bench_path = Path("data/benchmarks/audit_shop_40.json")
    data = json.loads(bench_path.read_text(encoding="utf-8"))
    pairs = data["pairs"]
    assert len(pairs) == 40
    assert sum(1 for p in pairs if p["is_contradiction"]) == 20
    assert sum(1 for p in pairs if not p["is_contradiction"]) == 20
    cats = {p["category"] for p in pairs}
    assert "returns_window_30_vs_60" in cats
    assert "warranty_2year_vs_lifetime" in cats
    assert "eu_vs_us_returns_both_correct" in cats
