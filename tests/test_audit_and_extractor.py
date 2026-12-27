"""Unit tests for auto-metadata extraction and offline corpus conflict auditing."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import httpx
from typer.testing import CliRunner

from decorag.audit import (
    audit_corpus,
    compute_audit_rebuttal_score,
    extract_audit_metadata,
    extract_contextual_numbers,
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


def test_audit_only_calls_page_older_with_both_real_dates_or_archived() -> None:
    # 1. Different guessed authority ("Legal Terms" vs "FAQ") with NO dates -> ACTIVE_CONFLICT, not older!
    m_terms, d_terms = extract_audit_metadata(
        "Terms of Service Returns",
        "# Terms of Service Returns\nCustomers may return unused items within 30 days of delivery.",
        doc_id="terms_returns",
    )
    m_faq, d_faq = extract_audit_metadata(
        "Returns FAQ",
        "# Returns FAQ\nCustomers may return unused items within 60 days of delivery.",
        doc_id="returns_faq",
    )
    assert not d_terms and not d_faq
    docs_no_dates = [
        SourceDocument(
            doc_id="terms_returns",
            title="Terms of Service Returns",
            content=m_terms.cleaned_content,
            authority=m_terms.authority,
            status=m_terms.status,
            effective_date=m_terms.effective_date,
            scope=m_terms.scope,
        ),
        SourceDocument(
            doc_id="returns_faq",
            title="Returns FAQ",
            content=m_faq.cleaned_content,
            authority=m_faq.authority,
            status=m_faq.status,
            effective_date=m_faq.effective_date,
            scope=m_faq.scope,
        ),
    ]
    rep1 = audit_corpus(
        docs_no_dates,
        embedder=LocalHashEmbedder(dim=384),
        min_cosine=0.15,
        shop_rules=True,
        explicit_date_doc_ids=set(),
    )
    assert rep1.summary_counts["ACTIVE_CONFLICT"] == 1
    assert rep1.summary_counts["STALE_SUPERSEDED"] == 0

    # 2. Only ONE page has a real date (2026) and the other has the default date (2025-01-01) -> ACTIVE_CONFLICT!
    m_dated, d_dated = extract_audit_metadata(
        "Returns Policy",
        "# Returns Policy\nEffective 2026-01-01. Customers may return unused items within 30 days of delivery.",
        doc_id="returns_2026",
    )
    assert d_dated is True
    doc_dated = SourceDocument(
        doc_id="returns_2026",
        title="Returns Policy",
        content=m_dated.cleaned_content,
        authority=m_dated.authority,
        status=m_dated.status,
        effective_date=m_dated.effective_date,
        scope=m_dated.scope,
    )
    rep2 = audit_corpus(
        [doc_dated, docs_no_dates[1]],
        embedder=LocalHashEmbedder(dim=384),
        min_cosine=0.15,
        shop_rules=True,
        explicit_date_doc_ids={"returns_2026"},
    )
    assert rep2.summary_counts["ACTIVE_CONFLICT"] == 1
    assert rep2.summary_counts["STALE_SUPERSEDED"] == 0

    # 3. BOTH pages have real dates (2024 vs 2026) -> STALE_SUPERSEDED!
    m_old, d_old = extract_audit_metadata(
        "Returns Policy (2024)",
        "# Returns Policy (2024)\nEffective 2024-01-01. Customers may return unused items within 60 days of delivery.",
        doc_id="returns_2024",
    )
    assert d_old is True
    doc_old = SourceDocument(
        doc_id="returns_2024",
        title="Returns Policy (2024)",
        content=m_old.cleaned_content,
        authority=m_old.authority,
        status=m_old.status,
        effective_date=m_old.effective_date,
        scope=m_old.scope,
    )
    rep3 = audit_corpus(
        [doc_dated, doc_old],
        embedder=LocalHashEmbedder(dim=384),
        min_cosine=0.15,
        shop_rules=True,
        explicit_date_doc_ids={"returns_2026", "returns_2024"},
    )
    assert rep3.summary_counts["STALE_SUPERSEDED"] == 1
    assert rep3.summary_counts["ACTIVE_CONFLICT"] == 0

    # 4. One page marked archived/deprecated (even without dates) -> STALE_SUPERSEDED!
    m_arch, _ = extract_audit_metadata(
        "Archived Returns Policy",
        "# Archived Returns Policy\nARCHIVED: Customers may return unused items within 60 days of delivery.",
        doc_id="returns_arch",
    )
    assert m_arch.status == DocumentStatus.DEPRECATED
    doc_arch = SourceDocument(
        doc_id="returns_arch",
        title="Archived Returns Policy",
        content=m_arch.cleaned_content,
        authority=m_arch.authority,
        status=m_arch.status,
        effective_date=m_arch.effective_date,
        scope=m_arch.scope,
    )
    rep4 = audit_corpus(
        [docs_no_dates[0], doc_arch],
        embedder=LocalHashEmbedder(dim=384),
        min_cosine=0.15,
        shop_rules=True,
        explicit_date_doc_ids=set(),
    )
    assert rep4.summary_counts["STALE_SUPERSEDED"] == 1
    assert rep4.summary_counts["ACTIVE_CONFLICT"] == 0


def test_audit_region_ignores_contact_us_and_email_us() -> None:
    for doc_id, title, body in [
        ("contact_us", "Contact us", "Please contact us anytime for order support."),
        ("help_page", "Customer Support", "Need help with returns? Simply email us at help@shop.example."),
        ("contact-us", "CONTACT US", "CONTACT US or EMAIL US Monday through Friday."),
        ("about_us", "ABOUT US", "Shop with us and let us know what you think."),
    ]:
        meta, _ = extract_audit_metadata(title, body, doc_id=doc_id)
        assert meta.scope.region is None, f"False US region on {title!r}: {meta.scope}"

    # Real US regional pages still resolve to US
    meta_us, _ = extract_audit_metadata(
        "US Returns Policy",
        "Orders shipped to the United States may be returned within 30 days.",
        doc_id="us_returns",
    )
    assert meta_us.scope.region == "US"


def test_audit_contextual_numbers_compare_by_attribute() -> None:
    # 1. Catch 30 vs 60 day returns EVEN WHEN both pages also say 5 days for refunds
    d1 = SourceDocument(
        doc_id="p1",
        title="Returns Policy",
        content="Customers may return unused items within 30 days of delivery. Refunds are issued within 5 business days.",
    )
    d2 = SourceDocument(
        doc_id="p2",
        title="Returns Guide",
        content="Customers may return unused items within 60 days of delivery. Refunds are issued within 5 business days.",
    )
    n1 = extract_contextual_numbers(d1.content, title=d1.title)
    n2 = extract_contextual_numbers(d2.content, title=d2.title)
    assert n1["return_window"] == {30.0} and n1["refund_time"] == {5.0}
    assert n2["return_window"] == {60.0} and n2["refund_time"] == {5.0}

    rep_clash = audit_corpus(
        [d1, d2],
        embedder=LocalHashEmbedder(dim=384),
        min_cosine=0.15,
        shop_rules=True,
        explicit_date_doc_ids=set(),
    )
    assert rep_clash.summary_counts["ACTIVE_CONFLICT"] == 1
    assert "return_window" in rep_clash.findings[0].reason

    # 2. Do NOT flag a 30-day return window against a 3-day refund time (even if NLI scores high!)
    d_ret = SourceDocument(
        doc_id="ret",
        title="Returns Policy",
        content="Customers may return unused items within 30 days of delivery for a full refund.",
    )
    d_ref = SourceDocument(
        doc_id="ref",
        title="Refund Processing",
        content="Once your returned package arrives, refunds are issued back to your card within 3 business days.",
    )

    class _AggressiveDummyNLI:
        def contradiction_probs(self, pairs: list[tuple[str, str]], **_: object) -> list[float]:
            return [0.95 for _ in pairs]

    rep_diff = audit_corpus(
        [d_ret, d_ref],
        embedder=LocalHashEmbedder(dim=384),
        neural_nli=_AggressiveDummyNLI(),
        min_cosine=0.10,
        shop_rules=True,
        explicit_date_doc_ids=set(),
    )
    assert rep_diff.summary_counts["ACTIVE_CONFLICT"] == 0

    # 3. Catch 2-year vs lifetime warranty, and agree on 2-year vs 24-month warranty
    from decorag.schemas import EvidenceChunk

    c_2y = EvidenceChunk(
        chunk_id="c1", doc_id="w1", title="Warranty",
        text="Every backpack includes a 2-year limited warranty against defects.", chunk_index=0,
    )
    c_life = EvidenceChunk(
        chunk_id="c2", doc_id="w2", title="Guarantee",
        text="Every backpack includes a lifetime warranty against defects.", chunk_index=0,
    )
    c_24m = EvidenceChunk(
        chunk_id="c3", doc_id="w3", title="Support",
        text="Every backpack includes a 24-month warranty against defects.", chunk_index=0,
    )
    score_clash, reason_clash, _ = compute_audit_rebuttal_score(c_2y, c_life)
    assert score_clash >= 0.55 and "warranty_duration" in reason_clash
    score_agree, _, _ = compute_audit_rebuttal_score(c_2y, c_24m)
    assert score_agree == 0.0


def test_web_loader_follows_www_redirect_and_spaces_table_cells() -> None:
    pages = {
        "https://www.shop.example/": (
            "<html><head><title>Shop Home</title></head><body>"
            "<nav><a href='/returns'>Returns</a><a href='https://other.example/x'>External</a></nav>"
            "<h1>Welcome</h1>"
            "<table><tr><th>Plan</th><th>Return Window</th></tr>"
            "<tr><td>Standard</td><td>30 days</td></tr></table>"
            "</body></html>"
        ),
        "https://www.shop.example/returns": (
            "<html><head><title>Returns Policy</title></head><body>"
            "<h1>Returns Policy</h1>"
            "<p>Unused items may be returned within 60 days of delivery for a full refund.</p>"
            "</body></html>"
        ),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url in ("https://shop.example", "https://shop.example/"):
            return httpx.Response(301, headers={"location": "https://www.shop.example/"})
        body = pages.get(url)
        if body is None:
            return httpx.Response(404, text="Not found")
        return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, text=body)

    with httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True) as client:
        docs, _ = load_website_url("https://shop.example/", max_pages=10, client=client)

    assert len(docs) == 2
    home_doc = next(d for d in docs if "Welcome" in d.title or "www.shop.example/" in d.title)
    assert "Plan Return Window" in home_doc.content
    assert "Standard 30 days" in home_doc.content
    assert "PlanReturn" not in home_doc.content
    assert "Standard30" not in home_doc.content


def test_whole_shops_5_benchmark_structure_and_smoke() -> None:
    bench_path = Path("data/benchmarks/audit_whole_shops_5.json")
    data = json.loads(bench_path.read_text(encoding="utf-8"))
    shops = data["shops"]
    assert len(shops) == 5
    for shop in shops:
        assert 8 <= len(shop["pages"]) <= 12
    # Smoke-run the clean control shop to verify zero crashes and CONTACT US doesn't become region=US
    clean_shop = next(s for s in shops if len(s["expected_contradictions"]) == 0)
    contact_page = next(p for p in clean_shop["pages"] if p["doc_id"] == "contact_us")
    meta, _ = extract_audit_metadata(contact_page["title"], contact_page["content"], doc_id=contact_page["doc_id"])
    assert meta.scope.region is None


def test_audit_corpus_default_preserves_pre_pr_spodeg_findings() -> None:
    """Default `audit_corpus(..., shop_rules=False)` must match pre-PR SPODEG findings for paper scripts."""
    docs = [
        # 1. Authority supersession on default date (OFFICIAL_POLICY > INTERNAL_WIKI -> STALE_SUPERSEDED pre-PR)
        SourceDocument(
            doc_id="official_returns",
            title="Official Returns Policy",
            content="Customers may return unused items within 30 days of delivery.",
            authority=AuthorityTier.OFFICIAL_POLICY,
            status=DocumentStatus.ACTIVE,
            effective_date=date(2025, 1, 1),
            scope=EvidenceScope(),
        ),
        SourceDocument(
            doc_id="wiki_returns",
            title="Internal Wiki Returns",
            content="Customers may return unused items within 60 days of delivery.",
            authority=AuthorityTier.INTERNAL_WIKI,
            status=DocumentStatus.ACTIVE,
            effective_date=date(2025, 1, 1),
            scope=EvidenceScope(),
        ),
        # 2. Equal-authority conflict with different flat durations -> ACTIVE_CONFLICT with pre-PR reason format
        SourceDocument(
            doc_id="policy_a",
            title="API Rate Policy A",
            content="Clients are limited to 100 requests per minute on standard endpoints.",
            authority=AuthorityTier.OFFICIAL_POLICY,
            status=DocumentStatus.ACTIVE,
            effective_date=date(2026, 1, 1),
            scope=EvidenceScope(),
        ),
        SourceDocument(
            doc_id="policy_b",
            title="API Rate Policy B",
            content="Clients are limited to 500 requests per minute on standard endpoints.",
            authority=AuthorityTier.OFFICIAL_POLICY,
            status=DocumentStatus.ACTIVE,
            effective_date=date(2026, 1, 1),
            scope=EvidenceScope(),
        ),
        # 3. Scope-disjoint split
        SourceDocument(
            doc_id="eu_fee",
            title="EU Restocking Policy",
            content="Opened EU hardware orders carry a 0% restocking fee.",
            authority=AuthorityTier.OFFICIAL_POLICY,
            status=DocumentStatus.ACTIVE,
            effective_date=date(2026, 1, 1),
            scope=EvidenceScope(region="EU"),
        ),
        SourceDocument(
            doc_id="us_fee",
            title="US Restocking Policy",
            content="Opened US hardware orders carry a 15% restocking fee.",
            authority=AuthorityTier.OFFICIAL_POLICY,
            status=DocumentStatus.ACTIVE,
            effective_date=date(2026, 1, 1),
            scope=EvidenceScope(region="US"),
        ),
    ]

    rep_default = audit_corpus(
        documents=docs,
        embedder=LocalHashEmbedder(dim=384),
        corpus_name="Paper Parity Corpus",
        min_cosine=0.15,
        rebuttal_threshold=0.55,
    )
    assert rep_default.summary_counts == {
        "ACTIVE_CONFLICT": 1,
        "STALE_SUPERSEDED": 1,
        "SCOPE_SPLIT": 1,
    }
    by_type = {f.finding_type: f for f in rep_default.findings}
    stale = by_type["STALE_SUPERSEDED"]
    assert (stale.doc_a_id, stale.doc_b_id) == ("official_returns", "wiki_returns")
    assert "duration_days:[30.0]vs[60.0]" in stale.reason
    assert "INTERNAL_WIKI" in stale.recommendation

    conflict = by_type["ACTIVE_CONFLICT"]
    assert {conflict.doc_a_id, conflict.doc_b_id} == {"policy_a", "policy_b"}
    assert "rate_rpm:[100.0]vs[500.0]" in conflict.reason
    assert "equal-authority" in conflict.recommendation

    scope_split = by_type["SCOPE_SPLIT"]
    assert {scope_split.doc_a_id, scope_split.doc_b_id} == {"eu_fee", "us_fee"}
    assert "percent:[0.0]vs[15.0]" in scope_split.reason

    # Confirm shop_rules=True changes authority-only supersession on default dates to ACTIVE_CONFLICT
    rep_shop = audit_corpus(
        documents=docs,
        embedder=LocalHashEmbedder(dim=384),
        corpus_name="Shop Rules Corpus",
        min_cosine=0.15,
        rebuttal_threshold=0.55,
        shop_rules=True,
    )
    assert rep_shop.summary_counts["STALE_SUPERSEDED"] == 0
    assert rep_shop.summary_counts["ACTIVE_CONFLICT"] == 2


def test_faq_qa_chunking_off_by_default_and_groups_when_enabled() -> None:
    from decorag.ingestion.parser import parse_document_structured

    faq_doc = SourceDocument(
        doc_id="shop_faq",
        title="Shop FAQ",
        content=(
            "# Frequently Asked Questions\n\n"
            "Who pays for return postage?\n\n"
            "You do. We suggest using a tracked service.\n\n"
            "**Q: How long do refunds take?**\n\n"
            "A: Refunds appear within 5 business days.\n\n"
            "Q: Can I exchange sizes?\n"
            "A: Yes, free size exchanges within 30 days.\n"
            "Q: Do gift cards expire?\n"
            "A: No, gift cards never expire.\n"
        ),
    )

    # Default (off): blank-line separated Q and A stay in separate chunks (paper behavior unchanged)
    default_chunks = parse_document_structured(faq_doc)
    assert any(c.text.endswith("Who pays for return postage?") for c in default_chunks)
    assert any("You do. We suggest using a tracked service." in c.text and "Who pays" not in c.text for c in default_chunks)

    # Enabled: every FAQ question stays in the same chunk as its own answer
    faq_chunks = parse_document_structured(faq_doc, keep_faq_qa_together=True)
    assert len(faq_chunks) == 4
    assert "Who pays for return postage?" in faq_chunks[0].text
    assert "You do. We suggest using a tracked service." in faq_chunks[0].text
    assert "How long do refunds take?" in faq_chunks[1].text
    assert "5 business days" in faq_chunks[1].text
    assert "Can I exchange sizes?" in faq_chunks[2].text
    assert "free size exchanges" in faq_chunks[2].text
    assert "Do gift cards expire?" in faq_chunks[3].text
    assert "never expire" in faq_chunks[3].text


def test_audit_cli_turns_on_faq_qa_together_for_website_pages_only(tmp_path: Path, monkeypatch) -> None:
    import decorag.cli as cli_mod

    seen_flags: list[bool] = []
    orig_audit_corpus = cli_mod.audit_corpus

    def spy_audit_corpus(*args, **kwargs):
        seen_flags.append(bool(kwargs.get("keep_faq_qa_together", False)))
        return orig_audit_corpus(*args, **kwargs)

    monkeypatch.setattr("decorag.cli._has_local_ml", lambda: False)
    monkeypatch.setattr("decorag.cli.audit_corpus", spy_audit_corpus)

    # Website URL -> keep_faq_qa_together=True automatically
    web_docs = [
        SourceDocument(
            doc_id="faq",
            title="FAQ (https://shop.example/faq)",
            content="Who pays for return shipping?\n\nCustomers pay for return shipping.",
        ),
        SourceDocument(
            doc_id="returns",
            title="Returns (https://shop.example/returns)",
            content="Return shipping is free for all orders.",
        ),
    ]
    monkeypatch.setattr(
        "decorag.cli.load_website_url",
        lambda url, max_pages=20, mode="fast", llm=None: (web_docs, []),
    )
    runner = CliRunner()
    res_web = runner.invoke(app, ["audit", "https://shop.example", "--out-dir", str(tmp_path / "web_out")])
    assert res_web.exit_code == 0, res_web.output
    assert seen_flags[-1] is True

    # Folder input -> keep_faq_qa_together=False by default, True when --keep-faq-qa is passed
    folder = tmp_path / "my_shop"
    folder.mkdir()
    (folder / "faq.md").write_text("# FAQ\nWho pays for returns?\n\nCustomers pay.\n", encoding="utf-8")
    (folder / "returns.md").write_text("# Returns\nReturns are free.\n", encoding="utf-8")

    res_dir = runner.invoke(app, ["audit", str(folder), "--out-dir", str(tmp_path / "dir_out")])
    assert res_dir.exit_code == 0, res_dir.output
    assert seen_flags[-1] is False

    res_dir_opt = runner.invoke(
        app, ["audit", str(folder), "--keep-faq-qa", "--out-dir", str(tmp_path / "dir_opt_out")]
    )
    assert res_dir_opt.exit_code == 0, res_dir_opt.output
    assert seen_flags[-1] is True


def test_audit_cli_warns_when_benchmark_limits_used_on_other_documents(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("decorag.cli._has_local_ml", lambda: False)
    runner = CliRunner()

    shop_dir = tmp_path / "acme_store"
    shop_dir.mkdir()
    (shop_dir / "returns.md").write_text("# Returns\nReturns accepted within 30 days.\n", encoding="utf-8")
    (shop_dir / "faq.md").write_text("# FAQ\nReturns accepted within 60 days.\n", encoding="utf-8")

    # 1. Default benchmark-tuned limits on other documents -> plain-English warning in CLI (no numbers), numbers in JSON only
    expected_msg = "These limits were tuned on our test data, not on your documents. Results may be less accurate."
    out1 = tmp_path / "out_default"
    r1 = runner.invoke(app, ["audit", str(shop_dir), "--out-dir", str(out1)])
    assert r1.exit_code == 0, r1.output
    norm1 = " ".join(r1.output.split())
    assert f"Warning: {expected_msg}" in norm1
    assert "min_cosine" not in norm1 and "rebuttal_threshold" not in norm1
    rep1 = json.loads((out1 / "audit_report.json").read_text(encoding="utf-8"))
    limit_entries = [w for w in rep1["metadata_warnings"] if w.get("scope") == "limits"]
    assert len(limit_entries) == 1
    assert limit_entries[0]["warning"] == expected_msg
    assert limit_entries[0]["min_cosine"] == 0.25
    assert limit_entries[0]["rebuttal_threshold"] == 0.55

    # 2. Explicit custom limits -> no benchmark-limit warning
    out2 = tmp_path / "out_custom"
    r2 = runner.invoke(
        app,
        ["audit", str(shop_dir), "--min-cosine", "0.30", "--rebuttal-threshold", "0.60", "--out-dir", str(out2)],
    )
    assert r2.exit_code == 0, r2.output
    assert expected_msg not in " ".join(r2.output.split())

    # 3. Benchmark path -> no warning
    bench_dir = tmp_path / "scope_conflict_eval"
    bench_dir.mkdir()
    (bench_dir / "a.md").write_text("# A\nReturns accepted within 30 days.\n", encoding="utf-8")
    (bench_dir / "b.md").write_text("# B\nReturns accepted within 60 days.\n", encoding="utf-8")
    out3 = tmp_path / "out_bench"
    r3 = runner.invoke(app, ["audit", str(bench_dir), "--out-dir", str(out3)])
    assert r3.exit_code == 0, r3.output
    assert expected_msg not in " ".join(r3.output.split())


def test_v2_pipeline_warns_when_benchmark_limits_used_on_other_documents() -> None:
    import warnings

    from decorag.pipelines import V2DecoRAGPipeline
    from decorag.providers.llm import LocalExtractiveLLM
    from decorag.schemas import BenchmarkQuery, EpistemicAction, QueryRequest
    from decorag.storage.memory import MemoryVectorStore

    expected_msg = "These limits were tuned on our test data, not on your documents. Results may be less accurate."
    bench_docs = [
        SourceDocument(
            doc_id="bench_doc_1",
            title="Benchmark Policy",
            content="Returns are allowed within 30 days of delivery.",
        )
    ]
    other_docs = [
        SourceDocument(
            doc_id="customer_doc_1",
            title="Customer Policy",
            content="Warranty covers manufacturing defects for 2 years.",
        )
    ]
    pipe = V2DecoRAGPipeline(
        embedder=LocalHashEmbedder(dim=128),
        llm=LocalExtractiveLLM(),
        store=MemoryVectorStore(),
    )
    pipe.index_documents(bench_docs)

    # 1. Querying without calibrating uses benchmark-tuned default limits -> plain-English UserWarning (no numbers)
    with warnings.catch_warnings(record=True) as caught_uncal:
        warnings.simplefilter("always")
        pipe.query(QueryRequest(query_id="q1", query="What is the return window?"))
    msgs_uncal = [str(w.message) for w in caught_uncal]
    assert expected_msg in msgs_uncal
    assert all("lambda_cov" not in m and "0.42" not in m for m in msgs_uncal)

    # 2. Calibrating on bench_docs and querying bench_docs -> NO warning
    cal_q = [
        BenchmarkQuery(
            query_id="cal1",
            query="What is the return window?",
            split="cal",
            category="clean",
            expected_action=EpistemicAction.ANSWER,
            relevant_doc_ids=["bench_doc_1"],
        )
    ]
    pipe.calibrate(cal_q)
    with warnings.catch_warnings(record=True) as caught_same:
        warnings.simplefilter("always")
        pipe.query(QueryRequest(query_id="q2", query="What is the return window?"))
    assert not any("limits" in str(w.message).lower() for w in caught_same)

    # 3. Replacing indexed documents with OTHER documents without recalibrating -> plain-English UserWarning
    pipe.index_documents(other_docs)
    with warnings.catch_warnings(record=True) as caught_other:
        warnings.simplefilter("always")
        pipe.query(QueryRequest(query_id="q3", query="What is the warranty?"))
    msgs_other = [str(w.message) for w in caught_other]
    assert expected_msg in msgs_other
    assert all("lambda_cov" not in m for m in msgs_other)


def test_v2_pipeline_indexes_faq_page_with_keep_faq_qa_together_off_and_on() -> None:
    from decorag.pipelines import V2DecoRAGPipeline
    from decorag.providers.llm import LocalExtractiveLLM
    from decorag.storage.memory import MemoryVectorStore

    faq_doc = SourceDocument(
        doc_id="shop_faq",
        title="Shop FAQ",
        content=(
            "# FAQ\n\n"
            "Who pays for return postage?\n\n"
            "You do. We suggest using a tracked service.\n\n"
            "How long do refunds take?\n\n"
            "About 5 working days once the parcel reaches us.\n"
        ),
    )

    # Default (keep_faq_qa_together=False): questions and answers are indexed as separate chunks
    store_off = MemoryVectorStore()
    pipe_off = V2DecoRAGPipeline(
        embedder=LocalHashEmbedder(dim=128),
        llm=LocalExtractiveLLM(),
        store=store_off,
    )
    pipe_off.index_documents([faq_doc])
    chunks_off = store_off.all_chunks()
    assert len(chunks_off) == 4
    assert any("Who pays for return postage?" in c.text and "tracked service" not in c.text for c in chunks_off)

    # Enabled (keep_faq_qa_together=True): each question is indexed in the same chunk as its answer
    store_on = MemoryVectorStore()
    pipe_on = V2DecoRAGPipeline(
        embedder=LocalHashEmbedder(dim=128),
        llm=LocalExtractiveLLM(),
        store=store_on,
        keep_faq_qa_together=True,
    )
    pipe_on.index_documents([faq_doc])
    chunks_on = store_on.all_chunks()
    assert len(chunks_on) == 2
    assert "Who pays for return postage?" in chunks_on[0].text
    assert "You do. We suggest using a tracked service." in chunks_on[0].text
    assert "How long do refunds take?" in chunks_on[1].text
    assert "About 5 working days once the parcel reaches us." in chunks_on[1].text
