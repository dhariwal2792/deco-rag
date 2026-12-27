"""Unit tests for `decorag audit --llm`, main-content web reader, and exact-quote filtering."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from decorag.audit import (
    LLMAuditConfig,
    LLMAuditError,
    audit_corpus_llm,
    load_llm_audit_config,
    load_raw_pages_for_llm,
    load_website_url,
    quote_exists_verbatim,
    render_audit_html,
    render_audit_markdown,
    render_audit_summary,
)
from decorag.audit.llm_auditor import _PASS1_SYSTEM, _PASS2_SYSTEM
from decorag.cli import app
from decorag.schemas import SourceDocument


def test_web_loader_keeps_main_content_and_drops_menus_cart_and_loading() -> None:
    pages = {
        "https://shop.example/": (
            "<html><head><title>Home</title></head><body>"
            "<header><nav><a href='/returns'>Returns</a><a href='/faq'>FAQ</a></nav>"
            "<div class='cart-badge'>Cart (0)</div></header>"
            "<div class='spinner'>Loading...</div>"
            "<main>"
            "<h1>Welcome to TrailShop</h1>"
            "<p>Cart (2)</p>"
            "<p>Loading products...</p>"
            "<p>All outdoor gear ships directly from our Colorado warehouse within two business days.</p>"
            "</main>"
            "<aside>Sidebar Promo Menu</aside>"
            "<footer>Copyright Footer Menu</footer>"
            "</body></html>"
        ),
        "https://shop.example/returns": (
            "<html><head><title>Returns</title></head><body>"
            "<div role='navigation'><a href='/'>Home</a> Menu Link</div>"
            "<div class='mini-cart'>0 items in cart</div>"
            "<p>Loading</p>"
            "<main><h1>Returns Policy</h1>"
            "<p>Return unused items within 30 days of delivery for a full refund.</p></main>"
            "</body></html>"
        ),
        "https://shop.example/faq": (
            "<html><head><title>FAQ</title></head><body>"
            "<main><h1>FAQ</h1>"
            "<p>Return unused items within 60 days of delivery for a full refund.</p></main>"
            "</body></html>"
        ),
    }

    def handler(req: httpx.Request) -> httpx.Response:
        body = pages.get(str(req.url))
        if body is None:
            return httpx.Response(404, text="Not found")
        return httpx.Response(200, headers={"content-type": "text/html"}, text=body)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        docs, _ = load_website_url("https://shop.example/", max_pages=10, client=client, extract_metadata=False)

    assert len(docs) == 3
    home = next(d for d in docs if "Welcome to TrailShop" in d.content)
    assert "Colorado warehouse" in home.content
    assert "Cart (0)" not in home.content
    assert "Cart (2)" not in home.content
    assert "Loading" not in home.content
    assert "Sidebar Promo Menu" not in home.content
    assert "Copyright Footer Menu" not in home.content

    ret = next(d for d in docs if "Returns Policy" in d.content)
    assert "30 days" in ret.content
    assert "Menu Link" not in ret.content
    assert "0 items in cart" not in ret.content
    assert "Loading" not in ret.content


def test_llm_auditor_two_pass_multi_per_pair_same_page_and_exact_quote_filter() -> None:
    docs = [
        SourceDocument(
            doc_id="returns",
            title="Returns Policy",
            content=(
                "Customers may return unused items within 30 days of delivery. "
                "Return shipping is free with a prepaid label. "
                "Refunds are issued in 5 business days, though later we say refunds take 14 business days."
            ),
        ),
        SourceDocument(
            doc_id="faq",
            title="Store FAQ",
            content=(
                "We accept returns within 60 days of delivery. "
                "Customers must pay return shipping on all orders. "
                "Refunds take 5 business days."
            ),
        ),
        SourceDocument(
            doc_id="old_policy",
            title="Archived 2022 Policy",
            content="ARCHIVED 2022: Free shipping starts at $35.",
        ),
        SourceDocument(
            doc_id="shipping",
            title="Shipping 2026",
            content="Updated 2026: Free shipping starts at $50.",
        ),
        SourceDocument(
            doc_id="eu_terms",
            title="EU Terms",
            content="For EU customers, statutory returns are 14 days.",
        ),
    ]

    calls: list[tuple[str, str]] = []

    def fake_llm(sys_prompt: str, user_prompt: str) -> str:
        calls.append((sys_prompt, user_prompt))
        if len(calls) == 1:
            return json.dumps(
                {
                    "candidates": [
                        # 1 & 2: Two separate contradictions between the SAME two pages (returns vs faq)
                        {
                            "id": "C1",
                            "page_a": "returns",
                            "quote_a": "Customers may return unused items within 30 days of delivery.",
                            "page_b": "faq",
                            "quote_b": "We accept returns within 60 days of delivery.",
                            "summary": "30-day vs 60-day return window.",
                        },
                        {
                            "id": "C2",
                            "page_a": "returns",
                            "quote_a": "Return shipping is free with a prepaid label.",
                            "page_b": "faq",
                            "quote_b": "Customers must pay return shipping on all orders.",
                            "summary": "Free return shipping vs customer pays.",
                        },
                        # 3: Within-one-page contradiction (returns vs returns)
                        {
                            "id": "C3",
                            "page_a": "returns",
                            "quote_a": "Refunds are issued in 5 business days",
                            "page_b": "returns",
                            "quote_b": "refunds take 14 business days.",
                            "summary": "Page contradicts itself on refund time.",
                        },
                        # 4: Outdated page (with explicit ARCHIVED + dates)
                        {
                            "id": "C4",
                            "page_a": "old_policy",
                            "quote_a": "ARCHIVED 2022: Free shipping starts at $35.",
                            "page_b": "shipping",
                            "quote_b": "Updated 2026: Free shipping starts at $50.",
                            "summary": "Archived 2022 shipping threshold replaced by 2026.",
                        },
                        # 5: Valid exception (EU region)
                        {
                            "id": "C5",
                            "page_a": "returns",
                            "quote_a": "Customers may return unused items within 30 days of delivery.",
                            "page_b": "eu_terms",
                            "quote_b": "For EU customers, statutory returns are 14 days.",
                            "summary": "EU statutory exception.",
                        },
                        # 6: Different rules -> dropped by Pass 2
                        {
                            "id": "C6",
                            "page_a": "returns",
                            "quote_a": "Customers may return unused items within 30 days of delivery.",
                            "page_b": "faq",
                            "quote_b": "Refunds take 5 business days.",
                            "summary": "Return window vs refund time.",
                        },
                        # 7: Wrong/fabricated quote -> MUST be dropped in code!
                        {
                            "id": "C7",
                            "page_a": "returns",
                            "quote_a": "Customers may return items within 30 days ONLY.",
                            "page_b": "faq",
                            "quote_b": "We accept returns within 60 days of delivery.",
                            "summary": "Fabricated quote.",
                        },
                    ]
                }
            )
        return json.dumps(
            {
                "verified": [
                    {"id": "C1", "label": "real_contradiction", "reason": "30 vs 60 days on same rule."},
                    {"id": "C2", "label": "real_contradiction", "reason": "Free vs paid return shipping."},
                    {"id": "C3", "label": "real_contradiction", "reason": "5 vs 14 days on same page."},
                    {
                        "id": "C4",
                        "label": "outdated_page",
                        "reason": "2022 page is explicitly archived.",
                        "newer_page": "shipping",
                        "older_page": "old_policy",
                    },
                    {"id": "C5", "label": "valid_exception", "reason": "EU customers have distinct rule."},
                    {"id": "C6", "label": "drop", "reason": "Return window vs refund time are different rules."},
                    {"id": "C7", "label": "real_contradiction", "reason": "Kept by LLM but has wrong quote."},
                ]
            }
        )

    cfg = LLMAuditConfig(provider="anthropic", model="claude-haiku-4-5-20251001", api_key="test-key")
    wrong_quotes: list[dict[str, object]] = []
    report = audit_corpus_llm(
        docs,
        corpus_name="Demo Shop",
        config=cfg,
        llm_caller=fake_llm,
        wrong_quotes_out=wrong_quotes,
    )

    # Exactly 2 LLM requests (Pass 1 + Pass 2)
    assert len(calls) == 2
    assert report.model_name == "claude-haiku-4-5-20251001"
    # 3 real contradictions (2 between returns/faq + 1 within returns), C7 dropped by code quote check!
    assert report.summary_counts == {
        "ACTIVE_CONFLICT": 3,
        "STALE_SUPERSEDED": 1,
        "SCOPE_SPLIT": 1,
    }
    assert report.dropped_wrong_quotes == 1
    assert len(wrong_quotes) == 1 and wrong_quotes[0]["id"] == "C7"

    # Outdated page placed newer in doc_a and older in doc_b
    stale = next(f for f in report.findings if f.finding_type == "STALE_SUPERSEDED")
    assert (stale.doc_a_id, stale.doc_b_id) == ("shipping", "old_policy")

    # Model name appears in all rendered reports
    summary = render_audit_summary(report)
    md = render_audit_markdown(report)
    html_out = render_audit_html(report)
    assert "claude-haiku-4-5-20251001" in summary
    assert "claude-haiku-4-5-20251001" in md
    assert "claude-haiku-4-5-20251001" in html_out
    assert "(contradiction on the same page)" in summary


def test_llm_auditor_zero_contradictions_summary_wording() -> None:
    docs = [SourceDocument(doc_id="p1", title="Policy", content="Returns accepted within 30 days.")]
    cfg = LLMAuditConfig(provider="anthropic", model="claude-haiku-4-5-20251001", api_key="test-key")
    report = audit_corpus_llm(
        docs,
        corpus_name="Clean Shop",
        config=cfg,
        llm_caller=lambda _s, _u: '{"candidates": []}',
    )
    summary = render_audit_summary(report)
    assert "This check found no contradictions. It can miss some." in summary
    assert "Everything looks consistent" not in summary
    assert "claude-haiku-4-5-20251001" in summary


def test_llm_auditor_env_loading_errors_and_too_long_never_fall_back(tmp_path: Path, monkeypatch) -> None:
    # Clear any ambient env vars so .env file behavior is tested cleanly
    for key in (
        "DECORAG_AUDIT_LLM_MODEL",
        "DECORAG_LLM_MODEL",
        "LLM_MODEL",
        "DECORAG_AUDIT_LLM_PROVIDER",
        "DECORAG_LLM_PROVIDER",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text("DECORAG_LLM_MODEL=claude-haiku-4-5-20251001\nANTHROPIC_API_KEY=sk-ant-test\n", encoding="utf-8")
    cfg = load_llm_audit_config(env_path=env_file)
    assert cfg.provider == "anthropic"
    assert cfg.model == "claude-haiku-4-5-20251001"
    assert cfg.api_key == "sk-ant-test"

    # Missing API key raises LLMAuditError
    env_missing_key = tmp_path / ".env.nokey"
    env_missing_key.write_text("DECORAG_LLM_MODEL=claude-haiku-4-5-20251001\n", encoding="utf-8")
    with pytest.raises(LLMAuditError, match="ANTHROPIC_API_KEY"):
        load_llm_audit_config(env_path=env_missing_key)

    # Pages too long raises LLMAuditError BEFORE calling LLM
    long_doc = SourceDocument(doc_id="big", title="Big", content="word " * 500)
    with pytest.raises(LLMAuditError, match="too long"):
        audit_corpus_llm([long_doc], config=cfg, max_input_chars=200, llm_caller=lambda _s, _u: "{}")

    # HTTP error raises LLMAuditError (never switches modes silently)
    def err_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Internal Server Error")

    with (
        httpx.Client(transport=httpx.MockTransport(err_handler)) as client,
        pytest.raises(LLMAuditError, match="HTTP 500"),
    ):
        audit_corpus_llm(
            [SourceDocument(doc_id="p1", title="P1", content="Returns within 30 days.")],
            config=cfg,
            http_client=client,
        )

    # CLI exits non-zero when --llm fails (never silently falls back to lightweight/shop_rules mode!)
    folder = tmp_path / "shop"
    folder.mkdir()
    (folder / "a.md").write_text("# A\nReturns in 30 days.\n", encoding="utf-8")
    (folder / "b.md").write_text("# B\nReturns in 60 days.\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    env_file.unlink()
    runner = CliRunner()
    res = runner.invoke(app, ["audit", str(folder), "--llm", "--out-dir", str(tmp_path / "out")])
    assert res.exit_code == 1
    assert "LLM audit configuration error" in res.output
    assert "lightweight mode" not in res.output


def test_quote_exists_verbatim_strict_check() -> None:
    page = "Customers may return\nunused items within 30 days of delivery."
    assert quote_exists_verbatim("Customers may return unused items within 30 days of delivery.", page)
    assert not quote_exists_verbatim("Customers may return unused items within 60 days of delivery.", page)
    assert not quote_exists_verbatim("30 days", page)  # too short (< 8 chars)


def test_prompts_do_not_contain_fresh_shops_examples_and_practice_set_exists() -> None:
    combined = f"{_PASS1_SYSTEM}\n{_PASS2_SYSTEM}".lower()
    for forbidden in ("pets", "puppy", "mattress", "sofa-care", "skincare", "furniture", "rewards-faq"):
        assert forbidden not in combined

    gt_path = Path("data/benchmarks/fresh_shops_ground_truth.json")
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    assert len(gt["shops"]) == 3
    for shop in gt["shops"]:
        docs = load_raw_pages_for_llm(Path(shop["dir"]))
        doc_ids = {d.doc_id for d in docs}
        assert len(docs) >= 7
        for a, b in shop["expected_contradictions"]:
            assert a in doc_ids and b in doc_ids
