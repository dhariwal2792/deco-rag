"""Unit tests for `decorag audit --llm`, BeautifulSoup web reader, quote matching, and all PR 2 fixes."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from decorag.audit import (
    DEFAULT_MAX_INPUT_CHARS,
    MAX_OUTPUT_TOKENS,
    AuditFinding,
    LLMAuditConfig,
    LLMAuditError,
    audit_corpus_llm,
    find_verbatim_quote,
    load_llm_audit_config,
    load_raw_pages_for_llm,
    load_website_url,
    quote_exists_verbatim,
    render_audit_html,
    render_audit_markdown,
    render_audit_summary,
)
from decorag.audit.llm_auditor import _PASS1_SYSTEM, _PASS2_SYSTEM, _extract_json_object
from decorag.cli import app
from decorag.schemas import SourceDocument


def test_web_loader_void_tags_and_unclosed_tags_do_not_break_parsing() -> None:
    # Fix 1: <header><img></header><main>text</main> and unclosed <li>/<p> must never return empty!
    html_minimal = "<header><img src='logo.png'><br><input name='q'><meta charset='utf-8'><hr></header><main>text</main>"
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, headers={"content-type": "text/html"}, text=html_minimal)
        )
    ) as client:
        docs, _ = load_website_url("https://shop.example/", max_pages=1, client=client, extract_metadata=False)
    assert len(docs) == 1
    assert docs[0].content == "text"

    html_unclosed = (
        "<html><body>"
        "<header><ul><li>Home<li>Returns</ul><img src='x.png'></header>"
        "<main><p>First policy rule: 30-day returns.<p>Second policy rule: free shipping.</main>"
        "</body></html>"
    )
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, headers={"content-type": "text/html"}, text=html_unclosed)
        )
    ) as client:
        docs2, _ = load_website_url("https://shop.example/", max_pages=1, client=client, extract_metadata=False)
    assert "First policy rule: 30-day returns." in docs2[0].content
    assert "Second policy rule: free shipping." in docs2[0].content
    assert "Home" not in docs2[0].content


def test_web_loader_keeps_main_controls_whole_word_classes_and_fallback() -> None:
    # Fix 2: Never skip html/body/main by class; inside main keep dropdowns/accordions/aria-hidden/buttons/forms;
    # match class names as whole words; fall back to full page text if little text remains after cleaning.
    html_rich_main = (
        "<html class='nav'>"
        "<body class='cart menu'>"
        "<header><nav><a href='/faq'>FAQ</a></nav><div class='cart'>Cart (0)</div></header>"
        "<div class='spinner'>Loading...</div>"
        "<main class='menu cart-open'>"
        "<h1>Returns Policy</h1>"
        "<button>Expand Return Rules</button>"
        "<div class='dropdown'>Dropdown rule: unopened items accepted within 30 days.</div>"
        "<div class='accordion-panel' aria-hidden='true'>Hidden accordion rule: return postage is free.</div>"
        "<form><p>Form notice: include your order number inside the box.</p></form>"
        "<div class='my-cart-info'>Whole-word class check: substring cart class is kept.</div>"
        "<p>Cart (2)</p>"
        "<p>Loading products...</p>"
        "</main>"
        "<footer>Footer menu links</footer>"
        "</body></html>"
    )
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, headers={"content-type": "text/html"}, text=html_rich_main)
        )
    ) as client:
        docs, _ = load_website_url("https://shop.example/", max_pages=1, client=client, extract_metadata=False)

    txt = docs[0].content
    assert "Expand Return Rules" in txt
    assert "Dropdown rule: unopened items accepted within 30 days." in txt
    assert "Hidden accordion rule: return postage is free." in txt
    assert "Form notice: include your order number inside the box." in txt
    assert "Whole-word class check: substring cart class is kept." in txt
    assert "Cart (0)" not in txt
    assert "Cart (2)" not in txt
    assert "Loading" not in txt
    assert "Footer menu links" not in txt

    # Fallback: if cleaning leaves little text (<40 chars), fall back to the full page text
    html_all_in_chrome = (
        "<html><body>"
        "<div class='menu'><p>Our store accepts unused returns within 30 days for a full refund to your card.</p></div>"
        "</body></html>"
    )
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, headers={"content-type": "text/html"}, text=html_all_in_chrome)
        )
    ) as client:
        docs_fb, _ = load_website_url("https://shop.example/", max_pages=1, client=client, extract_metadata=False)
    assert "unused returns within 30 days" in docs_fb[0].content


def test_http_payloads_no_anthropic_temperature_16k_tokens_and_cutoff_errors() -> None:
    # Fix 3: No temperature for Anthropic, 16,000 max tokens for all providers, clear cut-off error
    seen_payloads: list[dict[str, object]] = []
    doc = [SourceDocument(doc_id="p1", title="P1", content="Returns accepted within 30 days.")]

    # Anthropic: no temperature, max_tokens == 16000, stop_reason == max_tokens raises clear cut-off error
    def ant_handler(req: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "stop_reason": "max_tokens",
                "content": [{"type": "text", "text": '{"candidates": [{"id": "C1"'}],
            },
        )

    cfg_ant = LLMAuditConfig(provider="anthropic", model="claude-sonnet-4-6", api_key="k")
    with (
        httpx.Client(transport=httpx.MockTransport(ant_handler)) as client,
        pytest.raises(LLMAuditError, match="cut off"),
    ):
        audit_corpus_llm(doc, config=cfg_ant, http_client=client)
    assert "temperature" not in seen_payloads[-1]
    assert seen_payloads[-1]["max_tokens"] == MAX_OUTPUT_TOKENS == 16_000

    # Gemini: maxOutputTokens == 16000, finishReason == MAX_TOKENS raises clear cut-off error
    def gem_handler(req: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": '{"candidates": ['}]}}
                ]
            },
        )

    cfg_gem = LLMAuditConfig(provider="gemini", model="gemini-2.5-flash", api_key="k")
    with (
        httpx.Client(transport=httpx.MockTransport(gem_handler)) as client,
        pytest.raises(LLMAuditError, match="cut off"),
    ):
        audit_corpus_llm(doc, config=cfg_gem, http_client=client)
    gen_cfg = seen_payloads[-1]["generationConfig"]
    assert isinstance(gen_cfg, dict) and gen_cfg["maxOutputTokens"] == 16_000

    # OpenAI: max_tokens == 16000, finish_reason == length raises clear cut-off error
    def oai_handler(req: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "length", "message": {"content": '{"candidates": ['}}]
            },
        )

    cfg_oai = LLMAuditConfig(provider="openai", model="gpt-4o-mini", api_key="k")
    with (
        httpx.Client(transport=httpx.MockTransport(oai_handler)) as client,
        pytest.raises(LLMAuditError, match="cut off"),
    ):
        audit_corpus_llm(doc, config=cfg_oai, http_client=client)
    assert seen_payloads[-1]["max_tokens"] == 16_000


def test_quote_matching_normalizes_curly_quotes_and_dashes_and_keeps_original_text() -> None:
    # Fix 4: Treat curly/straight quotes & all dashes as equal, but show page's original text in report!
    page_a_text = "We\u2019ll refund \u201cunopened items\u201d within 14\u201428 days."
    page_b_text = "We\u2019ll refund \u201cunopened items\u201d within 60\u201390 days."
    matched = find_verbatim_quote('We\'ll refund "unopened items" within 14-28 days.', page_a_text)
    assert matched == page_a_text
    assert quote_exists_verbatim('We\'ll refund "unopened items" within 14-28 days.', page_a_text)

    docs = [
        SourceDocument(doc_id="p1", title="Policy A", content=page_a_text),
        SourceDocument(doc_id="p2", title="Policy B", content=page_b_text),
    ]
    responses = [
        json.dumps(
            {
                "candidates": [
                    {
                        "id": "C1",
                        "page_a": "p1",
                        "quote_a": 'We\'ll refund "unopened items" within 14-28 days.',
                        "page_b": "p2",
                        "quote_b": 'We\'ll refund "unopened items" within 60-90 days.',
                        "summary": "Different return ranges.",
                    }
                ]
            }
        ),
        json.dumps({"verified": [{"id": "C1", "label": "real_contradiction", "reason": "Conflict."}]}),
    ]
    idx = 0

    def fake_llm(_s: str, _u: str) -> str:
        nonlocal idx
        out = responses[idx]
        idx += 1
        return out

    cfg = LLMAuditConfig(provider="anthropic", model="claude-sonnet-4-6", api_key="k")
    rep = audit_corpus_llm(docs, config=cfg, llm_caller=fake_llm)
    assert rep.summary_counts["ACTIVE_CONFLICT"] == 1
    assert rep.dropped_wrong_quotes == 0
    # Must show the page's exact ORIGINAL curly quotes and em/en dashes!
    assert rep.findings[0].excerpt_a == page_a_text
    assert rep.findings[0].excerpt_b == page_b_text


def test_quote_matching_ignores_capital_letters_and_keeps_original_case() -> None:
    # Fix 10: Case-insensitive quote check ("we offer" matches "We offer"), original text in report!
    page_a = "We offer a 30-day full refund on unopened orders."
    page_b = "We offer a 60-day full refund on unopened orders."
    assert find_verbatim_quote("we offer a 30-day full refund on unopened orders.", page_a) == page_a

    docs = [
        SourceDocument(doc_id="p1", title="Returns", content=page_a),
        SourceDocument(doc_id="p2", title="FAQ", content=page_b),
    ]
    responses = [
        json.dumps(
            {
                "candidates": [
                    {
                        "id": "C1",
                        "page_a": "p1",
                        "quote_a": "we offer a 30-day full refund on unopened orders.",
                        "page_b": "p2",
                        "quote_b": "WE OFFER a 60-day full refund on unopened orders.",
                        "summary": "30 vs 60 days.",
                    }
                ]
            }
        ),
        json.dumps({"verified": [{"id": "C1", "label": "real_contradiction", "reason": "30 vs 60 days."}]}),
    ]
    idx = 0

    def fake_llm(_s: str, _u: str) -> str:
        nonlocal idx
        out = responses[idx]
        idx += 1
        return out

    cfg = LLMAuditConfig(provider="anthropic", model="claude-sonnet-4-6", api_key="k")
    rep = audit_corpus_llm(docs, config=cfg, llm_caller=fake_llm)
    assert rep.summary_counts["ACTIVE_CONFLICT"] == 1
    assert rep.dropped_wrong_quotes == 0
    assert rep.findings[0].excerpt_a == page_a
    assert rep.findings[0].excerpt_b == page_b


def test_pass2_missing_or_unknown_label_retries_once_then_marks_not_sorted() -> None:
    # Fix 5: Missing finding or unknown label in Pass 2 -> retry once, then list as "not sorted" (never drop!)
    docs = [
        SourceDocument(
            doc_id="returns",
            title="Returns",
            content="Returns accepted within 30 days. Return shipping is free.",
        ),
        SourceDocument(
            doc_id="faq",
            title="FAQ",
            content="Returns accepted within 60 days. Customers pay return shipping.",
        ),
    ]
    calls: list[str] = []
    responses = [
        # Pass 1: 2 candidates
        json.dumps(
            {
                "candidates": [
                    {
                        "id": "C1",
                        "page_a": "returns",
                        "quote_a": "Returns accepted within 30 days.",
                        "page_b": "faq",
                        "quote_b": "Returns accepted within 60 days.",
                        "summary": "30 vs 60 days.",
                    },
                    {
                        "id": "C2",
                        "page_a": "returns",
                        "quote_a": "Return shipping is free.",
                        "page_b": "faq",
                        "quote_b": "Customers pay return shipping.",
                        "summary": "Free vs paid shipping.",
                    },
                ]
            }
        ),
        # Pass 2 initial: C1 has unknown label, C2 is omitted!
        json.dumps({"verified": [{"id": "C1", "label": "maybe_conflict", "reason": "Unsure"}]}),
        # Pass 2 retry (once): resolves C1, still leaves C2 out!
        json.dumps({"verified": [{"id": "C1", "label": "real_contradiction", "reason": "30 vs 60 days."}]}),
    ]

    def fake_llm(_s: str, u: str) -> str:
        calls.append(u)
        return responses[len(calls) - 1]

    cfg = LLMAuditConfig(provider="anthropic", model="claude-sonnet-4-6", api_key="k")
    rep = audit_corpus_llm(docs, config=cfg, llm_caller=fake_llm)

    assert len(calls) == 3  # Pass 1 + Pass 2 + 1 retry
    assert rep.summary_counts["ACTIVE_CONFLICT"] == 1
    assert rep.summary_counts["NOT_SORTED"] == 1
    summary = render_audit_summary(rep)
    assert "not sorted" in summary.lower()
    assert "Return shipping is free." in summary


def test_outdated_page_requires_date_or_archived_otherwise_kept_as_real_contradiction() -> None:
    # Fix 6: Accept "outdated_page" ONLY if the older page has a date or says it is old/archived!
    docs = [
        SourceDocument(
            doc_id="promo",
            title="Subscribe Page",
            content="Stop your repeat order right up to the day before we ship.",
        ),
        SourceDocument(
            doc_id="terms",
            title="Terms of Sale",
            content="Last updated: 3 March 2026. Repeat orders require 10 days notice to cancel.",
        ),
        SourceDocument(
            doc_id="old_ship",
            title="Archived 2022 Shipping",
            content="ARCHIVED 2022: Free shipping starts at $35.",
        ),
        SourceDocument(
            doc_id="new_ship",
            title="Shipping Policy",
            content="Free shipping starts at $50.",
        ),
    ]
    responses = [
        json.dumps(
            {
                "candidates": [
                    {
                        "id": "C1",
                        "page_a": "promo",
                        "quote_a": "Stop your repeat order right up to the day before we ship.",
                        "page_b": "terms",
                        "quote_b": "Repeat orders require 10 days notice to cancel.",
                        "summary": "Day before vs 10 days.",
                    },
                    {
                        "id": "C2",
                        "page_a": "old_ship",
                        "quote_a": "ARCHIVED 2022: Free shipping starts at $35.",
                        "page_b": "new_ship",
                        "quote_b": "Free shipping starts at $50.",
                        "summary": "$35 vs $50.",
                    },
                ]
            }
        ),
        json.dumps(
            {
                "verified": [
                    # Verifier wrongly tries to mark dateless `promo` as outdated because `terms` has a date
                    {
                        "id": "C1",
                        "label": "outdated_page",
                        "reason": "Terms has a 2026 date.",
                        "newer_page": "terms",
                        "older_page": "promo",
                    },
                    # Verifier marks explicitly ARCHIVED 2022 page as outdated -> accepted!
                    {
                        "id": "C2",
                        "label": "outdated_page",
                        "reason": "Page is archived 2022.",
                        "newer_page": "new_ship",
                        "older_page": "old_ship",
                    },
                ]
            }
        ),
    ]
    idx = 0

    def fake_llm(_s: str, _u: str) -> str:
        nonlocal idx
        out = responses[idx]
        idx += 1
        return out

    cfg = LLMAuditConfig(provider="anthropic", model="claude-sonnet-4-6", api_key="k")
    rep = audit_corpus_llm(docs, config=cfg, llm_caller=fake_llm)
    assert rep.summary_counts["ACTIVE_CONFLICT"] == 1
    assert rep.summary_counts["STALE_SUPERSEDED"] == 1
    act = next(f for f in rep.findings if f.finding_type == "ACTIVE_CONFLICT")
    assert {act.doc_a_id, act.doc_b_id} == {"promo", "terms"}
    stale = next(f for f in rep.findings if f.finding_type == "STALE_SUPERSEDED")
    assert (stale.doc_a_id, stale.doc_b_id) == ("new_ship", "old_ship")


def test_decorag_llm_provider_anthropic_in_dotenv_does_not_crash_normal_audit(
    tmp_path: Path, monkeypatch
) -> None:
    # Fix 7: DECORAG_LLM_PROVIDER=anthropic in .env must NOT crash normal `decorag audit`!
    for key in ("DECORAG_LLM_PROVIDER", "ANTHROPIC_API_KEY", "DECORAG_LLM_MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("decorag.cli._has_local_ml", lambda: False)

    (tmp_path / ".env").write_text("DECORAG_LLM_PROVIDER=anthropic\n", encoding="utf-8")
    shop = tmp_path / "shop"
    shop.mkdir()
    (shop / "returns.md").write_text("# Returns\nReturn unused items within 30 days.\n", encoding="utf-8")
    (shop / "faq.md").write_text("# FAQ\nReturn unused items within 60 days.\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    runner = CliRunner()
    res = runner.invoke(app, ["audit", str(shop), "--out-dir", str(tmp_path / "out")])
    assert res.exit_code == 0, res.output
    assert "Fix These First" in res.output


def test_eval_quote_aware_matching_and_8th_fresh_shop_answer() -> None:
    # Fix 8: Eval script counts a contradiction as found ONLY if quotes match, not just page pair;
    # fresh_shops has 8 answers including pets returns/faq return postage.
    from scripts.eval_audit_llm_3x import ExpectedContradiction, match_findings_to_expected

    gt = json.loads(Path("data/benchmarks/fresh_shops_ground_truth.json").read_text(encoding="utf-8"))
    all_expected = [e for s in gt["shops"] for e in s["expected_contradictions"]]
    assert len(all_expected) == 8
    assert any(e["id"] == "pets_return_postage" for e in all_expected)
    for shop in gt["shops"]:
        docs = load_raw_pages_for_llm(Path(shop["dir"]))
        doc_ids = {d.doc_id for d in docs}
        for e in shop["expected_contradictions"]:
            assert e["page_a"] in doc_ids and e["page_b"] in doc_ids

    exp_list = [
        ExpectedContradiction("pets_return_window", "returns", "faq", ("28 days",), ("14 days",)),
        ExpectedContradiction("pets_return_postage", "returns", "faq", ("return postage is on us",), ("you do",)),
    ]
    # Wrong quote on the RIGHT page pair (returns vs faq, talking about 5 working days) -> NOT found + 1 FP!
    wrong_quote_finding = AuditFinding(
        finding_id="AUD-001",
        finding_type="ACTIVE_CONFLICT",
        severity="HIGH",
        doc_a_id="returns",
        doc_a_title="Returns",
        doc_b_id="faq",
        doc_b_title="FAQ",
        confidence=1.0,
        reason="Bogus match on refund days",
        excerpt_a="We pay refunds to your card within 5 working days.",
        excerpt_b="About 5 working days once the parcel reaches us.",
    )
    matched, missed, fps = match_findings_to_expected([wrong_quote_finding], exp_list)
    assert matched == []
    assert set(missed) == {"pets_return_window", "pets_return_postage"}
    assert len(fps) == 1

    # Both real quotes on returns vs faq -> 2/2 matched, 0 FP!
    real_findings = [
        AuditFinding(
            finding_id="AUD-001",
            finding_type="ACTIVE_CONFLICT",
            severity="HIGH",
            doc_a_id="returns",
            doc_a_title="Returns",
            doc_b_id="faq",
            doc_b_title="FAQ",
            confidence=1.0,
            reason="28 vs 14 days",
            excerpt_a="Post it back to us within 28 days of getting your parcel.",
            excerpt_b="You've got 14 days from delivery to post unopened bags back.",
        ),
        AuditFinding(
            finding_id="AUD-002",
            finding_type="ACTIVE_CONFLICT",
            severity="HIGH",
            doc_a_id="faq",
            doc_a_title="FAQ",
            doc_b_id="returns",
            doc_b_title="Returns",
            confidence=1.0,
            reason="Who pays postage",
            excerpt_a="Who pays for the return postage? You do.",
            excerpt_b="Return postage is on us.",
        ),
    ]
    matched2, missed2, fps2 = match_findings_to_expected(real_findings, exp_list)
    assert set(matched2) == {"pets_return_window", "pets_return_postage"}
    assert missed2 == []
    assert fps2 == []


def test_extract_json_two_blocks_trailing_text_cutoff_and_retry() -> None:
    # Fix 9a: Two JSON blocks -> returns the LAST one with expected_key
    two_blocks = (
        'Draft:\n{"candidates": [{"id": "OLD"}]}\n'
        'Corrected:\n{"candidates": [{"id": "NEW", "page_a": "a"}]}'
    )
    parsed = _extract_json_object(two_blocks, expected_key="candidates")
    assert parsed["candidates"][0]["id"] == "NEW"

    # Fix 9b: Text containing `{` and `}` after the JSON -> no "Extra data" crash!
    trailing = '{"verified": [{"id": "C1", "label": "drop"}]}\nDone! See {notes} for details.'
    parsed_trail = _extract_json_object(trailing, expected_key="verified")
    assert parsed_trail["verified"][0]["id"] == "C1"

    # Fix 9c: Cut-off JSON -> clear cut-off error
    cutoff = '{"candidates": [{"id": "C1", "page_a": "returns", "quote_a": "unterminated'
    with pytest.raises(LLMAuditError, match="cut off"):
        _extract_json_object(cutoff, expected_key="candidates")

    # Fix 9d: No valid JSON on first try -> retries ONCE, succeeds on retry; stops with error if retry fails
    docs = [SourceDocument(doc_id="p1", title="P1", content="Returns within 30 days.")]
    cfg = LLMAuditConfig(provider="anthropic", model="claude-sonnet-4-6", api_key="k")

    attempt = 0

    def recover_on_retry(_s: str, _u: str) -> str:
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            return "Sorry, let me think about this without JSON first."
        return '{"candidates": []}'

    rep = audit_corpus_llm(docs, config=cfg, llm_caller=recover_on_retry)
    assert attempt == 2
    assert rep.summary_counts["ACTIVE_CONFLICT"] == 0

    fail_attempts = 0

    def always_bad(_s: str, _u: str) -> str:
        nonlocal fail_attempts
        fail_attempts += 1
        return "Still no JSON here."

    with pytest.raises(LLMAuditError, match="candidates"):
        audit_corpus_llm(docs, config=cfg, llm_caller=always_bad)
    assert fail_attempts == 2


def test_llm_auditor_zero_contradictions_env_and_no_fresh_examples(tmp_path: Path, monkeypatch) -> None:
    # Verify prompts do NOT contain fresh-shops examples
    combined = f"{_PASS1_SYSTEM}\n{_PASS2_SYSTEM}".lower()
    for forbidden in ("pets", "puppy", "mattress", "sofa-care", "skincare", "furniture", "rewards-faq"):
        assert forbidden not in combined

    # Verify zero-contradictions summary wording + model name in all renderers
    docs = [SourceDocument(doc_id="p1", title="Policy", content="Returns accepted within 30 days.")]
    cfg = LLMAuditConfig(provider="anthropic", model="claude-sonnet-4-6", api_key="test-key")
    report = audit_corpus_llm(
        docs,
        corpus_name="Clean Shop",
        config=cfg,
        llm_caller=lambda _s, _u: '{"candidates": []}',
    )
    summary = render_audit_summary(report)
    assert "This check found no contradictions. It can miss some." in summary
    assert "Everything looks consistent" not in summary
    assert "claude-sonnet-4-6" in summary
    assert "claude-sonnet-4-6" in render_audit_markdown(report)
    assert "claude-sonnet-4-6" in render_audit_html(report)

    # Verify .env loading & pages-too-long fail-loud (never switches modes silently)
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
    env_file.write_text("DECORAG_LLM_MODEL=claude-sonnet-4-6\nANTHROPIC_API_KEY=sk-ant-test\n", encoding="utf-8")
    loaded = load_llm_audit_config(env_path=env_file)
    assert loaded.provider == "anthropic" and loaded.model == "claude-sonnet-4-6"

    long_doc = SourceDocument(doc_id="big", title="Big", content="word " * 500)
    with pytest.raises(LLMAuditError, match="too long"):
        audit_corpus_llm([long_doc], config=cfg, max_input_chars=200, llm_caller=lambda _s, _u: "{}")


def test_default_max_input_chars_raised_to_400k() -> None:
    # Fix 1: DEFAULT_MAX_INPUT_CHARS raised from 120,000 to 400,000
    assert DEFAULT_MAX_INPUT_CHARS == 400_000
    cfg = LLMAuditConfig(provider="anthropic", model="claude-sonnet-4-6", api_key="k")
    medium_doc = SourceDocument(doc_id="shop", title="Shop", content="a" * 200_000)
    rep = audit_corpus_llm([medium_doc], config=cfg, llm_caller=lambda _s, _u: '{"candidates": []}')
    assert rep.summary_counts["ACTIVE_CONFLICT"] == 0

    huge_doc = SourceDocument(doc_id="huge", title="Huge", content="a" * 405_000)
    with pytest.raises(LLMAuditError, match="too long"):
        audit_corpus_llm([huge_doc], config=cfg, llm_caller=lambda _s, _u: '{"candidates": []}')


def test_web_loader_deeply_nested_tags_no_recursion_and_skips_broken_page_with_warning(
    monkeypatch,
) -> None:
    # Fix 2a: 1,500+ unclosed tags must NOT raise RecursionError
    deep_html = "<main>" + ("<div>" * 1500) + "<p>Deeply nested 30-day return policy.</p></main>"
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, headers={"content-type": "text/html"}, text=deep_html)
        )
    ) as client:
        docs, _ = load_website_url("https://shop.example/", max_pages=1, client=client, extract_metadata=False)
    assert len(docs) == 1
    assert "Deeply nested 30-day return policy." in docs[0].content

    # Fix 2b: If one page fails to parse, skip it, emit warning with its URL, and keep crawling
    import decorag.audit.web_loader as wl

    orig_parse = wl._parse_html_page

    def flaky_parse(html_text: str) -> tuple[str, str, list[str]]:
        if "BROKEN_PAGE_TRIGGER" in html_text:
            raise ValueError("malformed markup boom")
        return orig_parse(html_text)

    monkeypatch.setattr(wl, "_parse_html_page", flaky_parse)
    pages = {
        "https://shop.example/": (
            "<html><body><nav><a href='/broken'>Broken</a><a href='/returns'>Returns</a></nav>"
            "<main><h1>Home</h1><p>Welcome to our store homepage.</p></main></body></html>"
        ),
        "https://shop.example/broken": "<html><body>BROKEN_PAGE_TRIGGER</body></html>",
        "https://shop.example/returns": (
            "<html><body><main><h1>Returns</h1><p>Return unused items within 30 days.</p></main></body></html>"
        ),
    }

    def handler(req: httpx.Request) -> httpx.Response:
        body = pages.get(str(req.url))
        if body is None:
            return httpx.Response(404, text="Not found")
        return httpx.Response(200, headers={"content-type": "text/html"}, text=body)

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.warns(UserWarning, match=r"https://shop\.example/broken"),
    ):
        docs_ok, _ = load_website_url("https://shop.example/", max_pages=10, client=client, extract_metadata=False)

    assert len(docs_ok) == 2
    assert any("Return unused items within 30 days." in d.content for d in docs_ok)


def test_web_loader_inline_element_spacing_and_spaceless_quote_check() -> None:
    # Fix 3a: Space between adjacent elements with no text between them; keep <b>R</b>eturns intact
    html = (
        "<html><body><main>"
        "<p><strong>SHIPPING COST</strong><span>From £4.99</span></p>"
        "<p><b>R</b>eturns are accepted within 30 days.</p>"
        "</main></body></html>"
    )
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, headers={"content-type": "text/html"}, text=html)
        )
    ) as client:
        docs, _ = load_website_url("https://shop.example/", max_pages=1, client=client, extract_metadata=False)

    txt = docs[0].content
    assert "SHIPPING COST From £4.99" in txt
    assert "SHIPPING COSTFrom" not in txt
    assert "Returns are accepted within 30 days." in txt
    assert "R eturns" not in txt

    # Fix 3b: Quote check ignores spaces, but shows the page's original text in the report
    page_a = "SHIPPING COSTFrom £4.99 on standard parcels."
    page_b = "Standard parcels ship free on all orders."
    assert find_verbatim_quote("SHIPPING COST From £4.99 on standard parcels.", page_a) == page_a

    cfg = LLMAuditConfig(provider="anthropic", model="claude-sonnet-4-6", api_key="k")
    responses = [
        json.dumps(
            {
                "candidates": [
                    {
                        "id": "C1",
                        "page_a": "a",
                        "quote_a": "SHIPPING COST From £4.99 on standard parcels.",
                        "page_b": "b",
                        "quote_b": "Standard parcels ship free on all orders.",
                        "summary": "Paid vs free shipping.",
                    }
                ]
            }
        ),
        json.dumps({"verified": [{"id": "C1", "label": "real_contradiction", "reason": "Paid vs free."}]}),
    ]
    idx = 0

    def fake_llm(_s: str, _u: str) -> str:
        nonlocal idx
        out = responses[idx]
        idx += 1
        return out

    rep = audit_corpus_llm(
        [
            SourceDocument(doc_id="a", title="Shipping", content=page_a),
            SourceDocument(doc_id="b", title="FAQ", content=page_b),
        ],
        config=cfg,
        llm_caller=fake_llm,
    )
    assert rep.summary_counts["ACTIVE_CONFLICT"] == 1
    assert rep.dropped_wrong_quotes == 0
    assert rep.findings[0].excerpt_a == page_a
    assert rep.findings[0].excerpt_b == page_b
