"""Unit tests for the zero-LLM CSPP-NLI semantic auditor, BeautifulSoup web reader, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from typer.testing import CliRunner

from decorag.audit import (
    audit_corpus_semantic,
    build_polarity_basis,
    counterfactual_value_swaps,
    depolarize_skeleton,
    extract_propositions,
    load_raw_pages,
    load_website_url,
    render_audit_summary,
)
from decorag.audit.semantic_auditor import project_orthogonal
from decorag.cli import app
from decorag.schemas import DocumentStatus, SourceDocument

# ---------------------------------------------------------------------------
# 1. Preserved BeautifulSoup Web Reader Tests
# ---------------------------------------------------------------------------


def test_web_loader_void_tags_and_unclosed_tags_do_not_break_parsing() -> None:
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


def test_web_loader_deeply_nested_tags_no_recursion_and_skips_broken_page_with_warning(
    monkeypatch,
) -> None:
    deep_html = "<main>" + ("<div>" * 1500) + "<p>Deeply nested 30-day return policy.</p></main>"
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, headers={"content-type": "text/html"}, text=deep_html)
        )
    ) as client:
        docs, _ = load_website_url("https://shop.example/", max_pages=1, client=client, extract_metadata=False)
    assert len(docs) == 1
    assert "Deeply nested 30-day return policy." in docs[0].content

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


def test_web_loader_inline_element_spacing() -> None:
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


# ---------------------------------------------------------------------------
# 2. Zero-LLM CSPP-NLI Mathematical Components (Torch-Free Fast Tests)
# ---------------------------------------------------------------------------


def test_extract_propositions_keeps_faq_qa_together_and_preserves_verbatim_quotes() -> None:
    doc = SourceDocument(
        doc_id="faq",
        title="FAQ",
        content=(
            "# Frequently Asked Questions\n"
            "## Who pays for return postage?\n"
            "You do. Please use a tracked courier.\n\n"
            "## Other questions\n"
            "How much does assembly cost? Our crew charges $75.\n"
        ),
    )
    props = extract_propositions(doc)
    assert len(props) == 2
    assert props[0].raw_quote == "Who pays for return postage? You do. Please use a tracked courier."
    assert props[0].contextual_text.startswith("Frequently Asked Questions:")
    assert props[1].raw_quote == "How much does assembly cost? Our crew charges $75."


def test_depolarize_skeleton_and_counterfactual_value_swaps() -> None:
    skel_a = depolarize_skeleton("Assembly is included at no extra cost for free.")
    skel_b = depolarize_skeleton("Assembly costs $75 for 3 days.")
    assert "free" not in skel_a.lower()
    assert "no" not in skel_a.lower().split()
    assert "[MONEY]" in skel_b
    assert "[DURATION]" in skel_b

    # Same-dimension swaps (28 days vs 14 days)
    swaps = counterfactual_value_swaps(
        "Return parcels within 28 days for a refund.",
        "You have 14 days to post unopened bags back.",
    )
    assert any("28 days" in b and "14 days" not in b for _, b in swaps)
    assert any("14 days" in a and "28 days" not in a for a, _ in swaps)

    # Mismatched dimensions (duration vs money) produce zero swaps
    assert counterfactual_value_swaps("Returns take 30 days.", "Shipping costs $10.") == []


def test_polarity_subspace_orthogonal_projection_aligns_antonyms() -> None:
    class SyntheticTopicPolarityEmbedder:
        """Axis 0-1: topic coordinates. Axis 2: polarity coordinate (+1 positive, -1 negative)."""

        def encode_normalized(self, texts: list[str]) -> np.ndarray:
            rows = []
            neg_markers = ("not ", "cannot", "costs a fee", "expires", "customer pays", "optional", "never", "advance notice")
            for t in texts:
                low = t.lower()
                pol = -1.0 if any(m in low for m in neg_markers) else 1.0
                if "assembly" in low:
                    vec = np.array([1.0, 0.0, pol], dtype=np.float32)
                elif "shipping" in low:
                    vec = np.array([0.0, 1.0, pol], dtype=np.float32)
                else:
                    vec = np.array([0.2, 0.2, pol], dtype=np.float32)
                vec /= np.linalg.norm(vec)
                rows.append(vec)
            return np.vstack(rows)

    emb = SyntheticTopicPolarityEmbedder()
    basis = build_polarity_basis(emb, max_components=3)
    assert basis.shape[0] >= 1

    v = emb.encode_normalized(["Assembly is free.", "Assembly costs a fee."])
    raw_cos = float(v[0] @ v[1])
    v_orth = project_orthogonal(v, basis)
    orth_cos = float(v_orth[0] @ v_orth[1])
    # Removing the polarity direction collapses opposite-polarity claims on the same topic together!
    assert orth_cos > raw_cos
    assert orth_cos > 0.99
    assert np.allclose(v_orth @ basis.T, 0.0, atol=1e-5)


def test_cspp_nli_all_three_paths_same_page_temporal_gate_and_isotropic_filtering() -> None:
    """Verify mutual NLI, counterfactual value-swap, same-page detection, explicit-date gate, and isotropic filtering."""

    class DeterministicEmbedder:
        model_name = "mock-bge"

        def encode_normalized(self, texts: list[str]) -> np.ndarray:
            # Shared site theme on dim 0 (+0.75) so raw cosine between unrelated topics is ~0.56-0.65,
            # while topic-specific axes sit on dims 1..4 so corpus centering separates topics cleanly!
            rows = []
            for t in texts:
                low = t.lower()
                v = np.zeros(6, dtype=np.float32)
                v[0] = 0.75  # shared website anisotropy
                if "return" in low or "postage" in low or "refund" in low:
                    v[1] = 1.0
                elif "warranty" in low or "guarantee" in low:
                    v[2] = 1.0
                elif "cancel" in low or "subscription" in low:
                    v[3] = 1.0
                elif "privacy" in low or "cookie" in low:
                    v[4] = 1.0
                else:
                    v[5] = 1.0
                if "not " in low or "you do" in low or "costs a fee" in low:
                    v[5] -= 0.4
                v /= np.linalg.norm(v) + 1e-12
                rows.append(v)
            return np.vstack(rows)

    class DeterministicNLI:
        model_name = "mock-deberta"

        def score_nli(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float, float]]:
            out: list[tuple[float, float, float]] = []
            for a, b in pairs:
                la, lb = a.lower(), b.lower()
                if b == "Statement 1 and Statement 2 contradict each other.":
                    if ("postage is on us" in la and "you do" in la) or ("14 days" in la and "30 days" in la) or (
                        "lifetime" in la and "2-year" in la
                    ):
                        out.append((0.98, 0.01, 0.01))
                    else:
                        out.append((0.05, 0.90, 0.05))
                elif b == "Both statements are about the exact same rule.":
                    if ("28 days" in la and "14 days" in la) or ("14 days" in la and "30 days" in la):
                        out.append((0.95, 0.04, 0.01))
                    else:
                        out.append((0.10, 0.85, 0.05))
                else:
                    # Direct NLI & counterfactual swap scoring
                    if (
                        ("postage is on us" in la and "you do" in lb)
                        or ("you do" in la and "postage is on us" in lb)
                        or ("lifetime" in la and "2-year" in lb)
                        or ("2-year" in la and "lifetime" in lb)
                    ):
                        out.append((0.0, 0.01, 0.99))
                    elif ("30 days" in la and "14 days" in lb) or ("14 days" in la and "30 days" in lb):
                        out.append((0.0, 0.02, 0.98))
                    elif ("28 days" in la and "14 days" in lb) or ("14 days" in la and "28 days" in lb):
                        # Formal subsumption (14 <= 28): raw NLI outputs neutral/entail, NOT contradiction!
                        out.append((0.20, 0.78, 0.02))
                    elif "28 days" in la and "28 days" in lb:
                        # Counterfactual swap aligned both to 28 days -> entailment spikes!
                        out.append((0.92, 0.07, 0.01))
                    elif "14 days" in la and "14 days" in lb:
                        out.append((0.90, 0.09, 0.01))
                    else:
                        out.append((0.02, 0.96, 0.02))
            return out

    docs = [
        SourceDocument(
            doc_id="returns",
            title="Returns",
            content="# Returns\nReturn items within 28 days for a full refund.\n\nReturn postage is on us.",
        ),
        SourceDocument(
            doc_id="faq",
            title="FAQ",
            content=(
                "# FAQ\n"
                "## Can I send items back?\nYou have 14 days from delivery to return items for a refund.\n\n"
                "## Who pays for return postage?\nYou do.\n"
            ),
        ),
        SourceDocument(
            doc_id="warranty_current",
            title="Warranty",
            content="# Warranty\nEffective 2025-05-01. Every backpack carries a lifetime warranty.",
        ),
        SourceDocument(
            doc_id="warranty_old",
            title="Old Warranty Archive",
            status=DocumentStatus.DEPRECATED,
            content="# Old Warranty Archive\nDEPRECATED: Effective 2021-01-01. Every backpack carries a 2-year warranty.",
        ),
        SourceDocument(
            doc_id="self_contradict",
            title="Store Policy",
            content=(
                "# Store Policy\n"
                "Returns are accepted within 30 days of delivery.\n\n"
                "All returns must be sent back within 14 days of delivery."
            ),
        ),
        SourceDocument(
            doc_id="privacy",
            title="Privacy Policy",
            content="# Privacy Policy\nWe respect your privacy and cookie preferences.",
        ),
    ]

    rep = audit_corpus_semantic(
        docs,
        corpus_name="Synthetic Shop",
        embedder=DeterministicEmbedder(),
        nli_scorer=DeterministicNLI(),
        allow_same_page=True,
    )

    active = [f for f in rep.findings if f.finding_type == "ACTIVE_CONFLICT"]
    stale = [f for f in rep.findings if f.finding_type == "STALE_SUPERSEDED"]

    # 1. Both contradictions between returns & faq caught (postage via mutual_nli + 28d vs 14d via counterfactual_swap!)
    returns_faq = [f for f in active if {f.doc_a_id, f.doc_b_id} == {"returns", "faq"}]
    assert len(returns_faq) == 2
    assert any("counterfactual_swap" in f.reason for f in returns_faq)
    assert any("mutual_nli" in f.reason for f in returns_faq)

    # 2. Same-page contradiction caught cleanly!
    same_page = [f for f in active if f.doc_a_id == "self_contradict" and f.doc_b_id == "self_contradict"]
    assert len(same_page) == 1

    # 3. Archived warranty classified as STALE_SUPERSEDED, NOT ACTIVE_CONFLICT!
    assert len(stale) == 1
    assert {stale[0].doc_a_id, stale[0].doc_b_id} == {"warranty_current", "warranty_old"}

    # 4. Model name printed in report and summary contains honest zero-conflict caveat when clean
    assert "CSPP-NLI" in (rep.model_name or "")
    clean_rep = audit_corpus_semantic(
        [docs[-1]],
        corpus_name="Clean Shop",
        embedder=DeterministicEmbedder(),
        nli_scorer=DeterministicNLI(),
    )
    assert "This check found no contradictions. It can miss some." in render_audit_summary(clean_rep)


def test_cli_removes_llm_flag_and_ignores_anthropic_provider_in_env(tmp_path: Path, monkeypatch) -> None:
    # Ensure --llm flag is completely gone and DECORAG_LLM_PROVIDER=anthropic never crashes `decorag audit --no-neural`
    monkeypatch.setenv("DECORAG_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("DECORAG_LLM_MODEL", "claude-sonnet-4-6")
    docs_dir = tmp_path / "shop"
    docs_dir.mkdir()
    (docs_dir / "returns.md").write_text("# Returns\nReturn unused items within 30 days.\n", encoding="utf-8")
    (docs_dir / "faq.md").write_text("# FAQ\nReturn unused items within 60 days.\n", encoding="utf-8")

    runner = CliRunner()
    res_llm = runner.invoke(app, ["audit", str(docs_dir), "--llm"])
    assert res_llm.exit_code != 0

    res_ok = runner.invoke(
        app,
        ["audit", str(docs_dir), "--no-neural", "--out-dir", str(tmp_path / "out")],
    )
    assert res_ok.exit_code == 0, res_ok.output


def test_fresh_shops_ground_truth_has_all_8_expected_answers() -> None:
    gt_path = Path("data/benchmarks/fresh_shops_ground_truth.json")
    assert gt_path.exists()
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    all_expected = [e for s in gt["shops"] for e in s["expected_contradictions"]]
    assert len(all_expected) == 8
    assert any(e["id"] == "pets_return_postage" for e in all_expected)
    for shop in gt["shops"]:
        docs = load_raw_pages(Path(shop["dir"]))
        doc_ids = {d.doc_id for d in docs}
        for e in shop["expected_contradictions"]:
            assert e["page_a"] in doc_ids
            assert e["page_b"] in doc_ids
            assert len(e["quote_any_a"]) >= 1
            assert len(e["quote_any_b"]) >= 1
