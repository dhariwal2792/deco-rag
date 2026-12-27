"""Pure two-pass LLM contradiction auditor (`decorag audit --llm`).

Does NOT use `shop_rules` or `SPODEG`:
  1. Pass 1: Sends all pages in a single LLM request asking for every contradiction
     (including multiple contradictions between the same two pages and within one page),
     with exact page names and word-for-word quotes.
  2. Pass 2: Sends all Pass 1 candidates + pages in a second single LLM request to
     verify and label each as `real_contradiction`, `outdated_page`, `valid_exception`,
     or `drop` (different subjects / agreeing rules).
  3. Deterministic code check: Drops any finding whose quotes do not appear
     word-for-word on their cited pages.

Reads model name and API key from `.env` / environment, prints the model name in the
report, and fails loudly on missing config, oversized inputs, or API/parse errors
(never switches modes silently).
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

from decorag.audit.auditor import AuditFinding, CorpusAuditReport
from decorag.schemas import SourceDocument

DEFAULT_MAX_INPUT_CHARS = 120_000


class LLMAuditError(RuntimeError):
    """Raised when `decorag audit --llm` cannot complete (never falls back silently)."""


@dataclass(frozen=True)
class LLMAuditConfig:
    provider: str  # "anthropic" | "gemini" | "openai"
    model: str
    api_key: str


def _infer_provider(model: str, explicit_provider: str | None = None) -> str:
    if explicit_provider:
        p = explicit_provider.strip().lower()
        if p in ("anthropic", "gemini", "openai"):
            return p
        if p and p != "local_extractive":
            raise LLMAuditError(
                f"Unsupported LLM provider '{explicit_provider}' for --llm mode. "
                "Use an Anthropic, Gemini, or OpenAI model."
            )
    m = model.strip().lower()
    if m.startswith("claude") or "anthropic" in m:
        return "anthropic"
    if m.startswith("gemini"):
        return "gemini"
    if m.startswith(("gpt-", "o1", "o3", "o4", "chatgpt")):
        return "openai"
    raise LLMAuditError(
        f"Cannot infer provider for model '{model}'. "
        "Set DECORAG_LLM_PROVIDER to 'anthropic', 'gemini', or 'openai' in .env."
    )


def load_llm_audit_config(env_path: Path | str = ".env") -> LLMAuditConfig:
    """Read model name and API key from `.env` (with OS environment overrides)."""
    file_vals: dict[str, str] = {}
    p = Path(env_path)
    if p.exists():
        for k, v in dotenv_values(p).items():
            if v is not None:
                file_vals[k] = v

    def _get(*keys: str) -> str:
        for k in keys:
            val = os.environ.get(k)
            if val is not None and val.strip():
                return val.strip()
            fval = file_vals.get(k)
            if fval is not None and fval.strip():
                return fval.strip()
        return ""

    model = _get("DECORAG_AUDIT_LLM_MODEL", "DECORAG_LLM_MODEL", "LLM_MODEL")
    if not model:
        raise LLMAuditError(
            "No LLM model configured for --llm mode. "
            "Set DECORAG_LLM_MODEL (e.g. claude-haiku-4-5-20251001 or gpt-4o-mini) "
            "and its API key in .env."
        )

    explicit_provider = _get("DECORAG_AUDIT_LLM_PROVIDER", "DECORAG_LLM_PROVIDER")
    provider = _infer_provider(model, explicit_provider or None)

    key_name = {
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "openai": "OPENAI_API_KEY",
    }[provider]
    api_key = _get(key_name)
    if not api_key:
        raise LLMAuditError(
            f"Missing {key_name} for model '{model}' (provider '{provider}'). "
            f"Add {key_name}=... to .env."
        )

    return LLMAuditConfig(provider=provider, model=model, api_key=api_key)


def load_raw_pages_for_llm(input_dir: Path) -> list[SourceDocument]:
    """Read raw Markdown/text pages from a folder without running shop_rules or SPODEG metadata."""
    docs: list[SourceDocument] = []
    files = sorted(
        p
        for p in input_dir.rglob("*")
        if p.is_file() and not p.name.startswith("._") and p.suffix.lower() in (".md", ".markdown", ".txt", ".rst")
    )
    for path in files:
        raw_text = path.read_text(encoding="utf-8", errors="ignore").strip()
        rel = path.relative_to(input_dir)
        doc_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(rel.with_suffix(""))).strip("_")
        m_h1 = re.search(r"^#\s+(.+)$", raw_text, re.MULTILINE)
        title = m_h1.group(1).strip() if m_h1 else path.stem.replace("_", " ").replace("-", " ").title()
        docs.append(SourceDocument(doc_id=doc_id, title=title, content=raw_text))
    return docs


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def quote_exists_verbatim(quote: str, page_text: str) -> bool:
    """Return True iff `quote` appears word-for-word (whitespace-normalized) inside `page_text`."""
    norm_q = _normalize_ws(quote)
    if len(norm_q) < 8:
        return False
    norm_page = _normalize_ws(page_text)
    return norm_q in norm_page


def _format_pages_block(documents: list[SourceDocument]) -> str:
    parts: list[str] = []
    for doc in documents:
        parts.append(f"=== PAGE: {doc.doc_id} | TITLE: {doc.title} ===\n{doc.content.strip()}\n=== END PAGE: {doc.doc_id} ===")
    return "\n\n".join(parts)


_PASS1_SYSTEM = """You are a careful policy and website contradiction finder.
Read EVERY page provided and find ALL contradictions:
1. Contradictions between two different pages — including MULTIPLE separate contradictions between the same two pages (list each distinct contradiction as its own entry).
2. Contradictions WITHIN the same single page (where page_a equals page_b).

Strict quoting rule:
- `page_a` and `page_b` MUST be exact page IDs from the `=== PAGE: <id> | ... ===` headers.
- `quote_a` MUST be an exact, word-for-word verbatim substring copied from `page_a`.
- `quote_b` MUST be an exact, word-for-word verbatim substring copied from `page_b`.
- NEVER paraphrase, edit words, change punctuation, insert ellipses (`...`), or stitch non-adjacent sentences together.
- Copy a complete phrase or sentence exactly as written on the page.

Do NOT invent contradictions when two statements agree, paraphrase the same rule (including equivalent units), or talk about completely unrelated topics.
Return ONLY valid JSON with this exact shape:
{
  "candidates": [
    {
      "id": "C1",
      "page_a": "exact_page_id",
      "quote_a": "exact verbatim quote from page_a",
      "page_b": "exact_page_id",
      "quote_b": "exact verbatim quote from page_b",
      "summary": "one short plain-English sentence explaining the disagreement"
    }
  ]
}
If there are no contradictions, return {"candidates": []}."""


_PASS2_SYSTEM = """You are a strict contradiction verifier.
You will receive the full text of all pages and a JSON list of candidate contradictions from Pass 1.
Check EVERY candidate carefully against the full page text and assign ONE label:

- "real_contradiction": The two quotes state genuinely incompatible rules for the SAME subject, customer group, channel, region, and product/service, and neither page is clearly marked outdated or archived. (This includes real contradictions within the same page.)
- "outdated_page": One page contradicts an older version of the rule. Use "outdated_page" ONLY IF one of the pages explicitly shows a date (older vs. newer) OR explicitly says it is archived, deprecated, superseded, or an old policy. If neither page shows a date or says it is archived, NEVER use "outdated_page" — use "real_contradiction" instead. When using "outdated_page", set "newer_page" and "older_page" to their exact page IDs.
- "valid_exception": Both rules are intentionally valid at the same time because they explicitly apply to different scopes — for example, different regions/countries, different membership plans/tiers, or a clearly labeled exception for a specific product category or channel.
- "drop": The two quotes cover DIFFERENT things (for example, return eligibility window vs. refund processing time, standard delivery vs. express delivery, or two separate policies that do not conflict), OR the two quotes actually agree (including equivalent numbers/units or paraphrases), OR one of the quotes does not support a conflict.

Be disciplined:
- If two pages disagree on the SAME rule (even in everyday wording), keep it as "real_contradiction".
- If two pages describe DIFFERENT rules (such as how long you have to return an item vs. how long a refund takes to arrive), label it "drop".
- Never mark a page "outdated_page" just because one page sounds more formal or official than another.

Return ONLY valid JSON with this exact shape:
{
  "verified": [
    {
      "id": "C1",
      "label": "real_contradiction | outdated_page | valid_exception | drop",
      "reason": "one brief plain-English sentence explaining why",
      "newer_page": "exact_page_id_or_null",
      "older_page": "exact_page_id_or_null"
    }
  ]
}"""


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    txt = raw_text.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt).strip()
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(txt[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            raise LLMAuditError(f"LLM returned invalid JSON: {exc}") from exc
    raise LLMAuditError(f"LLM did not return a JSON object. Raw response started with: {txt[:200]!r}")


def _is_context_length_error(status_code: int, body: str) -> bool:
    low = body.lower()
    return status_code in (400, 413) and any(
        k in low
        for k in (
            "context_length",
            "maximum context length",
            "prompt is too long",
            "too many tokens",
            "exceeds the maximum",
            "token limit",
            "input is too long",
        )
    )


def _call_llm_http(
    config: LLMAuditConfig,
    system_prompt: str,
    user_prompt: str,
    *,
    timeout: float = 120.0,
    client: httpx.Client | None = None,
) -> str:
    own_client = client is None
    http = client or httpx.Client(timeout=timeout)
    try:
        if config.provider == "anthropic":
            resp = http.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": config.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": config.model,
                    "max_tokens": 4096,
                    "temperature": 0.0,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                },
            )
            if resp.status_code != 200:
                if _is_context_length_error(resp.status_code, resp.text):
                    raise LLMAuditError(
                        f"Pages are too long for model '{config.model}' (API returned HTTP {resp.status_code}). "
                        "Reduce the number of pages or shorten the input."
                    )
                raise LLMAuditError(
                    f"Anthropic API request failed for model '{config.model}' (HTTP {resp.status_code}): {resp.text[:300]}"
                )
            data = resp.json()
            blocks = data.get("content") or []
            return "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")

        if config.provider == "gemini":
            resp = http.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{config.model}:generateContent",
                headers={
                    "x-goog-api-key": config.api_key,
                    "content-type": "application/json",
                },
                json={
                    "system_instruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"parts": [{"text": user_prompt}]}],
                    "generationConfig": {
                        "temperature": 0.0,
                        "responseMimeType": "application/json",
                        "maxOutputTokens": 8192,
                    },
                },
            )
            if resp.status_code != 200:
                if _is_context_length_error(resp.status_code, resp.text):
                    raise LLMAuditError(
                        f"Pages are too long for model '{config.model}' (API returned HTTP {resp.status_code}). "
                        "Reduce the number of pages or shorten the input."
                    )
                raise LLMAuditError(
                    f"Gemini API request failed for model '{config.model}' (HTTP {resp.status_code}): {resp.text[:300]}"
                )
            data = resp.json()
            cands = data.get("candidates") or []
            if not cands:
                raise LLMAuditError(f"Gemini API returned no candidates for model '{config.model}'.")
            parts = (cands[0].get("content") or {}).get("parts") or []
            return "".join(p.get("text", "") for p in parts if isinstance(p, dict))

        if config.provider == "openai":
            resp = http.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {config.api_key}",
                    "content-type": "application/json",
                },
                json={
                    "model": config.model,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "max_tokens": 4096,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
            )
            if resp.status_code != 200:
                if _is_context_length_error(resp.status_code, resp.text):
                    raise LLMAuditError(
                        f"Pages are too long for model '{config.model}' (API returned HTTP {resp.status_code}). "
                        "Reduce the number of pages or shorten the input."
                    )
                raise LLMAuditError(
                    f"OpenAI API request failed for model '{config.model}' (HTTP {resp.status_code}): {resp.text[:300]}"
                )
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise LLMAuditError(f"OpenAI API returned no choices for model '{config.model}'.")
            return str((choices[0].get("message") or {}).get("content") or "")

        raise LLMAuditError(f"Unsupported provider: {config.provider}")
    except LLMAuditError:
        raise
    except httpx.HTTPError as exc:
        raise LLMAuditError(f"LLM HTTP request failed for model '{config.model}': {exc}") from exc
    except Exception as exc:
        raise LLMAuditError(f"Unexpected LLM audit error for model '{config.model}': {exc}") from exc
    finally:
        if own_client:
            http.close()


def _resolve_doc(page_ref: str, by_id: dict[str, SourceDocument], by_title: dict[str, SourceDocument]) -> SourceDocument | None:
    key = page_ref.strip()
    if key in by_id:
        return by_id[key]
    if key in by_title:
        return by_title[key]
    low = key.lower()
    for doc_id, doc in by_id.items():
        if doc_id.lower() == low:
            return doc
    for title, doc in by_title.items():
        if title.lower() == low:
            return doc
    return None


def audit_corpus_llm(
    documents: list[SourceDocument],
    *,
    corpus_name: str = "Shop Audit",
    config: LLMAuditConfig | None = None,
    env_path: Path | str = ".env",
    max_input_chars: int = DEFAULT_MAX_INPUT_CHARS,
    timeout: float = 120.0,
    llm_caller: Callable[[str, str], str] | None = None,
    http_client: httpx.Client | None = None,
    wrong_quotes_out: list[dict[str, Any]] | None = None,
) -> CorpusAuditReport:
    """Run two-pass pure-LLM contradiction audit + deterministic exact-quote filtering.

    Never uses `shop_rules` or `SPODEG`. Never falls back silently on error.
    """
    t0 = time.perf_counter()
    active_config = config or load_llm_audit_config(env_path=env_path)

    if not documents:
        raise LLMAuditError("No readable pages were provided to audit.")

    pages_block = _format_pages_block(documents)
    if len(pages_block) > max_input_chars:
        raise LLMAuditError(
            f"Pages are too long for a single LLM request ({len(pages_block):,} characters; "
            f"limit is {max_input_chars:,}). Reduce --max-pages or shorten the input."
        )

    def _invoke(sys_p: str, usr_p: str) -> str:
        if llm_caller is not None:
            return llm_caller(sys_p, usr_p)
        return _call_llm_http(active_config, sys_p, usr_p, timeout=timeout, client=http_client)

    # Pass 1: Send ALL pages in ONE request to find every contradiction (including multi-per-pair & same-page)
    pass1_user = (
        f"Here are all {len(documents)} pages from {corpus_name}.\n"
        "Find every contradiction across pages (including multiple contradictions between the same two pages) "
        "and any contradiction within a single page. Copy exact word-for-word quotes.\n\n"
        f"{pages_block}"
    )
    raw_p1 = _invoke(_PASS1_SYSTEM, pass1_user)
    p1_data = _extract_json_object(raw_p1)
    raw_candidates = p1_data.get("candidates")
    if not isinstance(raw_candidates, list):
        raise LLMAuditError("LLM Pass 1 response JSON is missing a 'candidates' list.")

    candidates: list[dict[str, str]] = []
    for idx, item in enumerate(raw_candidates, start=1):
        if not isinstance(item, dict):
            continue
        cid = str(item.get("id") or f"C{idx}").strip()
        candidates.append(
            {
                "id": cid,
                "page_a": str(item.get("page_a") or "").strip(),
                "quote_a": str(item.get("quote_a") or "").strip(),
                "page_b": str(item.get("page_b") or "").strip(),
                "quote_b": str(item.get("quote_b") or "").strip(),
                "summary": str(item.get("summary") or "").strip(),
            }
        )

    if not candidates:
        return CorpusAuditReport(
            corpus_name=corpus_name,
            total_docs=len(documents),
            total_chunks=len(documents),
            candidate_pairs_checked=0,
            audit_time_ms=(time.perf_counter() - t0) * 1000.0,
            summary_counts={"ACTIVE_CONFLICT": 0, "STALE_SUPERSEDED": 0, "SCOPE_SPLIT": 0},
            findings=[],
            metadata_warnings=[],
            model_name=active_config.model,
            dropped_wrong_quotes=0,
        )

    # Pass 2: Second single request to check each candidate and classify it
    pass2_user = (
        f"PAGES ({len(documents)} total):\n{pages_block}\n\n"
        "CANDIDATES FROM PASS 1:\n"
        f"{json.dumps({'candidates': candidates}, indent=2)}\n\n"
        "Verify each candidate ID and return ONLY valid JSON."
    )
    raw_p2 = _invoke(_PASS2_SYSTEM, pass2_user)
    p2_data = _extract_json_object(raw_p2)
    raw_verified = p2_data.get("verified")
    if not isinstance(raw_verified, list):
        raise LLMAuditError("LLM Pass 2 response JSON is missing a 'verified' list.")

    verdicts_by_id: dict[str, dict[str, Any]] = {}
    for item in raw_verified:
        if isinstance(item, dict) and item.get("id"):
            verdicts_by_id[str(item["id"]).strip()] = item

    # Deterministic exact-quote check in code: drop any finding whose quotes aren't word-for-word on those pages
    by_id = {d.doc_id: d for d in documents}
    by_title = {d.title: d for d in documents}

    label_map = {
        "real_contradiction": ("ACTIVE_CONFLICT", "HIGH"),
        "outdated_page": ("STALE_SUPERSEDED", "MEDIUM"),
        "valid_exception": ("SCOPE_SPLIT", "LOW"),
    }

    findings: list[AuditFinding] = []
    seen_exact: set[tuple[str, str, str, str, str]] = set()
    dropped_wrong_quotes = 0

    for cand in candidates:
        verdict = verdicts_by_id.get(cand["id"])
        if verdict is None:
            continue
        label = str(verdict.get("label") or "").strip().lower()
        if label == "drop" or label not in label_map:
            continue

        doc_a = _resolve_doc(cand["page_a"], by_id, by_title)
        doc_b = _resolve_doc(cand["page_b"], by_id, by_title)
        quote_a = cand["quote_a"]
        quote_b = cand["quote_b"]

        qa_ok = doc_a is not None and quote_exists_verbatim(quote_a, doc_a.content)
        qb_ok = doc_b is not None and quote_exists_verbatim(quote_b, doc_b.content)
        if not (qa_ok and qb_ok):
            dropped_wrong_quotes += 1
            if wrong_quotes_out is not None:
                wrong_quotes_out.append(
                    {
                        "id": cand["id"],
                        "label": label,
                        "page_a": cand["page_a"],
                        "quote_a": quote_a,
                        "quote_a_valid": qa_ok,
                        "page_b": cand["page_b"],
                        "quote_b": quote_b,
                        "quote_b_valid": qb_ok,
                    }
                )
            continue

        assert doc_a is not None and doc_b is not None
        ftype, sev = label_map[label]
        reason = str(verdict.get("reason") or cand["summary"] or label).strip()

        # For outdated_page, place newer page in doc_a and older page in doc_b so reports show doc_b as outdated
        winner, loser = doc_a, doc_b
        exc_w, exc_l = quote_a, quote_b
        if ftype == "STALE_SUPERSEDED":
            newer_ref = str(verdict.get("newer_page") or "").strip()
            older_ref = str(verdict.get("older_page") or "").strip()
            newer_doc = _resolve_doc(newer_ref, by_id, by_title) if newer_ref else None
            older_doc = _resolve_doc(older_ref, by_id, by_title) if older_ref else None
            if (
                newer_doc is not None
                and older_doc is not None
                and newer_doc.doc_id == doc_b.doc_id
                and older_doc.doc_id == doc_a.doc_id
            ):
                winner, loser = doc_b, doc_a
                exc_w, exc_l = quote_b, quote_a

        dedup_key = (
            ftype,
            winner.doc_id,
            _normalize_ws(exc_w),
            loser.doc_id,
            _normalize_ws(exc_l),
        )
        if dedup_key in seen_exact:
            continue
        seen_exact.add(dedup_key)

        findings.append(
            AuditFinding(
                finding_id="",
                finding_type=ftype,
                severity=sev,
                doc_a_id=winner.doc_id,
                doc_a_title=winner.title,
                doc_b_id=loser.doc_id,
                doc_b_title=loser.title,
                confidence=1.0,
                reason=reason,
                excerpt_a=exc_w,
                excerpt_b=exc_l,
                scope_a={},
                scope_b={},
                recommendation=reason,
            )
        )

    sev_rank = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    findings.sort(key=lambda f: (sev_rank[f.severity], f.doc_a_id, f.doc_b_id))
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
        total_chunks=len(documents),
        candidate_pairs_checked=len(candidates),
        audit_time_ms=(time.perf_counter() - t0) * 1000.0,
        summary_counts=counts,
        findings=findings,
        metadata_warnings=[],
        model_name=active_config.model,
        dropped_wrong_quotes=dropped_wrong_quotes,
    )
