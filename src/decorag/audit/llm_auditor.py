"""Pure two-pass LLM contradiction auditor (`decorag audit --llm`).

Does NOT use `shop_rules` or `SPODEG`:
  1. Pass 1: Sends all pages in a single LLM request asking for every contradiction
     (including multiple contradictions between the same two pages and within one page),
     with exact page names and word-for-word quotes.
  2. Pass 2: Sends all Pass 1 candidates + pages in a second single LLM request to
     verify and label each as `real_contradiction`, `outdated_page`, `valid_exception`,
     or `drop` (different subjects / agreeing rules). Missing or unknown labels are
     retried once, then listed as `NOT_SORTED` ("not sorted") — never dropped silently.
     `outdated_page` is accepted only if the older page shows a date or says it is old
     or archived; otherwise it is kept as a real contradiction.
  3. Deterministic code check: Drops any finding whose quotes do not appear
     word-for-word on their cited pages (treating curly/straight quotes and all dashes
     as equivalent while displaying the page's original text in the report).

Reads model name and API key from `.env` / environment, prints the model name in the
report, and fails loudly on missing config, oversized inputs, truncated responses, or
API/parse errors (never switches modes silently).
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

from decorag.audit.auditor import AuditFinding, CorpusAuditReport
from decorag.schemas import SourceDocument

DEFAULT_MAX_INPUT_CHARS = 400_000
MAX_OUTPUT_TOKENS = 16_000
DEFAULT_LLM_TIMEOUT_SECONDS = 600.0

_VALID_PASS2_LABELS = frozenset({"real_contradiction", "outdated_page", "valid_exception", "drop"})

# Character normalization table for quote verification: curly/straight quotes & all dashes equivalent
_SINGLE_QUOTE_CHARS = frozenset("\u2018\u2019\u201a\u201b\u2032\u02bc")
_DOUBLE_QUOTE_CHARS = frozenset("\u201c\u201d\u201e\u201f\u2033\u00ab\u00bb")
_DASH_CHARS = frozenset("\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe58\ufe63\uff0d")

_ARCHIVED_OR_OLD_RE = re.compile(
    r"\b(?:archived?|deprecated|superseded|obsolete|retired|legacy|outdated|"
    r"old\s+(?:policy|version|terms|page|guide|rules?)|"
    r"no\s+longer\s+(?:valid|active|in\s+effect|current)|replaced\s+by)\b",
    re.IGNORECASE,
)

_PAGE_DATE_RE = re.compile(
    r"\b(?:"
    r"(?:19|20)\d{2}[-/](?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12]\d|3[01])|"
    r"(?:0?[1-9]|[12]\d|3[01])\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(?:19|20)\d{2}|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+"
    r"(?:\d{1,2},?\s+)?(?:19|20)\d{2}|"
    r"(?:effective|updated|revised|published|dated|last\s+updated|last\s+modified|as\s+of|archive(?:d)?|policy)"
    r"[^.\n]{0,24}(?:19|20)\d{2}"
    r")\b|\((?:19|20)\d{2}\)",
    re.IGNORECASE,
)


class LLMAuditError(RuntimeError):
    """Raised when `decorag audit --llm` cannot complete (never falls back silently)."""


class _LLMCutOffError(LLMAuditError):
    """Raised specifically when an LLM response was truncated / cut off."""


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
            "Set DECORAG_LLM_MODEL (e.g. claude-sonnet-4-6 or gpt-4o-mini) "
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


def _normalize_char(ch: str) -> str:
    if ch in _SINGLE_QUOTE_CHARS:
        return "'"
    if ch in _DOUBLE_QUOTE_CHARS:
        return '"'
    if ch in _DASH_CHARS:
        return "-"
    return ch.lower()


def _normalize_with_map(text: str) -> tuple[str, list[int], list[int]]:
    """Normalize text by ignoring whitespace and case, and equating quotes/dashes, with index map."""
    norm_chars: list[str] = []
    orig_starts: list[int] = []
    orig_ends: list[int] = []

    for i, ch in enumerate(text):
        if ch.isspace():
            continue
        for mapped_ch in _normalize_char(ch):
            norm_chars.append(mapped_ch)
            orig_starts.append(i)
            orig_ends.append(i + 1)

    return "".join(norm_chars), orig_starts, orig_ends


def _normalize_for_match(text: str) -> str:
    norm, _, _ = _normalize_with_map(text)
    return norm


def find_verbatim_quote(quote: str, page_text: str) -> str | None:
    """Locate `quote` word-for-word on `page_text` (curly/straight quotes & all dashes equal).

    Returns the page's exact original substring when found, or None if not verbatim.
    """
    norm_q = _normalize_for_match(quote)
    if len(norm_q) < 8:
        return None
    norm_page, starts, ends = _normalize_with_map(page_text)
    pos = norm_page.find(norm_q)
    if pos == -1:
        return None
    orig_start = starts[pos]
    orig_end = ends[pos + len(norm_q) - 1]
    return page_text[orig_start:orig_end]


def quote_exists_verbatim(quote: str, page_text: str) -> bool:
    """Return True iff `quote` appears word-for-word on `page_text`."""
    return find_verbatim_quote(quote, page_text) is not None


def _page_shows_date_or_archived(doc: SourceDocument) -> bool:
    """Return True only if the page itself shows a date or says it is old or archived."""
    text = f"{doc.title}\n{doc.content}"
    return bool(_ARCHIVED_OR_OLD_RE.search(text) or _PAGE_DATE_RE.search(text))


def _format_pages_block(documents: list[SourceDocument]) -> str:
    parts: list[str] = []
    for doc in documents:
        parts.append(
            f"=== PAGE: {doc.doc_id} | TITLE: {doc.title} ===\n{doc.content.strip()}\n=== END PAGE: {doc.doc_id} ==="
        )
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
- "outdated_page": One page contradicts an older version of the rule. Use "outdated_page" ONLY IF the older page explicitly shows a date OR explicitly says it is old, archived, deprecated, superseded, or legacy. If the page does not show a date or say it is old/archived, NEVER use "outdated_page" — use "real_contradiction" instead. When using "outdated_page", set "newer_page" and "older_page" to their exact page IDs.
- "valid_exception": Both rules are intentionally valid at the same time because they explicitly apply to different scopes — for example, different regions/countries, different membership plans/tiers, or a clearly labeled exception for a specific product category or channel.
- "drop": The two quotes cover DIFFERENT things (for example, return eligibility window vs. refund processing time, standard delivery vs. express delivery, or two separate policies that do not conflict), OR the two quotes actually agree (including equivalent numbers/units or paraphrases), OR one of the quotes does not support a conflict.

Be disciplined:
- Return an entry for EVERY candidate ID in the input list.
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


def _looks_cut_off_json(raw_text: str) -> bool:
    """Return True if raw_text appears to contain an incomplete / truncated JSON object."""
    txt = raw_text.strip()
    start = txt.find("{")
    if start == -1:
        return False
    sub = txt[start:]
    depth = 0
    in_str = False
    escaped = False
    for ch in sub:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
    return in_str or depth > 0


def _extract_json_object(raw_text: str, *, expected_key: str | None = None) -> dict[str, Any]:
    """Read complete JSON objects one at a time and return the last one with `expected_key` list.

    Handles trailing commentary containing `}` and multiple JSON blocks (e.g. a corrected second
    JSON block) without failing with 'Extra data'. Raises `_LLMCutOffError` when output looks
    truncated/cut off.
    """
    decoder = json.JSONDecoder()
    parsed_objects: list[dict[str, Any]] = []
    pos = 0
    n = len(raw_text)

    while pos < n:
        idx = raw_text.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(raw_text, idx)
        except json.JSONDecodeError:
            pos = idx + 1
            continue
        if isinstance(obj, dict):
            parsed_objects.append(obj)
        pos = end_idx

    if expected_key is not None:
        matching = [o for o in parsed_objects if isinstance(o.get(expected_key), list)]
        if matching:
            return matching[-1]
    elif parsed_objects:
        return parsed_objects[-1]

    if _looks_cut_off_json(raw_text):
        raise _LLMCutOffError(
            "LLM response was cut off before finishing its JSON output. "
            "Reduce the number of pages or shorten the input and try again."
        )

    if expected_key is not None:
        raise LLMAuditError(
            f"LLM response did not contain a valid JSON object with a '{expected_key}' list. "
            f"Raw response started with: {raw_text.strip()[:200]!r}"
        )
    raise LLMAuditError(
        f"LLM did not return a valid JSON object. Raw response started with: {raw_text.strip()[:200]!r}"
    )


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
    timeout: float = DEFAULT_LLM_TIMEOUT_SECONDS,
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
                    "max_tokens": MAX_OUTPUT_TOKENS,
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
            if data.get("stop_reason") == "max_tokens":
                raise _LLMCutOffError(
                    f"LLM response from '{config.model}' was cut off (hit the {MAX_OUTPUT_TOKENS:,}-token output limit). "
                    "Reduce the number of pages and try again."
                )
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
                        "maxOutputTokens": MAX_OUTPUT_TOKENS,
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
            if str(cands[0].get("finishReason") or "").upper() in ("MAX_TOKENS", "LENGTH"):
                raise _LLMCutOffError(
                    f"LLM response from '{config.model}' was cut off (hit the {MAX_OUTPUT_TOKENS:,}-token output limit). "
                    "Reduce the number of pages and try again."
                )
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
                    "max_tokens": MAX_OUTPUT_TOKENS,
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
            if str(choices[0].get("finish_reason") or "").lower() == "length":
                raise _LLMCutOffError(
                    f"LLM response from '{config.model}' was cut off (hit the {MAX_OUTPUT_TOKENS:,}-token output limit). "
                    "Reduce the number of pages and try again."
                )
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
    timeout: float = DEFAULT_LLM_TIMEOUT_SECONDS,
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

    def _invoke_json(sys_p: str, usr_p: str, expected_key: str) -> dict[str, Any]:
        raw = _invoke(sys_p, usr_p)
        try:
            return _extract_json_object(raw, expected_key=expected_key)
        except _LLMCutOffError:
            raise
        except LLMAuditError:
            retry_prompt = (
                f"{usr_p}\n\n"
                f"IMPORTANT: Your previous response did not contain a valid JSON object with a "
                f"'{expected_key}' list. Return ONLY a single valid JSON object containing '{expected_key}'."
            )
            raw_retry = _invoke(sys_p, retry_prompt)
            return _extract_json_object(raw_retry, expected_key=expected_key)

    # Pass 1: Send ALL pages in ONE request to find every contradiction (including multi-per-pair & same-page)
    pass1_user = (
        f"Here are all {len(documents)} pages from {corpus_name}.\n"
        "Find every contradiction across pages (including multiple contradictions between the same two pages) "
        "and any contradiction within a single page. Copy exact word-for-word quotes.\n\n"
        f"{pages_block}"
    )
    p1_data = _invoke_json(_PASS1_SYSTEM, pass1_user, expected_key="candidates")
    raw_candidates = p1_data["candidates"]

    candidates: list[dict[str, str]] = []
    for item in raw_candidates:
        if not isinstance(item, dict):
            continue
        # Always ignore candidate IDs returned by the model and assign unique C1, C2, ... before Pass 2
        cid = f"C{len(candidates) + 1}"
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
            report_date=date.today().strftime("%B %d, %Y"),
        )

    # Pass 2: Second single request to check each candidate and classify it
    pass2_user = (
        f"PAGES ({len(documents)} total):\n{pages_block}\n\n"
        "CANDIDATES FROM PASS 1:\n"
        f"{json.dumps({'candidates': candidates}, indent=2)}\n\n"
        "Verify every candidate ID and return ONLY valid JSON."
    )
    p2_data = _invoke_json(_PASS2_SYSTEM, pass2_user, expected_key="verified")

    verdicts_by_id: dict[str, dict[str, Any]] = {}
    for item in p2_data["verified"]:
        if isinstance(item, dict) and item.get("id"):
            verdicts_by_id[str(item["id"]).strip()] = item

    # If Pass 2 left out any candidate or returned an unknown label, retry ONCE for those candidates
    unresolved = [
        c
        for c in candidates
        if c["id"] not in verdicts_by_id
        or str(verdicts_by_id[c["id"]].get("label") or "").strip().lower() not in _VALID_PASS2_LABELS
    ]
    if unresolved:
        retry_user = (
            f"PAGES ({len(documents)} total):\n{pages_block}\n\n"
            "The following candidate IDs were missing or had an invalid label. "
            "Classify EVERY ONE of them using ONLY one of: "
            "real_contradiction, outdated_page, valid_exception, drop.\n"
            f"{json.dumps({'candidates': unresolved}, indent=2)}\n\n"
            "Return ONLY valid JSON."
        )
        p2_retry_data = _invoke_json(_PASS2_SYSTEM, retry_user, expected_key="verified")
        for item in p2_retry_data["verified"]:
            if isinstance(item, dict) and item.get("id"):
                cid = str(item["id"]).strip()
                lbl = str(item.get("label") or "").strip().lower()
                if lbl in _VALID_PASS2_LABELS or cid not in verdicts_by_id:
                    verdicts_by_id[cid] = item

    # Deterministic exact-quote check in code:
    # - Curly/straight quotes & all dashes normalized during matching
    # - Original page text shown in report
    # - Never silently drop missing/unknown Pass 2 verdicts (list as NOT_SORTED)
    # - Accept outdated_page ONLY if the older page has a date or says it is old/archived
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
        raw_label = str(verdict.get("label") or "").strip().lower() if verdict is not None else ""
        if raw_label == "drop":
            continue

        doc_a = _resolve_doc(cand["page_a"], by_id, by_title)
        doc_b = _resolve_doc(cand["page_b"], by_id, by_title)
        quote_a = cand["quote_a"]
        quote_b = cand["quote_b"]

        orig_a = find_verbatim_quote(quote_a, doc_a.content) if doc_a is not None else None
        orig_b = find_verbatim_quote(quote_b, doc_b.content) if doc_b is not None else None
        if orig_a is None or orig_b is None:
            dropped_wrong_quotes += 1
            if wrong_quotes_out is not None:
                wrong_quotes_out.append(
                    {
                        "id": cand["id"],
                        "label": raw_label or "not_sorted",
                        "page_a": cand["page_a"],
                        "quote_a": quote_a,
                        "quote_a_valid": orig_a is not None,
                        "page_b": cand["page_b"],
                        "quote_b": quote_b,
                        "quote_b_valid": orig_b is not None,
                    }
                )
            continue

        assert doc_a is not None and doc_b is not None

        # Drop any finding where both quotes are the same text
        if _normalize_for_match(orig_a) == _normalize_for_match(orig_b):
            continue

        if raw_label not in label_map:
            ftype, sev = "NOT_SORTED", "MEDIUM"
            reason = (
                f"Not sorted (verifier returned '{raw_label or 'missing'}'). "
                + (cand["summary"] or "Review both quotes manually.")
            ).strip()
            winner, loser = doc_a, doc_b
            exc_w, exc_l = orig_a, orig_b
        else:
            ftype, sev = label_map[raw_label]
            reason = str((verdict or {}).get("reason") or cand["summary"] or raw_label).strip()
            winner, loser = doc_a, doc_b
            exc_w, exc_l = orig_a, orig_b

            if ftype == "STALE_SUPERSEDED":
                newer_ref = str((verdict or {}).get("newer_page") or "").strip()
                older_ref = str((verdict or {}).get("older_page") or "").strip()
                newer_doc = _resolve_doc(newer_ref, by_id, by_title) if newer_ref else None
                older_doc = _resolve_doc(older_ref, by_id, by_title) if older_ref else None
                if (
                    newer_doc is not None
                    and older_doc is not None
                    and newer_doc.doc_id == doc_b.doc_id
                    and older_doc.doc_id == doc_a.doc_id
                ):
                    winner, loser = doc_b, doc_a
                    exc_w, exc_l = orig_b, orig_a

                # Only accept "outdated_page" if the older page itself has a date or says it is old/archived
                if not _page_shows_date_or_archived(loser):
                    ftype, sev = "ACTIVE_CONFLICT", "HIGH"

        dedup_key = (
            ftype,
            winner.doc_id,
            _normalize_for_match(exc_w),
            loser.doc_id,
            _normalize_for_match(exc_l),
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

    type_rank = {"ACTIVE_CONFLICT": 0, "STALE_SUPERSEDED": 1, "SCOPE_SPLIT": 2, "NOT_SORTED": 3}
    findings.sort(key=lambda f: (type_rank.get(f.finding_type, 9), f.doc_a_id, f.doc_b_id))
    for idx, f in enumerate(findings, start=1):
        f.finding_id = f"AUD-{idx:03d}"

    counts: dict[str, int] = {
        "ACTIVE_CONFLICT": sum(1 for f in findings if f.finding_type == "ACTIVE_CONFLICT"),
        "STALE_SUPERSEDED": sum(1 for f in findings if f.finding_type == "STALE_SUPERSEDED"),
        "SCOPE_SPLIT": sum(1 for f in findings if f.finding_type == "SCOPE_SPLIT"),
    }
    n_not_sorted = sum(1 for f in findings if f.finding_type == "NOT_SORTED")
    if n_not_sorted:
        counts["NOT_SORTED"] = n_not_sorted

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
        report_date=date.today().strftime("%B %d, %Y"),
    )
