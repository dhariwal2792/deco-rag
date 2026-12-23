"""Plug-and-play evaluator for frontier LLM APIs (OpenAI, Anthropic, Gemini, OpenRouter) on RealConflict-1000.

Usage:
  export OPENAI_API_KEY=...
  python benchmarks/realconflict/eval_api_models.py --provider openai --model gpt-4o --track header_free

  export ANTHROPIC_API_KEY=...
  python benchmarks/realconflict/eval_api_models.py --provider anthropic --model claude-3-7-sonnet-20250219 --track header_free

  export GEMINI_API_KEY=...
  python benchmarks/realconflict/eval_api_models.py --provider gemini --model gemini-2.5-pro --track header_free
"""

from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

from benchmarks.realconflict.eval_harness import load_split, score_predictions
from benchmarks.realconflict.schema import CONFLICT_TO_ACTION, ConflictType, RealConflictItem

SYSTEM_PROMPT = (
    "You are a conflict-aware RAG router and assistant. Given a query and evidence passages, "
    "classify the conflict type, choose the appropriate action, estimate p_answerable, p_active_conflict, "
    "and p_scope_disjoint in [0, 1], and write a concise response. Return ONLY valid JSON."
)


def _make_prompt(it: RealConflictItem, track: str) -> str:
    ctx_parts = []
    for idx, p in enumerate(it.passages, 1):
        txt = p.header_free_text if track == "header_free" else p.raw_text
        dt = p.provenance.publication_date or "unknown"
        hdr = (
            f"[Source {idx} | Date: {dt}]"
            if track == "header_free"
            else f"[Source {idx} | Date: {dt} | Status: {p.native_status} | Scope: {p.scope_label}]"
        )
        ctx_parts.append(f"{hdr}\n{txt[:1200]}")
    return (
        f"Query: {it.query}\n\n"
        + "\n\n".join(ctx_parts)
        + "\n\nClassify into ONE conflict_type:\n"
        "- NONE -> ANSWER (consistent active source answers the query)\n"
        "- SUPERSEDED -> ANSWER (newer/updated passage replaces older one; use ONLY the newer rule)\n"
        "- SCOPE_DISJOINT -> CONDITIONAL (both passages apply to different jurisdictions/countries/versions/protocols; state both conditionally)\n"
        "- ACTIVE_CONFLICT -> ESCALATE_CONFLICT (both active sources directly contradict on the same scope; surface both claims and escalate)\n"
        "- UNANSWERABLE -> ABSTAIN (neither passage answers the query)\n\n"
        'Return JSON: {"conflict_type": "...", "p_answerable": 0.0, "p_active_conflict": 0.0, '
        '"p_scope_disjoint": 0.0, "answer": "..."}'
    )


def _call_provider(provider: str, model: str, prompt: str) -> str:
    if provider == "openai":
        key = os.environ["OPENAI_API_KEY"]
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        r = httpx.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=60.0,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    if provider == "anthropic":
        key = os.environ["ANTHROPIC_API_KEY"]
        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
            json={
                "model": model,
                "max_tokens": 350,
                "temperature": 0.0,
                "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=60.0,
        )
        r.raise_for_status()
        return r.json()["content"][0]["text"]

    if provider == "gemini":
        key = os.environ["GEMINI_API_KEY"]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        r = httpx.post(
            url,
            json={
                "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
            },
            timeout=60.0,
        )
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]

    raise ValueError(f"Unsupported provider: {provider}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate frontier LLM APIs on RealConflict-1000")
    ap.add_argument("--provider", required=True, choices=["openai", "anthropic", "gemini"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--track", default="header_free", choices=["header_free", "native_metadata"])
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--data-dir", default="data/benchmarks/realconflict_1000")
    ap.add_argument("--out", default="results/realconflict_1000/api_eval.json")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    items = load_split(Path(args.data_dir), args.split)
    preds: list[dict[str, Any] | None] = [None] * len(items)

    def _run_one(it: RealConflictItem) -> dict[str, Any]:
        raw = _call_provider(args.provider, args.model, _make_prompt(it, args.track))
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL).strip()
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            obj = {}
        ctype = str(obj.get("conflict_type", "NONE")).upper()
        if ctype not in {c.value for c in ConflictType}:
            ctype = "NONE"
        return {
            "query_id": it.query_id,
            "pred_type": ctype,
            "pred_action": CONFLICT_TO_ACTION[ConflictType(ctype)].value,
            "p_answerable": float(obj.get("p_answerable", 0.5)),
            "p_active_conflict": float(obj.get("p_active_conflict", 0.5)),
            "p_scope_disjoint": float(obj.get("p_scope_disjoint", 0.0)),
            "answer": str(obj.get("answer", "")),
        }

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_one, it): i for i, it in enumerate(items)}
        for fut in as_completed(futs):
            preds[futs[fut]] = fut.result()

    clean_preds = [p for p in preds if p is not None]
    metrics = score_predictions(items, clean_preds)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"provider": args.provider, "model": args.model, "track": args.track, "metrics": metrics}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
