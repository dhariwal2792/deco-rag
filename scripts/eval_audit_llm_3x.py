"""Run `decorag audit --llm` 3 times across all 3 test sets:
  1. `data/benchmarks/audit_shop_40.json` (40 pairs: 20 contradictions + 20 clean)
  2. `data/benchmarks/audit_whole_shops_5.json` (5 whole shops, 10 pages each)
  3. `data/benchmarks/fresh_shops_ground_truth.json` (3 practice shops: pets, furniture, skincare)

Reports per-run contradictions found, wrong quotes dropped by code, and false alarms,
saving the full structured results to `results/audit_llm_3x_eval.json`.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from decorag.audit import (
    LLMAuditConfig,
    audit_corpus_llm,
    load_llm_audit_config,
    load_raw_pages_for_llm,
)
from decorag.schemas import SourceDocument

SHOP_40_PATH = Path("data/benchmarks/audit_shop_40.json")
WHOLE_5_PATH = Path("data/benchmarks/audit_whole_shops_5.json")
FRESH_GT_PATH = Path("data/benchmarks/fresh_shops_ground_truth.json")
OUT_JSON = Path("results/audit_llm_3x_eval.json")


def _canon_pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _eval_shop_40_run(pairs: list[dict[str, Any]], cfg: LLMAuditConfig, max_workers: int = 3) -> dict[str, Any]:
    def _one(pair: dict[str, Any]) -> dict[str, Any]:
        docs = [
            SourceDocument(
                doc_id=pair["doc_a"]["doc_id"],
                title=pair["doc_a"]["title"],
                content=pair["doc_a"]["content"],
            ),
            SourceDocument(
                doc_id=pair["doc_b"]["doc_id"],
                title=pair["doc_b"]["title"],
                content=pair["doc_b"]["content"],
            ),
        ]
        wrong_q: list[dict[str, Any]] = []
        rep = audit_corpus_llm(docs, corpus_name=pair["pair_id"], config=cfg, wrong_quotes_out=wrong_q)
        n_active = rep.summary_counts["ACTIVE_CONFLICT"]
        is_con = bool(pair["is_contradiction"])
        flagged = n_active > 0
        outcome = (
            "TP" if (is_con and flagged)
            else "FN" if (is_con and not flagged)
            else "FP" if (not is_con and flagged)
            else "TN"
        )
        return {
            "pair_id": pair["pair_id"],
            "is_contradiction": is_con,
            "outcome": outcome,
            "active_conflicts": n_active,
            "stale_superseded": rep.summary_counts["STALE_SUPERSEDED"],
            "scope_splits": rep.summary_counts["SCOPE_SPLIT"],
            "wrong_quotes": rep.dropped_wrong_quotes,
            "wrong_quote_details": wrong_q,
        }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        rows = list(pool.map(_one, pairs))

    tp = sum(1 for r in rows if r["outcome"] == "TP")
    fn = sum(1 for r in rows if r["outcome"] == "FN")
    fp = sum(1 for r in rows if r["outcome"] == "FP")
    tn = sum(1 for r in rows if r["outcome"] == "TN")
    wq = sum(r["wrong_quotes"] for r in rows)
    return {
        "found": tp,
        "expected": tp + fn,
        "missed": fn,
        "false_alarms": fp,
        "clean_total": fp + tn,
        "wrong_quotes": wq,
        "missed_ids": [r["pair_id"] for r in rows if r["outcome"] == "FN"],
        "false_alarm_ids": [r["pair_id"] for r in rows if r["outcome"] == "FP"],
        "per_pair": rows,
    }


def _eval_whole_shops_run(
    shop_items: list[tuple[str, str, list[SourceDocument], list[tuple[str, str]]]],
    cfg: LLMAuditConfig,
    max_workers: int = 3,
) -> dict[str, Any]:
    def _one(item: tuple[str, str, list[SourceDocument], list[tuple[str, str]]]) -> dict[str, Any]:
        shop_id, shop_name, docs, expected_list = item
        wrong_q: list[dict[str, Any]] = []
        rep = audit_corpus_llm(docs, corpus_name=shop_name, config=cfg, wrong_quotes_out=wrong_q)
        expected_set = {_canon_pair(a, b) for a, b in expected_list}
        active_findings = [f for f in rep.findings if f.finding_type == "ACTIVE_CONFLICT"]
        found_pairs_list = [_canon_pair(f.doc_a_id, f.doc_b_id) for f in active_findings]
        found_pairs_set = set(found_pairs_list)

        tp_pairs = sorted(expected_set & found_pairs_set)
        missed_pairs = sorted(expected_set - found_pairs_set)
        fp_pairs = sorted(found_pairs_set - expected_set)

        return {
            "shop_id": shop_id,
            "num_pages": len(docs),
            "expected": len(expected_set),
            "found": len(tp_pairs),
            "missed": len(missed_pairs),
            "false_alarms": len(fp_pairs),
            "wrong_quotes": rep.dropped_wrong_quotes,
            "stale_superseded": rep.summary_counts["STALE_SUPERSEDED"],
            "scope_splits": rep.summary_counts["SCOPE_SPLIT"],
            "found_pairs": [list(p) for p in tp_pairs],
            "missed_pairs": [list(p) for p in missed_pairs],
            "false_alarm_pairs": [list(p) for p in fp_pairs],
            "wrong_quote_details": wrong_q,
            "all_findings": [
                {
                    "type": f.finding_type,
                    "pair": [f.doc_a_id, f.doc_b_id],
                    "reason": f.reason,
                    "quote_a": f.excerpt_a,
                    "quote_b": f.excerpt_b,
                }
                for f in rep.findings
            ],
        }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        per_shop = list(pool.map(_one, shop_items))

    return {
        "found": sum(s["found"] for s in per_shop),
        "expected": sum(s["expected"] for s in per_shop),
        "missed": sum(s["missed"] for s in per_shop),
        "false_alarms": sum(s["false_alarms"] for s in per_shop),
        "wrong_quotes": sum(s["wrong_quotes"] for s in per_shop),
        "per_shop": per_shop,
    }


def main() -> None:
    cfg = load_llm_audit_config()
    print(f"Using model={cfg.model} (provider={cfg.provider})")

    shop_40_pairs = json.loads(SHOP_40_PATH.read_text(encoding="utf-8"))["pairs"]

    whole_5_raw = json.loads(WHOLE_5_PATH.read_text(encoding="utf-8"))["shops"]
    whole_5_items: list[tuple[str, str, list[SourceDocument], list[tuple[str, str]]]] = []
    for s in whole_5_raw:
        docs = [
            SourceDocument(doc_id=p["doc_id"], title=p["title"], content=p["content"])
            for p in s["pages"]
        ]
        exp = [(e["pair"][0], e["pair"][1]) for e in s["expected_contradictions"]]
        whole_5_items.append((s["shop_id"], s["shop_name"], docs, exp))

    fresh_raw = json.loads(FRESH_GT_PATH.read_text(encoding="utf-8"))["shops"]
    fresh_items: list[tuple[str, str, list[SourceDocument], list[tuple[str, str]]]] = []
    for s in fresh_raw:
        docs = load_raw_pages_for_llm(Path(s["dir"]))
        exp = [(a, b) for a, b in s["expected_contradictions"]]
        fresh_items.append((s["shop_id"], s["shop_id"], docs, exp))

    out: dict[str, Any] = {
        "model": cfg.model,
        "provider": cfg.provider,
        "num_runs": 3,
        "datasets": {
            "audit_shop_40": [],
            "audit_whole_shops_5": [],
            "fresh_shops": [],
        },
    }

    for run_idx in range(1, 4):
        t0 = time.perf_counter()
        print(f"\n=== RUN {run_idx}/3 ===")

        r40 = _eval_shop_40_run(shop_40_pairs, cfg)
        r40["run"] = run_idx
        out["datasets"]["audit_shop_40"].append(r40)
        print(
            f"  audit_shop_40:       found={r40['found']}/{r40['expected']}, "
            f"wrong_quotes={r40['wrong_quotes']}, false_alarms={r40['false_alarms']} "
            f"| missed={r40['missed_ids']} | FP={r40['false_alarm_ids']}"
        )

        r5 = _eval_whole_shops_run(whole_5_items, cfg)
        r5["run"] = run_idx
        out["datasets"]["audit_whole_shops_5"].append(r5)
        print(
            f"  audit_whole_shops_5: found={r5['found']}/{r5['expected']}, "
            f"wrong_quotes={r5['wrong_quotes']}, false_alarms={r5['false_alarms']}"
        )
        for s in r5["per_shop"]:
            print(
                f"    - {s['shop_id']}: found={s['found']}/{s['expected']}, "
                f"wrong_quotes={s['wrong_quotes']}, FP={s['false_alarms']}"
                + (f" missed={s['missed_pairs']}" if s["missed_pairs"] else "")
                + (f" fp_pairs={s['false_alarm_pairs']}" if s["false_alarm_pairs"] else "")
            )

        rf = _eval_whole_shops_run(fresh_items, cfg)
        rf["run"] = run_idx
        out["datasets"]["fresh_shops"].append(rf)
        print(
            f"  fresh_shops:         found={rf['found']}/{rf['expected']}, "
            f"wrong_quotes={rf['wrong_quotes']}, false_alarms={rf['false_alarms']}"
        )
        for s in rf["per_shop"]:
            print(
                f"    - {s['shop_id']}: found={s['found']}/{s['expected']}, "
                f"wrong_quotes={s['wrong_quotes']}, FP={s['false_alarms']}"
                + (f" missed={s['missed_pairs']}" if s["missed_pairs"] else "")
                + (f" fp_pairs={s['false_alarm_pairs']}" if s["false_alarm_pairs"] else "")
            )

        print(f"  Run {run_idx} elapsed: {time.perf_counter() - t0:.1f}s")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved full 3x LLM evaluation -> {OUT_JSON}")


if __name__ == "__main__":
    main()
