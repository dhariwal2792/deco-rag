"""Run `decorag audit --llm` 3 times across all 3 test sets with quote-aware matching:
  1. `data/benchmarks/audit_shop_40.json` (40 pairs: 20 contradictions + 20 clean)
  2. `data/benchmarks/audit_whole_shops_5.json` (5 whole shops, 10 pages each, 10 contradictions)
  3. `data/benchmarks/fresh_shops_ground_truth.json` (3 practice shops, 8 contradictions)

Counts a contradiction as found ONLY when both the page pair AND the quotes match the
expected contradiction (not just the page pair). Reports per-run contradictions found,
wrong quotes dropped by code, not-sorted items, and false alarms, saving full results
to `results/audit_llm_3x_eval.json`.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from decorag.audit import (
    AuditFinding,
    LLMAuditConfig,
    audit_corpus_llm,
    load_llm_audit_config,
    load_raw_pages_for_llm,
)
from decorag.audit.llm_auditor import _normalize_for_match
from decorag.schemas import SourceDocument

SHOP_40_PATH = Path("data/benchmarks/audit_shop_40.json")
WHOLE_5_PATH = Path("data/benchmarks/audit_whole_shops_5.json")
FRESH_GT_PATH = Path("data/benchmarks/fresh_shops_ground_truth.json")
OUT_JSON = Path("results/audit_llm_3x_eval.json")


@dataclass(frozen=True)
class ExpectedContradiction:
    id: str
    page_a: str
    page_b: str
    quote_any_a: tuple[str, ...]
    quote_any_b: tuple[str, ...]


# Quote-matching expectations for untouched `audit_shop_40.json` (20 contradictions)
_SHOP_40_QUOTES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "shop_con_01": (("30 days",), ("60 days",)),
    "shop_con_02": (("2-year", "2 year"), ("lifetime",)),
    "shop_con_03": (("$50",), ("$75",)),
    "shop_con_04": (("0%",), ("15%",)),
    "shop_con_05": (("free", "prepaid"), ("do not provide", "responsible for paying")),
    "shop_con_06": (("final sale", "cannot be returned"), ("eligible for return", "including discounted")),
    "shop_con_07": (("3 days",), ("14 days",)),
    "shop_con_08": (("1 hour",), ("24 hours",)),
    "shop_con_09": (("offer a price match", "price match guarantee"), ("do not offer price matching",)),
    "shop_con_10": (("never expire",), ("12 months",)),
    "shop_con_11": (("stack up to two", "two promotional"), ("only one", "cannot be combined")),
    "shop_con_12": (("180 days",), ("365 days",)),
    "shop_con_13": (("2 days",), ("14 days",)),
    "shop_con_14": (("7 days",), ("30 days",)),
    "shop_con_15": (("cash on delivery",), ("do not accept cash on delivery",)),
    "shop_con_16": (("non-refundable", "cannot be returned"), ("can be returned", "full refund")),
    "shop_con_17": (("5 days",), ("14 days",)),
    "shop_con_18": (("2 days",), ("5 days",)),
    "shop_con_19": (("20%",), ("40%",)),
    "shop_con_20": (("is required", "inside the original shoe box"), ("not required", "any sturdy shipping box")),
}

# Quote-matching expectations for untouched `audit_whole_shops_5.json` (10 contradictions)
_WHOLE_5_QUOTES: dict[tuple[str, str, str], tuple[tuple[str, ...], tuple[str, ...]]] = {
    ("peaktrail_outdoor", "returns_policy", "returns_faq"): (("30 days",), ("60 days",)),
    ("peaktrail_outdoor", "backpack_warranty", "craft_guarantee"): (("2-year", "2 year"), ("lifetime",)),
    ("roastcraft_coffee", "subscription_terms", "autoship_policy"): (("7 days",), ("30 days",)),
    ("roastcraft_coffee", "shipping_policy", "delivery_faq"): (("$50",), ("$75",)),
    ("soundwave_audio", "electronics_returns", "terms_of_sale"): (("0%",), ("15%",)),
    ("soundwave_audio", "order_cancellations", "order_changes"): (("1 hour",), ("24 hours",)),
    ("soundwave_audio", "price_match_policy", "pricing_faq"): (
        ("offer a price match", "price match guarantee"),
        ("do not offer price matching",),
    ),
    ("hearthloom_home", "clearance_policy", "returns_guide"): (
        ("final sale", "cannot be returned"),
        ("eligible for return", "including discounted"),
    ),
    ("hearthloom_home", "gift_card_policy", "vouchers_terms"): (("never expire",), ("12 months",)),
    ("hearthloom_home", "store_pickup", "curbside_pickup"): (("5 days",), ("14 days",)),
}


def finding_matches_expected(finding: AuditFinding, exp: ExpectedContradiction) -> bool:
    """Return True only when BOTH the page pair AND the quotes match `exp`."""
    qa = _normalize_for_match(finding.excerpt_a).lower()
    qb = _normalize_for_match(finding.excerpt_b).lower()
    keys_a = tuple(_normalize_for_match(k).lower() for k in exp.quote_any_a)
    keys_b = tuple(_normalize_for_match(k).lower() for k in exp.quote_any_b)

    if finding.doc_a_id == exp.page_a and finding.doc_b_id == exp.page_b:
        return any(k in qa for k in keys_a) and any(k in qb for k in keys_b)
    if finding.doc_a_id == exp.page_b and finding.doc_b_id == exp.page_a:
        return any(k in qa for k in keys_b) and any(k in qb for k in keys_a)
    return False


def match_findings_to_expected(
    active_findings: list[AuditFinding],
    expected: list[ExpectedContradiction],
) -> tuple[list[str], list[str], list[AuditFinding]]:
    """1-to-1 quote-aware matching between active findings and expected contradictions.

    Returns `(matched_ids, missed_ids, unmatched_false_alarm_findings)`.
    """
    remaining_findings = list(active_findings)
    matched_ids: list[str] = []
    missed_ids: list[str] = []

    for exp in expected:
        hit_idx = next(
            (idx for idx, f in enumerate(remaining_findings) if finding_matches_expected(f, exp)),
            None,
        )
        if hit_idx is not None:
            matched_ids.append(exp.id)
            remaining_findings.pop(hit_idx)
        else:
            missed_ids.append(exp.id)

    return matched_ids, missed_ids, remaining_findings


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
        active_findings = [f for f in rep.findings if f.finding_type == "ACTIVE_CONFLICT"]
        is_con = bool(pair["is_contradiction"])

        if is_con:
            qa_keys, qb_keys = _SHOP_40_QUOTES[pair["pair_id"]]
            exp = ExpectedContradiction(
                id=pair["pair_id"],
                page_a=pair["doc_a"]["doc_id"],
                page_b=pair["doc_b"]["doc_id"],
                quote_any_a=qa_keys,
                quote_any_b=qb_keys,
            )
            matched, _missed, extra_fps = match_findings_to_expected(active_findings, [exp])
            outcome = "TP" if matched else "FN"
            fp_count = len(extra_fps)
        else:
            fp_count = len(active_findings)
            outcome = "FP" if fp_count > 0 else "TN"

        return {
            "pair_id": pair["pair_id"],
            "is_contradiction": is_con,
            "outcome": outcome,
            "active_conflicts": len(active_findings),
            "false_alarms": fp_count,
            "stale_superseded": rep.summary_counts["STALE_SUPERSEDED"],
            "scope_splits": rep.summary_counts["SCOPE_SPLIT"],
            "not_sorted": rep.summary_counts.get("NOT_SORTED", 0),
            "wrong_quotes": rep.dropped_wrong_quotes,
            "wrong_quote_details": wrong_q,
        }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        rows = list(pool.map(_one, pairs))

    tp = sum(1 for r in rows if r["outcome"] == "TP")
    fn = sum(1 for r in rows if r["outcome"] == "FN")
    fp = sum(r["false_alarms"] for r in rows)
    wq = sum(r["wrong_quotes"] for r in rows)
    ns = sum(r["not_sorted"] for r in rows)
    return {
        "found": tp,
        "expected": tp + fn,
        "missed": fn,
        "false_alarms": fp,
        "clean_total": sum(1 for r in rows if not r["is_contradiction"]),
        "wrong_quotes": wq,
        "not_sorted": ns,
        "missed_ids": [r["pair_id"] for r in rows if r["outcome"] == "FN"],
        "false_alarm_ids": [r["pair_id"] for r in rows if r["false_alarms"] > 0],
        "per_pair": rows,
    }


def _eval_whole_shops_run(
    shop_items: list[tuple[str, str, list[SourceDocument], list[ExpectedContradiction]]],
    cfg: LLMAuditConfig,
    max_workers: int = 3,
) -> dict[str, Any]:
    def _one(item: tuple[str, str, list[SourceDocument], list[ExpectedContradiction]]) -> dict[str, Any]:
        shop_id, shop_name, docs, expected_list = item
        wrong_q: list[dict[str, Any]] = []
        rep = audit_corpus_llm(docs, corpus_name=shop_name, config=cfg, wrong_quotes_out=wrong_q)
        active_findings = [f for f in rep.findings if f.finding_type == "ACTIVE_CONFLICT"]
        matched_ids, missed_ids, fp_findings = match_findings_to_expected(active_findings, expected_list)

        return {
            "shop_id": shop_id,
            "num_pages": len(docs),
            "expected": len(expected_list),
            "found": len(matched_ids),
            "missed": len(missed_ids),
            "false_alarms": len(fp_findings),
            "wrong_quotes": rep.dropped_wrong_quotes,
            "not_sorted": rep.summary_counts.get("NOT_SORTED", 0),
            "stale_superseded": rep.summary_counts["STALE_SUPERSEDED"],
            "scope_splits": rep.summary_counts["SCOPE_SPLIT"],
            "found_ids": matched_ids,
            "missed_ids": missed_ids,
            "false_alarm_pairs": [[f.doc_a_id, f.doc_b_id] for f in fp_findings],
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
        "not_sorted": sum(s["not_sorted"] for s in per_shop),
        "per_shop": per_shop,
    }


def main() -> None:
    cfg = load_llm_audit_config()
    print(f"Using model={cfg.model} (provider={cfg.provider})")

    shop_40_pairs = json.loads(SHOP_40_PATH.read_text(encoding="utf-8"))["pairs"]

    whole_5_raw = json.loads(WHOLE_5_PATH.read_text(encoding="utf-8"))["shops"]
    whole_5_items: list[tuple[str, str, list[SourceDocument], list[ExpectedContradiction]]] = []
    for s in whole_5_raw:
        docs = [
            SourceDocument(doc_id=p["doc_id"], title=p["title"], content=p["content"])
            for p in s["pages"]
        ]
        exp_list: list[ExpectedContradiction] = []
        for e in s["expected_contradictions"]:
            pa, pb = e["pair"][0], e["pair"][1]
            qa_keys, qb_keys = _WHOLE_5_QUOTES[(s["shop_id"], pa, pb)]
            exp_list.append(
                ExpectedContradiction(
                    id=f"{s['shop_id']}:{pa}_vs_{pb}",
                    page_a=pa,
                    page_b=pb,
                    quote_any_a=qa_keys,
                    quote_any_b=qb_keys,
                )
            )
        whole_5_items.append((s["shop_id"], s["shop_name"], docs, exp_list))

    fresh_raw = json.loads(FRESH_GT_PATH.read_text(encoding="utf-8"))["shops"]
    fresh_items: list[tuple[str, str, list[SourceDocument], list[ExpectedContradiction]]] = []
    for s in fresh_raw:
        docs = load_raw_pages_for_llm(Path(s["dir"]))
        exp_list = [
            ExpectedContradiction(
                id=e["id"],
                page_a=e["page_a"],
                page_b=e["page_b"],
                quote_any_a=tuple(e["quote_any_a"]),
                quote_any_b=tuple(e["quote_any_b"]),
            )
            for e in s["expected_contradictions"]
        ]
        fresh_items.append((s["shop_id"], s["shop_id"], docs, exp_list))

    out: dict[str, Any] = {
        "model": cfg.model,
        "provider": cfg.provider,
        "num_runs": 3,
        "quote_aware_matching": True,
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
            f"wrong_quotes={r40['wrong_quotes']}, not_sorted={r40['not_sorted']}, "
            f"false_alarms={r40['false_alarms']} | missed={r40['missed_ids']} | FP={r40['false_alarm_ids']}"
        )

        r5 = _eval_whole_shops_run(whole_5_items, cfg)
        r5["run"] = run_idx
        out["datasets"]["audit_whole_shops_5"].append(r5)
        print(
            f"  audit_whole_shops_5: found={r5['found']}/{r5['expected']}, "
            f"wrong_quotes={r5['wrong_quotes']}, not_sorted={r5['not_sorted']}, "
            f"false_alarms={r5['false_alarms']}"
        )
        for s in r5["per_shop"]:
            print(
                f"    - {s['shop_id']}: found={s['found']}/{s['expected']}, "
                f"wrong_quotes={s['wrong_quotes']}, FP={s['false_alarms']}"
                + (f" missed={s['missed_ids']}" if s["missed_ids"] else "")
                + (f" fp_pairs={s['false_alarm_pairs']}" if s["false_alarm_pairs"] else "")
            )

        rf = _eval_whole_shops_run(fresh_items, cfg)
        rf["run"] = run_idx
        out["datasets"]["fresh_shops"].append(rf)
        print(
            f"  fresh_shops:         found={rf['found']}/{rf['expected']}, "
            f"wrong_quotes={rf['wrong_quotes']}, not_sorted={rf['not_sorted']}, "
            f"false_alarms={rf['false_alarms']}"
        )
        for s in rf["per_shop"]:
            print(
                f"    - {s['shop_id']}: found={s['found']}/{s['expected']}, "
                f"wrong_quotes={s['wrong_quotes']}, FP={s['false_alarms']}"
                + (f" missed={s['missed_ids']}" if s["missed_ids"] else "")
                + (f" fp_pairs={s['false_alarm_pairs']}" if s["false_alarm_pairs"] else "")
            )

        print(f"  Run {run_idx} elapsed: {time.perf_counter() - t0:.1f}s")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved full 3x LLM evaluation -> {OUT_JSON}")


if __name__ == "__main__":
    main()
