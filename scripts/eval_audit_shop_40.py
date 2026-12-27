"""Evaluate `decorag audit` on the untouched 40-pair shop contradiction benchmark.

Measures both:
  1. Plain-install lightweight mode (`LocalHashEmbedder`, min_cosine=0.25, no NLI)
  2. Neural mode (`BAAI/bge-small-en-v1.5` + `cross-encoder/nli-distilroberta-base`, min_cosine=0.74)

Saves exact per-pair results and aggregate TP / FN / FP / TN metrics to
`results/audit_shop_40_eval.json`, plus a sample shop-owner summary report on
the three requested benchmark cases (30 vs 60 day returns, 2-year vs lifetime
warranty, EU vs US rules).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from decorag.audit import audit_corpus, extract_audit_metadata, render_audit_summary
from decorag.providers.embeddings import LocalHashEmbedder, SentenceTransformersEmbedder
from decorag.providers.neural import NeuralNLIRebuttalDetector
from decorag.schemas import SourceDocument

BENCHMARK_PATH = Path("data/benchmarks/audit_shop_40.json")
OUT_JSON = Path("results/audit_shop_40_eval.json")
SAMPLE_SUMMARY_MD = Path("results/audit_shop_sample_summary.md")


def _to_source_doc(raw: dict[str, str]) -> tuple[SourceDocument, bool]:
    meta, has_real_date = extract_audit_metadata(raw["title"], raw["content"], doc_id=raw["doc_id"])
    return (
        SourceDocument(
            doc_id=raw["doc_id"],
            title=raw["title"],
            content=meta.cleaned_content,
            authority=meta.authority,
            status=meta.status,
            effective_date=meta.effective_date,
            scope=meta.scope,
        ),
        has_real_date,
    )


def _eval_mode(
    pairs: list[dict[str, Any]],
    *,
    mode_name: str,
    embedder: Any,
    neural_nli: Any,
    min_cosine: float,
) -> dict[str, Any]:
    tp = 0
    fn = 0
    fp = 0
    tn = 0
    per_pair: list[dict[str, Any]] = []

    for pair in pairs:
        doc_a, real_a = _to_source_doc(pair["doc_a"])
        doc_b, real_b = _to_source_doc(pair["doc_b"])
        docs = [doc_a, doc_b]
        real_date_ids = {d.doc_id for d, r in ((doc_a, real_a), (doc_b, real_b)) if r}
        report = audit_corpus(
            documents=docs,
            embedder=embedder,
            corpus_name=pair["pair_id"],
            neural_nli=neural_nli,
            min_cosine=min_cosine,
            rebuttal_threshold=0.55,
            shop_rules=True,
            explicit_date_doc_ids=real_date_ids,
        )
        n_active = report.summary_counts["ACTIVE_CONFLICT"]
        n_stale = report.summary_counts["STALE_SUPERSEDED"]
        n_scope = report.summary_counts["SCOPE_SPLIT"]
        flagged_contradiction = n_active > 0
        flagged_any_issue = (n_active + n_stale) > 0

        is_con = bool(pair["is_contradiction"])
        if is_con and flagged_contradiction:
            outcome = "TP"
            tp += 1
        elif is_con and not flagged_contradiction:
            outcome = "FN"
            fn += 1
        elif not is_con and flagged_contradiction:
            outcome = "FP"
            fp += 1
        else:
            outcome = "TN"
            tn += 1

        top_finding = report.findings[0] if report.findings else None
        per_pair.append(
            {
                "pair_id": pair["pair_id"],
                "category": pair["category"],
                "is_contradiction": is_con,
                "outcome": outcome,
                "active_conflicts": n_active,
                "stale_superseded": n_stale,
                "scope_splits": n_scope,
                "flagged_any_issue": flagged_any_issue,
                "candidate_pairs_checked": report.candidate_pairs_checked,
                "top_finding_type": top_finding.finding_type if top_finding else None,
                "top_confidence": top_finding.confidence if top_finding else 0.0,
                "top_reason": top_finding.reason if top_finding else "",
            }
        )

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    # Also track counts if STALE_SUPERSEDED is counted alongside ACTIVE_CONFLICT
    tp_any = sum(1 for r in per_pair if r["is_contradiction"] and r["flagged_any_issue"])
    fp_any = sum(1 for r in per_pair if (not r["is_contradiction"]) and r["flagged_any_issue"])

    return {
        "mode": mode_name,
        "min_cosine": min_cosine,
        "total_contradictions": tp + fn,
        "total_clean": fp + tn,
        "found_active_conflicts": tp,
        "missed_contradictions": fn,
        "false_alarms_active_conflict": fp,
        "clean_correct": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "found_if_counting_stale": tp_any,
        "false_alarms_if_counting_stale": fp_any,
        "clean_classified_as_scope_split": sum(
            1 for r in per_pair if (not r["is_contradiction"]) and r["scope_splits"] > 0
        ),
        "clean_classified_as_stale": sum(
            1 for r in per_pair if (not r["is_contradiction"]) and r["stale_superseded"] > 0
        ),
        "missed_ids": [r["pair_id"] for r in per_pair if r["outcome"] == "FN"],
        "false_alarm_ids": [r["pair_id"] for r in per_pair if r["outcome"] == "FP"],
        "per_pair": per_pair,
    }


def main() -> None:
    data = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    pairs = data["pairs"]
    assert sum(1 for p in pairs if p["is_contradiction"]) == 20
    assert sum(1 for p in pairs if not p["is_contradiction"]) == 20

    results: dict[str, Any] = {
        "benchmark": data["benchmark"],
        "version": data["version"],
        "total_pairs": len(pairs),
        "modes": {},
    }

    # 1. Plain-install lightweight mode
    light_res = _eval_mode(
        pairs,
        mode_name="lightweight_plain_install",
        embedder=LocalHashEmbedder(dim=384),
        neural_nli=None,
        min_cosine=0.25,
    )
    results["modes"]["lightweight_plain_install"] = light_res

    # 2. Neural mode (BGE-small + DistilRoBERTa-NLI)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    embedder_neural = SentenceTransformersEmbedder("BAAI/bge-small-en-v1.5")
    nli_neural = NeuralNLIRebuttalDetector("cross-encoder/nli-distilroberta-base")
    neural_res = _eval_mode(
        pairs,
        mode_name="neural_default",
        embedder=embedder_neural,
        neural_nli=nli_neural,
        min_cosine=0.74,
    )
    results["modes"]["neural_default"] = neural_res

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Generate a sample shop-owner summary on the 3 specifically requested cases + 1 archived page
    by_id = {p["pair_id"]: p for p in pairs}
    sample_docs = []
    sample_real_dates: set[str] = set()
    for pid in ("shop_con_01", "shop_con_02", "shop_clean_01", "shop_clean_16"):
        da, ra = _to_source_doc(by_id[pid]["doc_a"])
        db, rb = _to_source_doc(by_id[pid]["doc_b"])
        sample_docs.extend([da, db])
        if ra:
            sample_real_dates.add(da.doc_id)
        if rb:
            sample_real_dates.add(db.doc_id)
    sample_report = audit_corpus(
        documents=sample_docs,
        embedder=embedder_neural,
        corpus_name="Northwind Outdoor Shop",
        neural_nli=nli_neural,
        min_cosine=0.74,
        rebuttal_threshold=0.55,
        shop_rules=True,
        explicit_date_doc_ids=sample_real_dates,
    )
    SAMPLE_SUMMARY_MD.write_text(render_audit_summary(sample_report), encoding="utf-8")

    for mode_key, m in results["modes"].items():
        print(f"\n=== {mode_key} (min_cosine={m['min_cosine']}) ===")
        print(
            f"Found contradictions: {m['found_active_conflicts']}/20 "
            f"(missed: {m['missed_contradictions']}/20) | "
            f"False alarms: {m['false_alarms_active_conflict']}/20 | "
            f"P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}"
        )
        print(f"Missed IDs: {m['missed_ids']}")
        print(f"False alarm IDs: {m['false_alarm_ids']}")
        print(
            f"Clean pairs marked SCOPE_SPLIT (info): {m['clean_classified_as_scope_split']} | "
            f"STALE_SUPERSEDED: {m['clean_classified_as_stale']}"
        )
        for pid in ("shop_con_01", "shop_con_02", "shop_clean_01", "shop_clean_02"):
            row = next(r for r in m["per_pair"] if r["pair_id"] == pid)
            print(
                f"  {pid} ({row['category']}): outcome={row['outcome']} "
                f"type={row['top_finding_type']} conf={row['top_confidence']} reason={row['top_reason']}"
            )

    print(f"\nSaved JSON -> {OUT_JSON}")
    print(f"Saved sample shop-owner summary -> {SAMPLE_SUMMARY_MD}")


if __name__ == "__main__":
    main()
