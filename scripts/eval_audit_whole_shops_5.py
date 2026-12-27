"""Evaluate `decorag audit` across 5 complete whole shops (~10 pages each).

Audits each shop as a single multi-page corpus (all-vs-all cross-page check) in both:
  1. Plain-install lightweight mode (`LocalHashEmbedder`, min_cosine=0.25, no NLI)
  2. Neural mode (`BAAI/bge-small-en-v1.5` + `cross-encoder/nli-distilroberta-base`, min_cosine=0.74)

Saves exact per-shop found contradictions and false alarms to
`results/audit_whole_shops_5_eval.json`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from decorag.audit import audit_corpus, extract_audit_metadata
from decorag.providers.embeddings import LocalHashEmbedder, SentenceTransformersEmbedder
from decorag.providers.neural import NeuralNLIRebuttalDetector
from decorag.schemas import SourceDocument

BENCHMARK_PATH = Path("data/benchmarks/audit_whole_shops_5.json")
OUT_JSON = Path("results/audit_whole_shops_5_eval.json")


def _canon_pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _eval_shops(
    shops: list[dict[str, Any]],
    *,
    mode_name: str,
    embedder: Any,
    neural_nli: Any,
    min_cosine: float,
) -> dict[str, Any]:
    per_shop: list[dict[str, Any]] = []
    tot_expected = 0
    tot_found = 0
    tot_false_alarms = 0

    for shop in shops:
        docs: list[SourceDocument] = []
        real_date_ids: set[str] = set()
        for page in shop["pages"]:
            meta, has_real_date = extract_audit_metadata(
                page["title"], page["content"], doc_id=page["doc_id"]
            )
            if has_real_date:
                real_date_ids.add(page["doc_id"])
            docs.append(
                SourceDocument(
                    doc_id=page["doc_id"],
                    title=page["title"],
                    content=meta.cleaned_content,
                    authority=meta.authority,
                    status=meta.status,
                    effective_date=meta.effective_date,
                    scope=meta.scope,
                )
            )

        report = audit_corpus(
            documents=docs,
            embedder=embedder,
            corpus_name=shop["shop_name"],
            neural_nli=neural_nli,
            min_cosine=min_cosine,
            rebuttal_threshold=0.55,
            shop_rules=True,
            explicit_date_doc_ids=real_date_ids,
        )

        expected_pairs = {_canon_pair(e["pair"][0], e["pair"][1]) for e in shop["expected_contradictions"]}
        active_findings = [f for f in report.findings if f.finding_type == "ACTIVE_CONFLICT"]
        found_pairs = {_canon_pair(f.doc_a_id, f.doc_b_id) for f in active_findings}

        tp_pairs = sorted(expected_pairs & found_pairs)
        missed_pairs = sorted(expected_pairs - found_pairs)
        fp_pairs = sorted(found_pairs - expected_pairs)

        tot_expected += len(expected_pairs)
        tot_found += len(tp_pairs)
        tot_false_alarms += len(fp_pairs)

        per_shop.append(
            {
                "shop_id": shop["shop_id"],
                "shop_name": shop["shop_name"],
                "num_pages": len(docs),
                "expected_contradictions": len(expected_pairs),
                "found_contradictions": len(tp_pairs),
                "missed_contradictions": len(missed_pairs),
                "false_alarms": len(fp_pairs),
                "stale_superseded_count": report.summary_counts["STALE_SUPERSEDED"],
                "scope_split_count": report.summary_counts["SCOPE_SPLIT"],
                "found_pairs": [list(p) for p in tp_pairs],
                "missed_pairs": [list(p) for p in missed_pairs],
                "false_alarm_pairs": [list(p) for p in fp_pairs],
                "all_findings": [
                    {
                        "type": f.finding_type,
                        "pair": [f.doc_a_id, f.doc_b_id],
                        "confidence": f.confidence,
                        "reason": f.reason,
                    }
                    for f in report.findings
                ],
            }
        )

    precision = tot_found / (tot_found + tot_false_alarms) if (tot_found + tot_false_alarms) else 1.0
    recall = tot_found / tot_expected if tot_expected else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "mode": mode_name,
        "min_cosine": min_cosine,
        "total_shops": len(shops),
        "total_pages": sum(s["num_pages"] for s in per_shop),
        "total_expected_contradictions": tot_expected,
        "total_found_contradictions": tot_found,
        "total_missed_contradictions": tot_expected - tot_found,
        "total_false_alarms": tot_false_alarms,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "per_shop": per_shop,
    }


def main() -> None:
    data = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    shops = data["shops"]
    assert len(shops) == 5

    results: dict[str, Any] = {
        "benchmark": data["benchmark"],
        "version": data["version"],
        "modes": {},
    }

    light_res = _eval_shops(
        shops,
        mode_name="lightweight_plain_install",
        embedder=LocalHashEmbedder(dim=384),
        neural_nli=None,
        min_cosine=0.25,
    )
    results["modes"]["lightweight_plain_install"] = light_res

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    embedder_neural = SentenceTransformersEmbedder("BAAI/bge-small-en-v1.5")
    nli_neural = NeuralNLIRebuttalDetector("cross-encoder/nli-distilroberta-base")
    neural_res = _eval_shops(
        shops,
        mode_name="neural_default",
        embedder=embedder_neural,
        neural_nli=nli_neural,
        min_cosine=0.74,
    )
    results["modes"]["neural_default"] = neural_res

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    for key, m in results["modes"].items():
        print(f"\n=== {key} (min_cosine={m['min_cosine']}) ===")
        print(
            f"Total: {m['total_found_contradictions']}/{m['total_expected_contradictions']} found, "
            f"{m['total_false_alarms']} false alarms | P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}"
        )
        for s in m["per_shop"]:
            print(
                f"  - {s['shop_id']} ({s['num_pages']} pages): "
                f"found={s['found_contradictions']}/{s['expected_contradictions']}, "
                f"false_alarms={s['false_alarms']}, "
                f"stale={s['stale_superseded_count']}, scope={s['scope_split_count']}"
                + (f" | missed={s['missed_pairs']}" if s["missed_pairs"] else "")
                + (f" | FP={s['false_alarm_pairs']}" if s["false_alarm_pairs"] else "")
            )
    print(f"\nSaved JSON -> {OUT_JSON}")


if __name__ == "__main__":
    main()
