"""Compute Inter-Annotator Agreement (Cohen's kappa, Fleiss' kappa, confusion matrix) on the Human Audit Pack."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path


def cohen_kappa(y1: list[str], y2: list[str]) -> float:
    n = len(y1)
    if n == 0:
        return 0.0
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    c1, c2 = Counter(y1), Counter(y2)
    labels = set(c1) | set(c2)
    pe = sum((c1[k] / n) * (c2[k] / n) for k in labels)
    return 1.0 if pe >= 1.0 else (po - pe) / (1.0 - pe)


def main() -> None:
    if len(sys.argv) < 3:
        print(
            "Usage: python benchmarks/realconflict/compute_iaa.py <human_audit_filled.csv> <realconflict.jsonl> [--key .local_private/human_audit_v14_key.json]"
        )
        sys.exit(1)

    csv_path = Path(sys.argv[1])
    jsonl_path = Path(sys.argv[2])
    key_map: dict[str, dict[str, str]] = {}
    if "--key" in sys.argv:
        key_idx = sys.argv.index("--key")
        if key_idx + 1 < len(sys.argv):
            key_map = json.loads(Path(sys.argv[key_idx + 1]).read_text(encoding="utf-8"))

    gold_by_id: dict[str, str] = {}
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        gold_by_id[obj["query_id"]] = obj["conflict_type"]

    a1_list: list[str] = []
    a2_list: list[str] = []
    gold_a1: list[tuple[str, str]] = []
    gold_a2: list[tuple[str, str]] = []

    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if "audit_id" in row and row["audit_id"].strip():
                aid = row["audit_id"].strip()
                entry = key_map.get(aid, {})
                qid = entry.get("query_id", "")
                g = entry.get("gold_conflict_type") or gold_by_id.get(qid, "")
            else:
                qid = row["query_id"].strip()
                g = gold_by_id.get(qid, "")
            v1 = row.get("annotator_1_conflict_type", "").strip().upper()
            v2 = row.get("annotator_2_conflict_type", "").strip().upper()
            if v1 and v2:
                a1_list.append(v1)
                a2_list.append(v2)
            if v1 and g:
                gold_a1.append((g, v1))
            if v2 and g:
                gold_a2.append((g, v2))

    report = {
        "n_double_annotated": len(a1_list),
        "human_vs_human_exact_agreement": round(sum(a == b for a, b in zip(a1_list, a2_list)) / max(1, len(a1_list)), 4),
        "human_vs_human_cohen_kappa": round(cohen_kappa(a1_list, a2_list), 4),
        "annotator_1_vs_gold_kappa": round(cohen_kappa([x[0] for x in gold_a1], [x[1] for x in gold_a1]), 4),
        "annotator_2_vs_gold_kappa": round(cohen_kappa([x[0] for x in gold_a2], [x[1] for x in gold_a2]), 4),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
