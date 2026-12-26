"""Build the blind 150-item Human Audit Pack CSV for RealConflict-v1.4 (Phase 3).

Includes EVERY ACTIVE_CONFLICT item (84 total) plus a stratified sample of 66 items
across NONE (including pure-editorial IETF errata), SUPERSEDED, SCOPE_DISJOINT, and
UNANSWERABLE. Gold labels are strictly hidden and annotator columns are left blank
for two independent human annotators.

Usage:
    python -m benchmarks.realconflict.build_human_audit_v14
    python benchmarks/realconflict/compute_iaa.py \
        data/benchmarks/realconflict_1000/human_audit_sample_v14.csv \
        data/benchmarks/realconflict_1000/v14_full.jsonl
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

V14_PATH = Path("data/benchmarks/realconflict_1000/v14_full.jsonl")
OUT_CSV = Path("data/benchmarks/realconflict_1000/human_audit_sample_v14.csv")


def main() -> None:
    items: list[dict[str, Any]] = [
        json.loads(line)
        for line in V14_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rng = random.Random(2026)

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_class[it["conflict_type"]].append(it)

    selected: list[dict[str, Any]] = []
    # 1. Include EVERY ACTIVE_CONFLICT item (84/84)
    selected.extend(by_class["ACTIVE_CONFLICT"])

    # 2. Stratified sample of 66 items across the remaining 4 classes (total = 150)
    # For NONE, include 10 IETF editorial-erratum pairs + 8 other NONE items across domains
    none_ed = [x for x in by_class["NONE"] if x.get("metadata", {}).get("none_subtype") == "ietf_editorial_erratum"]
    none_other = [x for x in by_class["NONE"] if x.get("metadata", {}).get("none_subtype") != "ietf_editorial_erratum"]
    rng.shuffle(none_ed)
    rng.shuffle(none_other)
    selected.extend(none_ed[:10])
    selected.extend(none_other[:8])

    for ct, quota in (("SUPERSEDED", 16), ("SCOPE_DISJOINT", 16), ("UNANSWERABLE", 16)):
        pool = list(by_class[ct])
        rng.shuffle(pool)
        # Stratify roughly across domains
        by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for x in pool:
            by_dom[x["domain"]].append(x)
        picked: list[dict[str, Any]] = []
        doms = sorted(by_dom.keys())
        while len(picked) < quota and any(by_dom[d] for d in doms):
            for d in doms:
                if by_dom[d] and len(picked) < quota:
                    picked.append(by_dom[d].pop())
        selected.extend(picked)

    assert len(selected) == 150, f"Expected 150 items, got {len(selected)}"
    assert len({x["query_id"] for x in selected}) == 150, "Duplicate query_id in audit sample"

    # Shuffle row order so annotators cannot infer labels from position
    rng.shuffle(selected)

    fieldnames = [
        "query_id",
        "domain",
        "query",
        "passage_1_date",
        "passage_1_header_free",
        "passage_2_date",
        "passage_2_header_free",
        "annotator_1_conflict_type",
        "annotator_2_conflict_type",
        "adjudicated_conflict_type",
        "annotator_notes",
    ]

    with OUT_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for it in selected:
            p0 = it["passages"][0]
            p1 = it["passages"][1]
            writer.writerow(
                {
                    "query_id": it["query_id"],
                    "domain": it["domain"],
                    "query": it["query"],
                    "passage_1_date": (p0.get("provenance") or {}).get("publication_date") or "",
                    "passage_1_header_free": p0["header_free_text"],
                    "passage_2_date": (p1.get("provenance") or {}).get("publication_date") or "",
                    "passage_2_header_free": p1["header_free_text"],
                    "annotator_1_conflict_type": "",
                    "annotator_2_conflict_type": "",
                    "adjudicated_conflict_type": "",
                    "annotator_notes": "",
                }
            )

    print(f"Wrote blind human audit pack -> {OUT_CSV} (n={len(selected)})")
    print("Hidden class counts:", dict(Counter(x["conflict_type"] for x in selected)))
    print("Domain counts      :", dict(Counter(x["domain"] for x in selected)))
    print("Verify gold columns strictly absent:", "conflict_type" not in fieldnames and "gold_action" not in fieldnames)


if __name__ == "__main__":
    main()
