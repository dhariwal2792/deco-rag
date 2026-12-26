"""Build the TRULY BLIND 150-item Human Audit Pack CSV for RealConflict-v1.4.1 (Step 4).

Fixes both blinding leaks from the initial sheet:
  - Uses opaque random IDs (`AUDIT_001` .. `AUDIT_150`) instead of `v12_act_*` / `v12_sup_*`.
  - Omits ALL date columns (`passage_1_date`, `passage_2_date`) and ALL gold columns.
  - Saves the private `audit_id -> (query_id, gold_conflict_type)` key strictly to
    `.local_private/human_audit_v14_key.json` (gitignored, never pushed to GitHub).

Includes EVERY audited ACTIVE_CONFLICT item (66/66 in v1.4.1) plus a stratified sample
of 84 items across NONE (12 IETF editorial errata + 12 other NONE), SUPERSEDED (20),
SCOPE_DISJOINT (20), and UNANSWERABLE (20) for 150 items total.

Usage:
    python -m benchmarks.realconflict.build_human_audit_v14
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SRC_JSONL = Path("data/benchmarks/realconflict_1000/v14_1_full.jsonl")
OUT_CSV = Path("data/benchmarks/realconflict_1000/human_audit_sample_v14.csv")
PRIVATE_KEY = Path(".local_private/human_audit_v14_key.json")


def build_blind_sheet(
    src_jsonl: Path = SRC_JSONL,
    out_csv: Path = OUT_CSV,
    private_key_path: Path = PRIVATE_KEY,
    seed: int = 202604,
) -> dict[str, Any]:
    items: list[dict[str, Any]] = [
        json.loads(line)
        for line in src_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rng = random.Random(seed)

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_class[it["conflict_type"]].append(it)

    selected: list[dict[str, Any]] = []
    # 1. Include EVERY ACTIVE_CONFLICT item (66/66)
    selected.extend(by_class["ACTIVE_CONFLICT"])

    # 2. Stratified sample of 84 items across the remaining 4 classes (total = 150)
    none_ed = [x for x in by_class["NONE"] if x.get("metadata", {}).get("none_subtype") == "ietf_editorial_erratum"]
    none_other = [x for x in by_class["NONE"] if x.get("metadata", {}).get("none_subtype") != "ietf_editorial_erratum"]
    rng.shuffle(none_ed)
    rng.shuffle(none_other)
    selected.extend(none_ed[:12])
    selected.extend(none_other[:12])

    for ct, quota in (("SUPERSEDED", 20), ("SCOPE_DISJOINT", 20), ("UNANSWERABLE", 20)):
        pool = list(by_class[ct])
        rng.shuffle(pool)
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
        "audit_id",
        "domain",
        "query",
        "passage_1_header_free",
        "passage_2_header_free",
        "annotator_1_conflict_type",
        "annotator_2_conflict_type",
        "adjudicated_conflict_type",
        "annotator_notes",
    ]

    key_map: dict[str, dict[str, str]] = {}
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for idx, it in enumerate(selected, start=1):
            audit_id = f"AUDIT_{idx:03d}"
            key_map[audit_id] = {
                "query_id": it["query_id"],
                "domain": it["domain"],
                "gold_conflict_type": it["conflict_type"],
            }
            p0 = it["passages"][0]
            p1 = it["passages"][1]
            writer.writerow(
                {
                    "audit_id": audit_id,
                    "domain": it["domain"],
                    "query": it["query"],
                    "passage_1_header_free": p0["header_free_text"],
                    "passage_2_header_free": p1["header_free_text"],
                    "annotator_1_conflict_type": "",
                    "annotator_2_conflict_type": "",
                    "adjudicated_conflict_type": "",
                    "annotator_notes": "",
                }
            )

    private_key_path.parent.mkdir(parents=True, exist_ok=True)
    private_key_path.write_text(json.dumps(key_map, indent=2), encoding="utf-8")

    # Verify zero blinding leaks in the exported CSV
    raw_csv = out_csv.read_text(encoding="utf-8")
    for forbidden in ("v12_act", "v12_sup", "v12_scope", "v12_none", "v12_unans", "v14_ietf_ed", "passage_1_date", "passage_2_date"):
        assert forbidden not in raw_csv, f"Blinding leak detected in CSV: {forbidden}"

    return {
        "n_rows": len(selected),
        "csv_path": str(out_csv),
        "private_key_path": str(private_key_path),
        "hidden_class_counts": dict(sorted(Counter(x["conflict_type"] for x in selected).items())),
        "domain_counts": dict(sorted(Counter(x["domain"] for x in selected).items())),
    }


def main() -> None:
    summary = build_blind_sheet()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
