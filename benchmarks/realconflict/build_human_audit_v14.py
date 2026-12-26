"""Build the TRULY BLIND 150-item Human Audit Pack CSV for RealConflict-v1.4.1.

Blinding & Date Policy:
  - Uses opaque randomized IDs (`AUDIT_001` .. `AUDIT_150`) shuffled with a fresh
    cryptographic random seed (`secrets.randbits(32)`) by default so the public
    script CANNOT recreate the answer key.
  - Includes real `passage_1_date` and `passage_2_date` for all non-Wikipedia
    domains so human annotators can judge `SUPERSEDED` rows accurately.
  - Omits dates (`""`) on `wikipedia_matched` rows where dates hint at the label.
  - Omits ALL gold columns and `v12_*` IDs from the CSV; stores the private
    `audit_id -> (query_id, gold_conflict_type)` key strictly in gitignored
    `.local_private/human_audit_v14_key.json`.
  - Operational note: send annotators ONLY the CSV file, not the repository link.

Includes EVERY audited ACTIVE_CONFLICT item (65/65 in v1.4.1) plus a stratified
sample of 85 items across NONE (13 IETF editorial + 12 other), SUPERSEDED (20),
SCOPE_DISJOINT (20), and UNANSWERABLE (20) for 150 items total.

Usage:
    python -m benchmarks.realconflict.build_human_audit_v14
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import secrets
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
    seed: int | None = None,
) -> dict[str, Any]:
    items: list[dict[str, Any]] = [
        json.loads(line)
        for line in src_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    used_seed = secrets.randbits(32) if seed is None else seed
    rng = random.Random(used_seed)

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_class[it["conflict_type"]].append(it)

    selected: list[dict[str, Any]] = []
    # 1. Include EVERY ACTIVE_CONFLICT item (65/65)
    selected.extend(by_class["ACTIVE_CONFLICT"])

    # 2. Stratified sample across the remaining 4 classes to reach 150 items total
    remaining = 150 - len(selected)
    none_quota = remaining - 60  # 20 SUPERSEDED + 20 SCOPE_DISJOINT + 20 UNANSWERABLE
    ed_quota = (none_quota + 1) // 2
    other_quota = none_quota - ed_quota

    none_ed = [x for x in by_class["NONE"] if x.get("metadata", {}).get("none_subtype") == "ietf_editorial_erratum"]
    none_other = [x for x in by_class["NONE"] if x.get("metadata", {}).get("none_subtype") != "ietf_editorial_erratum"]
    rng.shuffle(none_ed)
    rng.shuffle(none_other)
    selected.extend(none_ed[:ed_quota])
    selected.extend(none_other[:other_quota])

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

    # Shuffle row order using non-public random seed
    rng.shuffle(selected)

    fieldnames = [
        "audit_id",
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
            # Show real dates on all non-Wikipedia domains (needed to judge SUPERSEDED);
            # hide dates on Wikipedia rows where dates hint at the label.
            hide_dates = it["domain"] == "wikipedia_matched"
            d1 = "" if hide_dates else ((p0.get("provenance") or {}).get("publication_date") or "")
            d2 = "" if hide_dates else ((p1.get("provenance") or {}).get("publication_date") or "")
            writer.writerow(
                {
                    "audit_id": audit_id,
                    "domain": it["domain"],
                    "query": it["query"],
                    "passage_1_date": d1,
                    "passage_1_header_free": p0["header_free_text"],
                    "passage_2_date": d2,
                    "passage_2_header_free": p1["header_free_text"],
                    "annotator_1_conflict_type": "",
                    "annotator_2_conflict_type": "",
                    "adjudicated_conflict_type": "",
                    "annotator_notes": "",
                }
            )

    private_key_path.parent.mkdir(parents=True, exist_ok=True)
    private_key_path.write_text(json.dumps(key_map, indent=2), encoding="utf-8")

    # Verify zero ID/gold leaks and zero Wikipedia dates in exported CSV
    raw_csv = out_csv.read_text(encoding="utf-8")
    for forbidden in ("v12_act", "v12_sup", "v12_scope", "v12_none", "v12_unans", "v14_ietf_ed"):
        assert forbidden not in raw_csv, f"Blinding leak detected in CSV: {forbidden}"
    with out_csv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["domain"] == "wikipedia_matched":
                assert row["passage_1_date"] == "" and row["passage_2_date"] == "", "Wikipedia date leak!"

    return {
        "n_rows": len(selected),
        "csv_path": str(out_csv),
        "private_key_path": str(private_key_path),
        "hidden_class_counts": dict(sorted(Counter(x["conflict_type"] for x in selected).items())),
        "domain_counts": dict(sorted(Counter(x["domain"] for x in selected).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build truly blind 150-item Human Audit CSV.")
    parser.add_argument("--seed", type=int, default=None, help="Optional explicit seed (default: cryptographic random)")
    args = parser.parse_args()
    summary = build_blind_sheet(seed=args.seed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
