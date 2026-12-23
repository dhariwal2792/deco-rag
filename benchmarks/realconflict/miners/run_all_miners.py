"""Run all 6 deterministic real-world corpus miners and merge verified candidate cases."""

from __future__ import annotations

import json
from collections import Counter

from benchmarks.realconflict.miners.common import CAND_DIR
from benchmarks.realconflict.miners.mine_gitlab_handbook import mine_gitlab_handbook
from benchmarks.realconflict.miners.mine_ietf_rfcs import mine_ietf_rfcs
from benchmarks.realconflict.miners.mine_kubernetes import mine_kubernetes
from benchmarks.realconflict.miners.mine_legal_privacy import mine_legal_privacy
from benchmarks.realconflict.miners.mine_python_peps import mine_python_peps
from benchmarks.realconflict.miners.mine_wikipedia_matched import mine_wikipedia_matched
from benchmarks.realconflict.schema import audit_header_leakage


def main() -> None:
    all_cases: list[dict] = []
    for fn in (
        mine_ietf_rfcs,
        mine_python_peps,
        mine_kubernetes,
        mine_gitlab_handbook,
        mine_legal_privacy,
        mine_wikipedia_matched,
    ):
        all_cases.extend(fn())

    # Strict global audit: 0 header leaks across EVERY single header_free_text passage
    leak_count = 0
    for c in all_cases:
        for p in c["passages"]:
            if audit_header_leakage(p["header_free_text"]):
                leak_count += 1
    assert leak_count == 0, f"Found {leak_count} header leaks in candidate passages!"

    out_path = CAND_DIR / "all_candidates.json"
    out_path.write_text(json.dumps(all_cases, indent=2), encoding="utf-8")

    by_domain = Counter(c["domain"] for c in all_cases)
    by_type = Counter(c["conflict_type"] for c in all_cases)
    unique_groups = len({c["group_id"] for c in all_cases})
    print("\n=== RealConflict-1000 Candidate Pool Summary ===")
    print(f"Total candidates : {len(all_cases)}")
    print(f"Unique groups    : {unique_groups}")
    print(f"Header leaks     : {leak_count} (0.0%)")
    print(f"By domain        : {dict(by_domain)}")
    print(f"By conflict_type : {dict(by_type)}")
    print(f"Saved merged pool: {out_path}")


if __name__ == "__main__":
    main()
