"""Download raw public IETF RFC metadata, errata, and RFC text files needed to rebuild RealConflict-v1.4.1.

Downloads directly from official IETF RFC Editor endpoints (public domain / IETF Trust):
  - https://www.rfc-editor.org/rfc-index.xml -> data/realconflict_raw/ietf/rfc-index.xml
  - https://www.rfc-editor.org/errata.json   -> data/realconflict_raw/ietf/errata.json
  - https://www.rfc-editor.org/rfc/rfc{N}.txt -> data/realconflict_raw/ietf/rfcs/rfc{N}.txt
    (only the RFC numbers referenced by v14_full.jsonl / v14_1_full.jsonl)

Usage:
    python -m benchmarks.realconflict.download_raw_ietf
    python -m benchmarks.realconflict.download_raw_ietf --include-texts
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path

RAW_IETF_DIR = Path("data/realconflict_raw/ietf")
RFC_INDEX_URL = "https://www.rfc-editor.org/rfc-index.xml"
ERRATA_URL = "https://www.rfc-editor.org/errata.json"
RFC_TXT_URL = "https://www.rfc-editor.org/rfc/rfc{num}.txt"

DEFAULT_JSONLS = (
    Path("data/benchmarks/realconflict_1000/v14_1_full.jsonl"),
    Path("data/benchmarks/realconflict_1000/v14_full.jsonl"),
)


def _download_if_missing(url: str, dst: Path, force: bool = False) -> bool:
    if dst.exists() and dst.stat().st_size > 0 and not force:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "deco-rag-reproducibility/1.4"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dst.write_bytes(resp.read())
    return True


def referenced_rfc_numbers(jsonl_paths: tuple[Path, ...] = DEFAULT_JSONLS) -> list[int]:
    nums: set[int] = set()
    for jp in jsonl_paths:
        if not jp.exists():
            continue
        for line in jp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            it = json.loads(line)
            if it.get("domain") != "ietf_rfcs":
                continue
            for p in it.get("passages", []):
                m = re.match(r"^rfc_(\d+)", str(p.get("doc_id") or ""))
                if m:
                    nums.add(int(m.group(1)))
    return sorted(nums)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public IETF RFC index, errata, and RFC texts.")
    parser.add_argument("--out-dir", type=Path, default=RAW_IETF_DIR)
    parser.add_argument("--include-texts", action="store_true", help="Also download every referenced rfc{N}.txt")
    parser.add_argument("--force", action="store_true", help="Re-download even if file already exists")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for label, url, dst in (
        ("rfc-index.xml", RFC_INDEX_URL, out_dir / "rfc-index.xml"),
        ("errata.json", ERRATA_URL, out_dir / "errata.json"),
    ):
        fetched = _download_if_missing(url, dst, force=args.force)
        status = "downloaded" if fetched else "cached"
        print(f"[{status}] {label} -> {dst} ({dst.stat().st_size:,} bytes)")

    if args.include_texts:
        nums = referenced_rfc_numbers()
        rfc_dir = out_dir / "rfcs"
        rfc_dir.mkdir(parents=True, exist_ok=True)
        n_new = 0
        for num in nums:
            dst = rfc_dir / f"rfc{num}.txt"
            if _download_if_missing(RFC_TXT_URL.format(num=num), dst, force=args.force):
                n_new += 1
        print(f"RFC texts ready in {rfc_dir}: {len(nums)} referenced ({n_new} newly downloaded).")


if __name__ == "__main__":
    main()
