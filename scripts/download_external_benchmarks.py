"""Download and cache real public external benchmarks: RGB (AAAI 2024) and WikiContradict (NeurIPS 2024)."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from datasets import load_dataset


def main() -> None:
    out_dir = Path("data/external")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. RGB (AAAI 2024) English dataset
    rgb_file = out_dir / "rgb_en.json"
    if not rgb_file.exists():
        url = "https://raw.githubusercontent.com/chen700564/RGB/master/data/en.json"
        print("Downloading RGB en.json...")
        with urllib.request.urlopen(url, timeout=60) as resp:
            raw_text = resp.read().decode("utf-8")
        # RGB en.json is JSONL (one JSON object per line) or JSON array
        try:
            rgb_data = json.loads(raw_text)
        except json.JSONDecodeError:
            rgb_data = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        rgb_file.write_text(json.dumps(rgb_data, indent=2), encoding="utf-8")
    else:
        rgb_data = json.loads(rgb_file.read_text(encoding="utf-8"))
    print(f"RGB loaded: {len(rgb_data)} items | keys={list(rgb_data[0].keys())}")

    # 2. WikiContradict (NeurIPS 2024, IBM Research)
    wc_file = out_dir / "wikicontradict.json"
    if not wc_file.exists():
        print("Downloading ibm-research/Wikipedia_contradict_benchmark...")
        ds = load_dataset("ibm-research/Wikipedia_contradict_benchmark")
        split_name = next(iter(ds.keys()))
        wc_data = [dict(row) for row in ds[split_name]]
        wc_file.write_text(json.dumps(wc_data, indent=2), encoding="utf-8")
    else:
        wc_data = json.loads(wc_file.read_text(encoding="utf-8"))
    print(f"WikiContradict loaded: {len(wc_data)} items | keys={list(wc_data[0].keys())}")
    print("WikiContradict sample[0]:", json.dumps(wc_data[0], indent=2)[:500])


if __name__ == "__main__":
    main()
