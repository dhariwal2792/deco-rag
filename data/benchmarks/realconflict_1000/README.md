---
license: cc-by-sa-4.0
task_categories:
  - question-answering
  - text-classification
language:
  - en
pretty_name: RealConflict-v1.3 (Header-Free Typed Knowledge Conflict Benchmark)
size_categories:
  - n<1K
---

# RealConflict-v1.3: Header-Free Multi-Domain Typed Knowledge Conflict Benchmark

> **Release Status:** v1.3 is in the GitHub repo and has a known formatting shortcut; v1.4 is in progress. Do **not** treat v1.3 as the final community benchmark release — v1.4 will replace archived v1.1/v1.0 on Hugging Face (`dhariwal27/RealConflict-1000`) once shortcut and human-audit checks pass.

> **Files in this GitHub directory:** **`RealConflict-v1.3` (`n = 395` items, `219` connected doc components)** is in [`v13_full.jsonl`](v13_full.jsonl) (identical copy in [`results/realconflict_v13_final/v13_full.jsonl`](../../../results/realconflict_v13_final/v13_full.jsonl), stats in [`dataset_stats.json`](dataset_stats.json)). Earlier `realconflict_1000.jsonl`, `cal.jsonl`, `dev.jsonl`, and `test.jsonl` files in this folder are archived `v1.0` files retained only for backward compatibility and should not be used for new evaluations. Active conflicts appear in 3 of 6 domains (`ietf_rfcs`, `python_peps`, `wikipedia_matched`); human IAA labeling is pending. See [`benchmarks/realconflict/README.md`](../../../benchmarks/realconflict/README.md) for full `CE-LCRC v3` + `IW-EM-LCRC` tables.

## What Was Fixed in `v1.3` (`n = 395`)
- **50/50 randomized passage order** (`SUPERSEDED` `p0=stale`: `38.5%`; `NONE-hneg` `p0=distractor`: `52.9%`)
- **`0.0%` agreeing `SUPERSEDED` pairs** (`0/39`, down from `54.4%` in `v1.2`)
- **`0` stray Kubernetes `scope_label`s** and balanced temporal cues (`43.6%` vs `35.0%`)
- **Shortcut-hardened:** Question-Only TF-IDF F1 = `0.256`, 4-Feat Balanced Word-Overlap F1 = `0.424`, SQuAD-2.0 UNANSWERABLE AUROC = `0.948`
- **All-item answer sets:** `395/395` unpruned + single-passage `(ans_p0, ans_p1)` answers for full content-aware cost and conditional stale-leakage evaluation.

## Reproduce Official `CE-LCRC v3` & `IW-EM-LCRC` Evaluation
```bash
python -m benchmarks.realconflict.eval_v13_celcrc_v3
```

## License & Source Attribution
Repository code and evaluation scripts remain licensed under the **MIT License** ([`LICENSE`](../../../LICENSE)). Because the `RealConflict-v1.3` dataset compilation includes passages drawn from public share-alike and open-documentation corpora, the **dataset files in this directory are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)** subject to each upstream source's license:

- **Wikipedia / WikiContradict excerpts:** CC BY-SA 4.0
- **GitLab Handbook excerpts:** CC BY-SA 4.0
- **Kubernetes Documentation excerpts:** CC BY 4.0
- **IETF RFC & Errata excerpts:** IETF Trust Legal Provisions / Simplified BSD License
- **Python PEPs:** CC0-1.0 / Public Domain
- **EU GDPR & California CCPA/CPRA statutory text:** Public statutory text
