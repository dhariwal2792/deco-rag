---
license: cc-by-sa-4.0
task_categories:
  - question-answering
  - text-classification
language:
  - en
pretty_name: RealConflict-v1.4 (Header-Free Typed Knowledge Conflict Benchmark)
size_categories:
  - n<1K
---

# RealConflict-v1.4: Header-Free Multi-Domain Typed Knowledge Conflict Benchmark

> **Release Status:** **`RealConflict-v1.4` (`n = 455` items, `242` connected document components)** is complete in this GitHub repository ([`v14_full.jsonl`](v14_full.jsonl), identical copy in [`results/realconflict_v14_final/v14_full.jsonl`](../../../results/realconflict_v14_final/v14_full.jsonl)) and passes all reliable automated shortcut/giveaway checks (`AUROC ≤ 0.65`). A blind 150-item 2-annotator human IAA audit sheet is prepared in [`human_audit_sample_v14.csv`](human_audit_sample_v14.csv) (human annotation pending prior to replacing archived `v1.1`/`v1.0` on Hugging Face `dhariwal27/RealConflict-1000`). Previous `v13_full.jsonl` (`n = 395`, had an IETF formatting/length shortcut) and `v1.0` files remain untouched for archival comparison only.

## What Was Fixed in `v1.4` (`n = 455`)
- **IETF RFC giveaway eliminated:** Dropped 3 non-substantive IETF errata (`v12_act_0014`, `0020`, `0031`), rebuilt 40 kept IETF conflicts using full contiguous RFC paragraphs (median length `892` chars vs. `908` for `NONE`, up from `243` in `v1.3`), rewrote 29 conflict questions so both passages disagree on the question asked, repaired 9 non-conflict IETF distractors, and added 63 pure-editorial IETF `NONE` pairs via the same paragraph extractor.
- **Automated Giveaway Checker (`check_giveaways.py`, `AUROC ≤ 0.65` limit):** `ietf_rfcs` formatting `0.6411` (`char_ngram 0.5393`), length `0.5378`, word overlap `0.6295` (**PASS**); `python_peps` formatting `0.4683`, length `0.5877`, word overlap `0.5583` (**PASS**); `wikipedia_matched` flagged `reliable=false` (`n_neg = 11 < 15`).
- **50/50 randomized passage order**, **`0/39` agreeing `SUPERSEDED` pairs**, **0 stray Kubernetes `scope_label`s**, and **all-item (`455/455`) unpruned + single-passage `(ans_p0, ans_p1)` answers**.
- **Blind Human Audit Sample Ready:** [`human_audit_sample_v14.csv`](human_audit_sample_v14.csv) (`n = 150`, all `84/84` `ACTIVE_CONFLICT` items included, gold labels hidden).

## Reproduce Official `v1.4` Evaluation
```bash
PYTHONPATH=. .venv/bin/python -m benchmarks.realconflict.eval_v13_celcrc_v3 --out-dir results/realconflict_v14_final --prefix v14
```
See [`benchmarks/realconflict/README.md`](../../../benchmarks/realconflict/README.md) and [`results/V14_CHANGES_AND_FULL_REPORT.md`](../../../results/V14_CHANGES_AND_FULL_REPORT.md) for all `v1.3` vs. `v1.4` tables.

## License & Source Attribution
Repository code and evaluation scripts remain licensed under the **MIT License** ([`LICENSE`](../../../LICENSE)). Because the `RealConflict-v1.4` dataset compilation includes passages drawn from public share-alike and open-documentation corpora, the **dataset files in this directory are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)** subject to each upstream source's license:

- **Wikipedia / WikiContradict excerpts:** CC BY-SA 4.0
- **GitLab Handbook excerpts:** CC BY-SA 4.0
- **Kubernetes Documentation excerpts:** CC BY 4.0
- **IETF RFC & Errata excerpts:** IETF Trust Legal Provisions / Simplified BSD License
- **Python PEPs:** CC0-1.0 / Public Domain
- **EU GDPR & California CCPA/CPRA statutory text:** Public statutory text
