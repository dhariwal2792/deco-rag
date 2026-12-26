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

# RealConflict-v1.4 / v1.4.1 (Prep): Header-Free Multi-Domain Typed Knowledge Conflict Benchmark

> **Release Status:**
> - **`v14_full.jsonl` (`n = 455`)** is the currently GPU-scored release in GitHub (`results/realconflict_v14_final/`), passing reliable-domain Track A text giveaway checks (`ietf_rfcs ≤ 0.65`, `python_peps ≤ 0.65`; `wikipedia_matched` flagged low-sample `n_neg = 11 < 15`, `word_overlap 0.956`), but carrying a Track B RFC date giveaway (`40/40` conflict errata used parent RFC year vs. `0/83` editorial `NONE`, `metadata_dates AUROC = 0.9926`) and `19` weak/non-conflicting/misattributed `ACTIVE_CONFLICT` items.
> - **`v14_1_full.jsonl` (`n = 436`)** is staged for **blind 2-annotator human IAA** prior to a single final GPU re-run and Hugging Face release:
>   - **Dates:** Uniform real `YYYY-MM` publication dates (`rfc-index.xml`) and real erratum filing dates (`errata.json`) across all `316` IETF passages (`metadata_dates AUROC: 0.9926 → 0.6130 ≤ 0.65`, `metadata_active_vs_none: 0.6193 ≤ 0.65`).
>   - **Conflict audit:** Dropped `19` weak/non-conflicting/misattributed items (`3` IETF including `v12_act_0027`, `8` PEPs, `8` Wikipedia), restored untruncated `raw_text` on `21` Wikipedia conflicts, and rewrote `15` questions + refreshed `conflicting_claims` on all `17` rewritten/untruncated items (`65` clean `ACTIVE_CONFLICT` items remain: `37` IETF, `3` PEPs, `25` Wikipedia).
>   - **Honest Giveaway Check Result ([`v14_1_giveaway_report.json`](../../../results/realconflict_v14_1_prep/v14_1_giveaway_report.json)):** `all_reliable_pass` is **`false`** due to a narrow miss on `ietf_rfcs` `word_overlap` (`logreg = 0.6529 > 0.65`, `rf_d3 = 0.5997`), reported openly without loosening the `0.65` limit or swapping items. All other reliable `ietf_rfcs` families pass (`start_end_formatting = 0.6470`, `passage_length = 0.5294`, `metadata_dates = 0.6130`, `metadata_status_scope = 0.6183`, `metadata_active_vs_none = 0.6193`). Both `python_peps` (`n_pos = 3`) and `wikipedia_matched` (`n_neg = 11`, `word_overlap = 0.7164`, `metadata_dates = 0.8545`) are flagged unreliable (`< 15` per class).
> - **Truly Blind Human Audit Sheet ([`human_audit_sample_v14.csv`](human_audit_sample_v14.csv)):** `n = 150` rows (all `65/65` `ACTIVE_CONFLICT` + `25 NONE` + `20 SUPERSEDED` + `20 SCOPE_DISJOINT` + `20 UNANSWERABLE`) with **opaque randomized IDs (`AUDIT_001`–`AUDIT_150`)** shuffled via a non-public cryptographic random seed. Real dates are shown on non-Wikipedia rows so annotators can judge `SUPERSEDED` items, and **blanked on all Wikipedia rows** where dates hint at the answer. The private ID key is stored strictly outside Git in `.local_private/human_audit_v14_key.json`. **Send annotators only the CSV file, not the repository link.**

## Rebuilding `v1.4.1` From Raw Public IETF Sources
```bash
# 1. Fetch official rfc-index.xml and errata.json (add --include-texts to fetch all referenced RFC .txt files)
python -m benchmarks.realconflict.download_raw_ietf

# 2. Rebuild v14_1_full.jsonl and repair log
python -m benchmarks.realconflict.build_v14_1_repaired

# 3. Run surface + metadata giveaway check
python -m benchmarks.realconflict.check_giveaways results/realconflict_v14_1_prep/v14_1_full.jsonl
```

## License & Source Attribution
Repository code and evaluation scripts remain licensed under the **MIT License** ([`LICENSE`](../../../LICENSE)). Because the RealConflict dataset compilation includes passages drawn from public share-alike and open-documentation corpora, the **dataset files in this directory are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)** subject to each upstream source's license:

- **Wikipedia / WikiContradict excerpts:** CC BY-SA 4.0
- **GitLab Handbook excerpts:** CC BY-SA 4.0
- **Kubernetes Documentation excerpts:** CC BY 4.0
- **IETF RFC & Errata excerpts:** IETF Trust Legal Provisions / Simplified BSD License
- **Python PEPs:** CC0-1.0 / Public Domain
- **EU GDPR & California CCPA/CPRA statutory text:** Public statutory text
