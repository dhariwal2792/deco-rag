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
> - **`v14_full.jsonl` (`n = 455`)** is the currently GPU-scored release in GitHub (`results/realconflict_v14_final/`), passing reliable-domain Track A text giveaway checks (`ietf_rfcs ≤ 0.65`, `python_peps ≤ 0.65`; `wikipedia_matched` flagged low-sample `n_neg = 11 < 15`, `word_overlap 0.956`). A re-review caught a Track B RFC date giveaway (`40/40` conflict errata used parent RFC year vs. `0/83` editorial `NONE`) and `18` weak/non-conflicting `ACTIVE_CONFLICT` items.
> - **`v14_1_full.jsonl` (`n = 437`)** fixes every item above (uniform real `YYYY-MM` publication & erratum filing dates across all `318` IETF passages, `metadata_dates AUROC 0.9926 → 0.6307 ≤ 0.65`; dropped `18` weak/non-conflicting items; restored untruncated Wikipedia texts and rewrote `15` mismatched questions) and is staged for **blind 2-annotator human IAA** before running the single final GPU evaluation and replacing archived `v1.1`/`v1.0` on Hugging Face (`dhariwal27/RealConflict-1000`).
> - **Truly Blind Human Audit Sheet:** [`human_audit_sample_v14.csv`](human_audit_sample_v14.csv) (`n = 150`, all `66/66` audited `ACTIVE_CONFLICT` items included) uses **opaque randomized IDs (`AUDIT_001`–`AUDIT_150`)** with **all date columns and gold labels removed**; the ID mapping key is stored strictly outside Git in a private local file (`.local_private/human_audit_v14_key.json`).

## License & Source Attribution
Repository code and evaluation scripts remain licensed under the **MIT License** ([`LICENSE`](../../../LICENSE)). Because the RealConflict dataset compilation includes passages drawn from public share-alike and open-documentation corpora, the **dataset files in this directory are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)** subject to each upstream source's license:

- **Wikipedia / WikiContradict excerpts:** CC BY-SA 4.0
- **GitLab Handbook excerpts:** CC BY-SA 4.0
- **Kubernetes Documentation excerpts:** CC BY 4.0
- **IETF RFC & Errata excerpts:** IETF Trust Legal Provisions / Simplified BSD License
- **Python PEPs:** CC0-1.0 / Public Domain
- **EU GDPR & California CCPA/CPRA statutory text:** Public statutory text
