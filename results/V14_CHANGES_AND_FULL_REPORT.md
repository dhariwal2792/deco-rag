# DECO-RAG & RealConflict-v1.4: Complete Fix Changelog, Audit Report & JSON-Verified Numbers

**Branch:** `v1.4-fixes` (branched cleanly from tag `v1.8.1-before-fixes` at `1ae178a`)  
**Rule Compliance:** Zero `v13_*` files modified or overwritten; every number below is read verbatim from committed JSON files; `30/30` tests passing (`uv run --offline --no-sync pytest -v`).

---

## 1. Chronological Changelog (All Commits on `v1.4-fixes`)

| Phase / Task | Commit | Summary of Changes | Key Artifacts |
|---|---|---|---|
| **Phase 0** | tag `v1.8.1-before-fixes` (`1ae178a`) | Froze baseline and reproduced `v1.3` published numbers identically (`7B OOF 1.70`, `7B ExactSplit 1.79`, `14B ExactSplit 1.59`, `7B Mono+DeB 1.71`). | `results/realconflict_v13_final/v13_celcrc_v3_report.json` (untouched) |
| **Phase 1** | `d3ebf62` | Fixed all 11 paper text/table/proof items in `paper/deco_rag_paper.tex` (exact `1.59–1.79` range, `0.136–0.250` LODO range, benign-shift 7B `0.105` failure, $\hat{\lambda}>0$ column, `0%` Wikipedia answer rate, `65/100` dev overlap, `7/8` CONDITIONAL breakdown, finite-grid `min` over 201+1 points, dataset count) + added 6 verified BibTeX citations (`bacellar2026car`, `yu2026detecting`, `hossain2026evidentialrag`, `rahman2026rolecrc`, `dunn2022hierarchical`, `lee2023hierarchical`). | `paper/deco_rag_paper.tex`, `paper/references.bib` |
| **Task 1B** | `2c4d188` | Aligned exact file locations between GitHub and Hugging Face dataset cards (`ScopeConflict-Bench-200`, `RealConflict-1000`), added 2-config YAML to `DATASET_CARD.md`, and synced Appendix B. | `README.md`, `data/benchmarks/DATASET_CARD.md`, `data/benchmarks/realconflict_1000/README.md` |
| **Task 2A** | `ee94784` | Fixed `strip_lifecycle_headers(..., Domain.IETF_RFCS)` to strip synthetic errata wrappers/Rationales/leading `Section N` labels and stopped mid-sentence truncation in `_balance_pair_lengths()`. | `benchmarks/realconflict/schema.py`, `benchmarks/realconflict/build_v12_full_candidates.py` |
| **Tasks 2B & 2C** | `3ed7616` | Built **`RealConflict-v1.4` (`n = 455`, `242` connected doc components)**: dropped 3 non-substantive IETF conflicts (`v12_act_0014`, `0020`, `0031`), rebuilt 40 kept IETF conflicts from full contiguous RFC paragraphs (median `892` chars vs. `243` in `v1.3`), rewrote 29 questions so both passages disagree on the question asked, repaired 9 non-conflict IETF distractors, added 63 pure-editorial IETF `NONE` pairs via the same extractor, and normalized whitespace uniformly. | `benchmarks/realconflict/build_v14_dataset.py`, `results/realconflict_v14_final/v14_full.jsonl`, `data/benchmarks/realconflict_1000/v14_full.jsonl`, `results/realconflict_v14_final/v14_repair_log.json` |
| **Task 2D** | `ee7b63c` | Added automated document-grouped giveaway checker (`AUROC ≤ 0.65` limit) and regression test. Verified **PASS** on all reliable domains (`ietf_rfcs`, `python_peps`). | `benchmarks/realconflict/check_giveaways.py`, `results/realconflict_v14_final/v14_giveaway_report.json` |
| **Phase 3 Prep** | `bc96147` | Generated blind 150-item human audit CSV (`all 84/84 ACTIVE_CONFLICT` included, gold labels hidden, blank 2-annotator columns) for upcoming human IAA. | `benchmarks/realconflict/build_human_audit_v14.py`, `data/benchmarks/realconflict_1000/human_audit_sample_v14.csv` |
| **Phase 5A** | `5c8b897` | Implemented `V15dNewestOnlyPipeline` (`newest_only`) and `V15eActiveNewestPipeline` (`active_newest`) sharing DECO-RAG's Q-RRF, reranker, NLI detector, and 4-CRC; wired into CLI, experiment scripts, Kaggle notebook, and RealConflict Track B. | `src/decorag/pipelines/v15_baselines.py`, `results/v14_phase5a_scopeconflict_baselines.json` |
| **Phase 5B** | `e869b1b` | Implemented `calibrate_grouped_lagrangian_crc()` over connected document components (`doc_component_ids`) and added `--out-dir` / `--prefix` / `--report-out` + `GroupedExactSplit` to `eval_v13_celcrc_v3.py`. | `benchmarks/realconflict/ce_lcrc.py`, `benchmarks/realconflict/eval_v13_celcrc_v3.py` |
| **Phase 4** | `c6459ac` | Ran clean A100-SXM4-80GB High-RAM GPU extraction (`33.38 min`, fresh `/content/v14_full_work`, `0` pre-existing cache files) across all 6 stages (`DeBERTa`, `Qwen2.5-7B BF16`, `Mistral-7B BF16`, `p0/p1`, `Qwen2.5-14B 4-bit`, `Real Top-K`), verified `49/49` repaired items differ from `v1.3`, and computed full 20-seed `v1.4` evaluation reports. | `results/realconflict_v14_final/v14_*.json` |
| **Phase 5C / Sync** | *(current commit)* | Saved neural Phase 5A `ScopeConflict-Bench-200` JSON, updated `paper/deco_rag_paper.tex` + `deco_rag_paper.pdf` + `arxiv_submission.zip`, updated READMEs, and compiled this report. | `paper/deco_rag_paper.tex`, `paper/deco_rag_paper.pdf`, `paper/arxiv_submission.zip`, `results/V14_CHANGES_AND_FULL_REPORT.md` |

---

## 2. RealConflict-v1.4 Dataset Hygiene, Giveaway Audit & GPU Provenance

### 2a. Dataset Composition (`v14_repair_log.json`, `n = 455`, `242` Doc Components)
| Domain | `v1.3` Total | `v1.4` Total | `NONE` | `SUPERSEDED` | `SCOPE_DISJOINT` | `ACTIVE_CONFLICT` | `UNANSWERABLE` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gitlab_handbook` | 50 | 50 | 24 | 0 | 20 | 0 | 6 |
| `ietf_rfcs` | 101 | **161** | 83 | 15 | 4 | 40 | 19 |
| `kubernetes_docs` | 35 | 35 | 21 | 1 | 4 | 0 | 9 |
| `legal_privacy` | 55 | 55 | 5 | 6 | 22 | 0 | 22 |
| `python_peps` | 110 | 110 | 35 | 16 | 11 | 11 | 37 |
| `wikipedia_matched` | 44 | 44 | 2 | 1 | 0 | 33 | 8 |
| **Total** | **395** | **455** | **170** | **39** | **61** | **84** | **101** |

- **IETF median passage length by class (`v1.4`):** `ACTIVE_CONFLICT` = **`892`** chars (was `243` in `v1.3`), `NONE` = `908`, `SCOPE_DISJOINT` = `836`, `SUPERSEDED` = `974`, `UNANSWERABLE` = `947`.
- **Dropped non-substantive IETF errata (`3`):** `v12_act_0014` (RFC 3473 EID 267 bibliography typo), `v12_act_0020` (RFC 793 EID 1561 editorial pronoun clarification), `v12_act_0031` (RFC 6265 EID 3663 informative cross-reference).

### 2b. Automated Document-Grouped Giveaway Audit (`v14_giveaway_report.json`, Limit: `AUROC ≤ 0.65`)
| Domain | `n_pos` / `n_neg` | Reliable? | Start/End Formatting (char n-gram / struct) | Passage Length (max) | Word Overlap (max) | Status |
|---|---:|---:|---:|---:|---:|---|
| `ietf_rfcs` | 40 / 121 | Yes | `0.5393` / `0.6411` | `0.5378` | `0.6295` | **PASS** |
| `python_peps` | 11 / 99 | Yes | `0.4187` / `0.4683` | `0.5877` | `0.5583` | **PASS** |
| `wikipedia_matched` | 33 / 11 | **No** (`n_neg < 15`) | `0.7410` / `0.7314` | `0.8871` | `0.9559` | Flagged unreliable |

### 2c. Clean A100-SXM4-80GB GPU Run & Anti-Cache-Reuse Check (`v14_gpu_timings.json`)
- **Total wall time:** **`33.38 min` (`2,002.8 s`)** across all 6 stages in a brand-new empty `/content/v14_full_work` directory with `0` pre-existing cache files:
  - `stage2_deberta`: `75.3 s` (`1.25 min`) — `169,462` bytes
  - `stage3_qwen7b` (BF16 + unpruned/pruned answers): `418.0 s` (`6.97 min`) — `526,054` bytes
  - `stage3_mistral7b` (BF16): `378.4 s` (`6.31 min`) — `311,623` bytes
  - `ext_p0p1` (single-passage `Qwen2.5-7B` answers): `160.6 s` (`2.68 min`) — `186,744` bytes
  - `ext_qwen14b` (4-bit `Qwen2.5-14B-Instruct`): `622.1 s` (`10.37 min`) — `296,060` bytes
  - `ext_topk` (`BGE-large` + `SQuAD-2.0` + `DeBERTa` + `Qwen2.5-7B`, `347` pairs): `348.3 s` (`5.81 min`) — `321,278` bytes
- **Anti-cache-reuse verification (`49` repaired items = `40` IETF conflicts + `9` non-conflict distractors):**
  - `DeBERTa`: `0/49` identical (`0/166` identical across all text-changed overlapping items)
  - `Mistral-7B` (`mono` & `factors`): `0/49` identical
  - `Qwen-7B` (`mono`): `0/49` identical (`3/49` `UNANSWERABLE` items saturated to exact `0.0`/`1e-6` floor in `factors`, while `mono` and `DeBERTa` differed)
  - `Qwen-14B` (`mono`): `1/49` identical (`v12_act_0054` saturated to exact `1.0` on `NONE`, while `factors` and `DeBERTa` differed)
  - **Combined verdict:** **`49/49` (`100%`)** repaired items strictly recomputed — zero silent cache reuse.

---

## 3. Phase 5A Results: `NewestOnly` & `ActiveNewest` on `ScopeConflict-Bench-200` (`v14_phase5a_scopeconflict_baselines.json`)

Matched neural local run (`BAAI/bge-small-en-v1.5` + `ms-marco-MiniLM-L-6-v2` + `nli-distilroberta-base`, fixed split `cal=60, test=100`, $\alpha = 0.05$):

| Pipeline | Action Acc ↑ | $L_{\text{CRC}}$ ↓ | $L_{\text{full}}$ ↓ | Selective Utility ↑ | Forbidden Leak ↓ | NDCG@10 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| `v1_5a_scalar_conflict` | 0.8000 | 0.0300 | 0.0300 | 0.7576 | 0.0300 | 0.9773 |
| `newest_only` (date only, tie $\to$ escalate) | 0.8600 | 0.0400 | 0.0700 | 0.8636 | 0.0200 | 0.9818 |
| `active_newest` (drop draft/deprecated, then newest) | 0.8600 | 0.0400 | 0.0700 | 0.8636 | 0.0200 | 0.9818 |
| `v2_no_po` (ablation: no SPODEG) | 0.8500 | 0.0500 | 0.0500 | 0.8636 | 0.0200 | 0.9818 |
| **`v2_deco_rag` (DECO-RAG Full)** | **0.9400** | 0.0400 | 0.0500 | **0.9697** | 0.0200 | 0.9818 |

---

## 4. RealConflict Side-by-Side Comparison: `v1.3` (`n=395`) vs. `v1.4` (`n=455`)

Sources: `results/realconflict_v13_final/v13_celcrc_v3_report.json`, `results/realconflict_v14_final/v14_celcrc_v3_report.json`, `results/v16_paper_additions.json`, `results/realconflict_v14_final/v14_topk_ltt_report.json`.

### 4a. Balanced 20-Seed Doc-Disjoint CV (Exact Eq. (7) Risk, $\alpha = 0.10$)

| System | `v1.3` Acc | `v1.3` $L_{\text{CRC}}$ | `v1.3` Cost (CC) | `v1.4` ArgF1 | `v1.4` Acc | `v1.4` $L_{\text{CRC}}$ (Clust) | `v1.4` `>0.10` | `v1.4` Cost (CC) | `v1.4` AnsRt | `v1.4` $\hat{\lambda}>0$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Always_Escalate` | 0.221 | 0.000 | 3.12 (3.12) | 0.060 | 0.184 | 0.000 (0.000) | 0/20 | 3.27 (3.27) | 0.000 | 0% |
| `WordOverlap_4Feat` (L-CRC) | 0.354 | 0.000 | 2.66 (2.66) | 0.357 | 0.289 | 0.001 (0.001) | 0/20 | 2.91 (2.91) | 0.000 | 0% |
| `CA_Bin_Fixed_ESCALATE` | 0.436 | 0.000 | 2.28 (2.28) | 0.262 | 0.388 | 0.008 (0.008) | 0/20 | 2.52 (2.53) | 0.051 | 0% |
| `Mistral7B_Mono` (OOF) | 0.391 | 0.006 | 2.58 (2.63) | 0.332 | 0.448 | 0.086 (0.117) | 7/20 | 2.84 (2.92) | 0.397 | 10% |
| `DeBERTa_Only` (OOF) | 0.588 | 0.040 | 2.08 (2.30) | 0.418 | 0.533 | 0.080 (0.089) | 0/20 | 2.47 (2.65) | 0.450 | 20% |
| `Qwen25_7B_Mono` (OOF) | 0.462 | 0.019 | 2.38 (2.44) | 0.416 | 0.582 | 0.079 (0.091) | 0/20 | 2.29 (2.44) | 0.546 | 5% |
| `Qwen25_14B_Mono` (OOF) | 0.473 | 0.007 | 2.17 (2.19) | 0.479 | 0.636 | **0.112** (0.157) | 17/20 | 2.19 (2.42) | 0.672 | 95% |
| `CE-LCRC v3 Pure-Qwen7B` | 0.533 | 0.034 | 2.20 (2.37) | 0.431 | 0.604 | 0.068 (0.082) | 0/20 | 2.15 (2.31) | 0.614 | 0% |
| `CE-LCRC v3 Pure-Qwen14B` | 0.550 | 0.042 | 2.09 (2.23) | 0.514 | 0.609 | 0.083 (0.111) | 7/20 | 2.11 (2.29) | 0.581 | 80% |
| `Mistral7B_Mono+DeB` (2-pass) | 0.619 | 0.046 | 1.94 (2.18) | 0.461 | 0.584 | 0.075 (0.093) | 0/20 | 2.21 (2.40) | 0.542 | 5% |
| `Qwen14B_Mono+DeB` (2-pass) | 0.655 | 0.045 | 1.78 (2.06) | 0.523 | 0.634 | 0.077 (0.096) | 0/20 | 2.00 (2.23) | 0.602 | 20% |
| `Qwen7B_Mono+DeB` (2-pass) | 0.664 | 0.045 | 1.71 (2.01) | 0.501 | 0.661 | 0.086 (0.100) | 3/20 | 1.96 (2.19) | 0.675 | 10% |
| `CE-LCRC v3 Qwen7B+DeB` (GroupedExact) | — | — | — | 0.478 | 0.586 | 0.049 (0.054) | 0/20 | 2.07 (2.25) | 0.507 | 45% |
| `CE-LCRC v3 Qwen7B+DeB` (ExactSplit) | 0.652 | 0.046 | 1.79 (2.08) | 0.478 | 0.615 | 0.065 (0.072) | 0/20 | 2.06 (2.27) | 0.593 | 0% |
| `CE-LCRC v3 Qwen14B+DeB` (GroupedExact) | — | — | — | 0.544 | 0.558 | **0.043** (**0.053**) | 0/20 | 2.07 (2.19) | 0.400 | 65% |
| `CE-LCRC v3 Qwen14B+DeB` (ExactSplit) | 0.690 | 0.045 | 1.59 (1.86) | 0.544 | 0.601 | 0.056 (0.069) | 1/20 | 1.98 (2.13) | 0.500 | 40% |
| `CE-LCRC v3 Mistral7B+DeB` (OOF) | 0.667 | 0.041 | 1.70 (1.94) | 0.503 | 0.642 | 0.062 (0.075) | 0/20 | 1.89 (2.05) | 0.600 | 0% |
| `CE-LCRC v3 Qwen7B+DeB` (OOF) | 0.667 | 0.041 | 1.70 (1.99) | 0.495 | 0.673 | 0.075 (0.094) | 0/20 | 1.86 (2.09) | **0.686** | 0% |
| `CE-LCRC v3 Qwen14B+DeB` (OOF) | 0.683 | 0.044 | 1.63 (1.89) | **0.552** | 0.668 | 0.077 (0.096) | 0/20 | 1.85 (2.08) | 0.649 | 10% |
| **`CE-LCRC v3 DualLLM+DeB` (OOF)** | 0.683 | 0.037 | **1.59** (1.86) | 0.537 | **0.693** | 0.059 (0.073) | 0/20 | **1.68** (**1.90**) | 0.683 | 0% |
| **Track B** `NewestOnly` | — | — | — | 0.470 | 0.692 | 0.095 (0.095) | 6/20 | 2.10 (2.30) | 0.888 | 0% |
| **Track B** `ActiveNewest` | — | — | — | 0.502 | 0.692 | 0.099 (0.099) | 12/20 | 2.12 (2.24) | 0.888 | 0% |
| **Track B** `MetadataRule_SPODEG` | 0.786 | 0.115 | 1.59 (1.67) | 0.713 | 0.813 | 0.099 (0.099) | 12/20 | 1.39 (1.51) | **0.893** | 0% |
| **Track B** `Qwen14B_Mono` (OOF) | 0.684 | 0.028 | 1.47 (1.57) | 0.664 | 0.698 | 0.088 (0.122) | 14/20 | 1.77 (1.91) | 0.711 | 15% |
| **Track B** `Qwen7B_Mono+DeB+Meta` (2-pass) | 0.838 | 0.035 | 0.90 (1.09) | 0.816 | 0.867 | 0.036 (**0.034**) | 0/20 | 0.78 (1.01) | 0.871 | 0% |
| **Track B** `CE-LCRC v3 Qwen7B+Meta` | 0.840 | 0.041 | 0.92 (1.11) | 0.818 | 0.871 | 0.037 (0.035) | 0/20 | 0.77 (0.99) | 0.873 | 0% |
| **Track B** `CE-LCRC v3 Dual+Meta` | 0.834 | 0.044 | 0.96 (1.12) | 0.841 | 0.868 | 0.044 (0.047) | 0/20 | 0.81 (1.01) | 0.879 | 0% |
| **Track B** `Qwen14B_Mono+DeB+Meta` (2-pass) | 0.839 | 0.043 | 0.92 (1.11) | **0.845** | 0.875 | **0.035** (**0.034**) | 0/20 | **0.72** (**0.92**) | 0.881 | 0% |
| **Track B** `CE-LCRC v3 Qwen14B+Meta` | 0.837 | 0.043 | 0.93 (1.12) | 0.840 | **0.876** | 0.036 (0.036) | 0/20 | 0.73 (**0.92**) | 0.882 | 0% |

### 4b. Complete 18-Way Nadeau–Bengio + Holm–Bonferroni Significance (`v1.3` vs. `v1.4`)

| Comparison | `v1.3` `raw_p` / `holm_p` | `v1.4` Wins | `v1.4` `raw_p` | `v1.4` `holm_p` | Significant (`<0.05`)? |
|---|---|---:|---:|---:|---|
| `TrackB_QwenV3_vs_MetaRule` | `3.85e-05` / `5.78e-04` | 20/20 | `2.83e-06` | **`5.10e-05`** | Yes (Holm) |
| `TrackB_DualV3_vs_MetaRule` | `1.68e-06` / `2.85e-05` | 20/20 | `2.84e-06` | **`5.10e-05`** | Yes (Holm) |
| `TrackA_QwenV3_vs_AlwaysEsc` | `1.22e-08` / `2.20e-07` | 20/20 | `1.33e-05` | **`2.14e-04`** | Yes (Holm) |
| `TrackB_Qwen14BV3_vs_MetaRule` | `9.31e-05` / `1.30e-03` | 20/20 | `1.72e-05` | **`2.58e-04`** | Yes (Holm) |
| `TrackA_MistralV3_vs_MistralMonoOOF` | `2.30e-05` / `3.68e-04` | 20/20 | `4.63e-05` | **`6.49e-04`** | Yes (Holm) |
| `TrackA_DualV3_vs_CABin` | `5.40e-04` / `7.02e-03` | 20/20 | `1.67e-04` | **`2.17e-03`** | Yes (Holm) |
| `TrackA_DualV3_vs_DeBOnlyOOF` | `8.66e-03` / `0.0866` | 20/20 | `9.36e-04` | **`1.12e-02`** | **Yes (Holm — newly significant!)** |
| `TrackA_QwenV3_vs_CABin` | `5.92e-04` / `7.10e-03` | 20/20 | `8.40e-03` | `0.0924` | Raw only |
| `TrackA_ExactSplit_vs_CABin` | `0.0231` / `0.2079` | 20/20 | `0.0133` | `0.1327` | Raw only |
| `TrackA_QwenV3_vs_DeBOnlyOOF` | `0.0250` / `0.2079` | 20/20 | `0.0152` | `0.1363` | Raw only |
| `TrackA_Qwen14BV3_vs_Qwen14BMono` | `0.0381` / `0.2285` | 20/20 | `0.0266` | `0.2130` | Raw only |
| `TrackA_MistralV3_vs_MistralMonoDeB` | `0.0632` / `0.3161` | 20/20 | `0.0551` | `0.3853` | No |
| `TrackA_QwenV3_vs_QwenMonoOOF` | `1.19e-03` / `0.0131` | 20/20 | `0.0613` | `0.3853` | No |
| `TrackA_Qwen7BV3_vs_Qwen14BMono` | `0.0326` / `0.2283` | 19/20 | `0.0736` | `0.3853` | No |
| `TrackA_Qwen14BV3_vs_Qwen14BMonoDeB` | `0.1791` / `0.7163` | 20/20 | `0.0927` | `0.3853` | No |
| `TrackA_QwenV3_vs_QwenMonoDeB` | `0.4250` / `1.0000` | 17/20 | `0.2212` | `0.6635` | No |
| `TrackB_QwenV3_vs_MonoDeBMeta` | `0.5746` / `1.0000` | 11/20 | `0.4352` | `0.8703` | No (tied) |
| `TrackB_Qwen14BV3_vs_MonoDeBMeta` | `0.5339` / `1.0000` | 9/20 | `0.5265` | `0.8703` | No (tied) |

### 4c. Active Conformal Regime Sweep & Fixed-Sequence 1D LTT (`v1.3` vs. `v1.4`)

| Setting (`CE-LCRC v3 Qwen7B+DeB`) | `v1.3` Acc | `v1.3` $L_{\text{CRC}}$ | `v1.3` Cost | `v1.4` Acc | `v1.4` $L_{\text{CRC}}$ (Clust) | `v1.4` `>0.05` | `v1.4` Cost | `v1.4` AnsRt | `v1.4` $\hat{\lambda}>0$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `UtilCost Bayes (λ=0, uncal)` | 0.699 | **0.099** | 1.50 | 0.686 | **0.149** (0.177) | 20/20 | 1.63 | 0.881 | 0% |
| `UtilCost L-CRC (OOF α=0.05)` | 0.663 | 0.045 | 1.65 | 0.607 | 0.045 (0.058) | 8/20 | 1.96 | 0.519 | 100% |
| `UtilCost L-CRC (ExactSplit α=0.05)` | 0.638 | 0.048 | 1.78 | 0.581 | 0.046 (0.053) | 9/20 | 2.08 | 0.497 | 100% |
| **`UtilCost L-CRC (GroupedExact α=0.05)`** | — | — | — | 0.505 | **0.018** (**0.021**) | **1/20** | 2.45 | 0.289 | 100% |
| `UtilCost FixedSeq 1D LTT (δ=0.10, α=0.05)` | 0.566 | 0.019 | 2.14 | 0.504 | 0.019 (—) | 1/20 | 2.46 | 0.287 | — |
| `UtilCost L-CRC (GroupedExact α=0.10)` | — | — | — | 0.607 | 0.063 (0.073) | 11/20 | 1.96 | 0.582 | 100% |
| `BalCost Bayes (λ=0, uncal)` | 0.667 | 0.041 | 1.70 | 0.673 | 0.075 (0.094) | 20/20 | 1.86 | 0.686 | 0% |
| `BalCost L-CRC (OOF α=0.03)` | 0.641 | 0.031 | 1.73 | 0.541 | 0.025 (0.032) | 2/20 | 2.05 | 0.353 | 100% |
| `BalCost L-CRC (OOF α=0.02)` | 0.597 | 0.016 | 1.79 | 0.508 | 0.017 (0.022) | 0/20 | 2.12 | 0.275 | 100% |
| `BalCost FixedSeq 1D LTT (δ=0.10, α=0.10)` | 0.640 | 0.038 | 1.79 | 0.597 | 0.053 (—) | 0/20 (`>0.10`) | 2.05 | 0.539 | — |
| `SafeCost L-CRC (OOF α=0.05)` | 0.481 | 0.001 | 1.09 | 0.401 | 0.004 (0.005) | 0/20 | 1.29 | 0.075 | 0% |

### 4d. Leave-One-Domain-Out (`NoEM` vs. `IW-EM`, $\alpha = 0.10$, Zero Target Labels)

| Domain (`v1.4` `n`) | `v1.3` 7B / Dual / 14B `IW-EM` $L_{\text{CRC}}$ | `v1.4` 7B `NoEM → IW-EM` (Cost / AnsRt) | `v1.4` Dual `NoEM → IW-EM` (Cost / AnsRt) | **`v1.4` 14B `NoEM → IW-EM` (Cost / AnsRt)** | `v1.4` `CA-Bin` Cost |
|---|---:|---|---|---|---:|
| `gitlab_handbook` (50) | `0.040 / 0.020 / 0.040` | `0.020 → 0.040` (`2.20` / `0.841`) | `0.000 → 0.020` (**`1.52`** / `0.955`) | `0.020 → 0.020` (`1.84` / `0.886`) | 3.74 |
| `ietf_rfcs` (161) | `0.069 / 0.099 / 0.000` | `0.130 →` **0.248 (FAIL)** (`2.88` / `0.990`) | `0.093 →` **0.118 (FAIL)** (`1.71` / `0.863`) | `0.087 →` **`0.081`** (`2.30` / `0.451`) | 2.68 |
| `kubernetes_docs` (35) | `0.000 / 0.000 / 0.029` | `0.029 → 0.029` (**`0.94`** / `0.962`) | `0.029 → 0.029` (**`0.94`** / `0.962`) | `0.000 → 0.057` (`1.37` / `0.923`) | 3.14 |
| `legal_privacy` (55) | `0.036 / 0.036 / 0.018` | `0.000 → 0.018` (`1.18` / `0.909`) | `0.000 → 0.018` (`1.07` / `0.970`) | `0.018 → 0.018` (**`1.00`** / `0.970`) | 2.78 |
| `python_peps` (110) | `0.091 / 0.091 / 0.082` | `0.045 → 0.064` (`2.25` / `0.871`) | `0.082 → 0.082` (`2.12` / `0.952`) | `0.036 → 0.073` (**`1.67`** / `0.903`) | 2.31 |
| `wikipedia_matched` (44) | `0.023 / 0.000 / 0.000` | `0.273 →` **`0.000`** (`0.36` / `0.000`) | `0.227 →` **`0.000`** (**`0.18`** / `0.667`) | `0.386 →` **`0.045`** (`0.73` / `0.000`) | 2.55 |

### 4e. Dual-Direction Unlabeled Prior Shift (`v1.3` vs. `v1.4`)

**Benign Shift (`Uniform D_cal → 60% NONE`, $\alpha = 0.10$):**

| System | `v1.3` Acc / $L_{\text{CRC}}$ (`>0.10`) / Cost | `v1.4` Acc | `v1.4` $L_{\text{CRC}}$ | `v1.4` `>0.10` | `v1.4` Cost | `v1.4` AnsRt |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen7B_Mono` (NoEM) | `0.247 / 0.007 (0/20) / 3.28` | 0.580 | 0.040 | 0/20 | 2.07 | 0.576 |
| `Qwen14B_Mono` (NoEM) | `0.221 / 0.002 (0/20) / 3.16` | 0.690 | 0.059 | 0/20 | 1.64 | 0.731 |
| `CE-LCRC v3 Qwen7B (NoEM)` | `0.606 / 0.015 (0/20) / 1.75` | 0.694 | 0.041 | 0/20 | 1.53 | 0.720 |
| `CE-LCRC v3 Qwen7B (IW-EM)` | `0.727 / 0.105 (12/20) / 1.85` | 0.761 | **0.110 (FAIL)** | 13/20 | 1.75 | 0.930 |
| `CE-LCRC v3 Dual7B (NoEM)` | `0.617 / 0.014 (0/20) / 1.70` | 0.695 | 0.033 | 0/20 | 1.49 | 0.711 |
| `CE-LCRC v3 Dual7B (IW-EM)` | `0.760 / 0.067 (4/20) / 1.47` | 0.768 | 0.097 | 9/20 | 1.62 | 0.910 |
| `CE-LCRC v3 Qwen14B (NoEM)` | `0.605 / 0.015 (0/20) / 1.73` | 0.656 | 0.037 | 0/20 | 1.64 | 0.658 |
| **`CE-LCRC v3 Qwen14B (IW-EM)`** | `0.793 / 0.070 (5/20) / 1.34` | **0.752** | **0.068** | 2/20 | **1.46** | **0.833** |

**Adversarial Unsafe-Heavy Shift (`Uniform D_cal → 70% {ACTIVE_CONFLICT, UNANSWERABLE}`, `UtilCost`):**

| Target $\alpha$ | Backbone | `v1.3` `NoEM → IW-EM` $L_{\text{CRC}}$ | `v1.4` `NoEM` $L_{\text{CRC}}$ (Cost) | **`v1.4` `IW-EM` $L_{\text{CRC}}$ (Cost)** |
|---:|---|---:|---:|---:|
| `0.05` | `Qwen-7B` | `0.065 → 0.035` | `0.078` (FAIL) (`1.38`) | **`0.038`** (`1.50`) |
| `0.05` | `Dual-7B` | `0.059 → 0.023` | `0.078` (FAIL) (`1.30`) | **`0.034`** (`1.35`) |
| `0.05` | `Qwen-14B` | `0.061 → 0.027` | `0.063` (FAIL) (`1.54`) | **`0.019`** (`1.54`) |
| `0.08` | `Qwen-7B` | `0.114 → 0.056` | `0.147` (FAIL) (`1.46`) | **`0.078`** (`1.42`) |
| `0.08` | `Dual-7B` | `0.114 → 0.047` | `0.147` (FAIL) (`1.39`) | **`0.071`** (`1.32`) |
| `0.08` | `Qwen-14B` | `0.107 → 0.054` | `0.129` (FAIL) (`1.53`) | **`0.049`** (`1.48`) |
| `0.10` | `Qwen-7B` | `0.133 → 0.061` | `0.189` (FAIL) (`1.61`) | `0.105` (`1.44`) |
| `0.10` | `Dual-7B` | `0.129 → 0.051` | `0.182` (FAIL) (`1.51`) | **`0.091`** (`1.35`) |
| `0.10` | `Qwen-14B` | `0.136 → 0.062` | `0.154` (FAIL) (`1.53`) | **`0.071`** (`1.51`) |

### 4f. Real End-to-End Top-$K$ ($K \in \{2, 4, 6\}$) Multi-Passage Retrieval (`v14_topk_ltt_report.json`)

| $K$ | `v1.3` Acc / $L_{\text{CRC}}$ / Cost | `v1.4` Non-Unans Frontier Recall@2 (BGE) | `v1.4` ArgF1 | `v1.4` Acc | `v1.4` $L_{\text{CRC}}$ (`>0.10`) | `v1.4` Cost (CCost) | `v1.4` AnsRt |
|---:|---|---:|---:|---:|---:|---:|---:|
| `K=2` | `0.667 / 0.041 / 1.70` | — *(original pair)* | 0.495 | 0.673 | `0.075` (`0/20`) | `1.86` (`2.09`) | 0.686 |
| `K=4` | `0.496 / 0.070 / 2.63` | `59.6%` (`54.5%`) | 0.400 | 0.555 | `0.087` (`5/20`) | `2.45` (`2.68`) | 0.578 |
| `K=6` | `0.504 / 0.065 / 2.61` | `55.4%` (`54.5%`) | 0.393 | 0.564 | `0.083` (`1/20`) | `2.43` (`2.65`) | 0.609 |

---

## 5. Remaining Open Action Items Before Public Release

1. **Phase 3 (Human Annotation — Offline / Non-AI):** Have 2 human annotators independently label the blind 150-item sample in `data/benchmarks/realconflict_1000/human_audit_sample_v14.csv` (all 84 `ACTIVE_CONFLICT` items included, gold hidden) to compute Cohen's $\kappa$ before replacing archived `v1.1`/`v1.0` on Hugging Face `dhariwal27/RealConflict-1000`.
2. **Public Hugging Face Sync (User Action):** Upload `v14_full.jsonl` and updated `README.md` to `dhariwal27/RealConflict-1000` (and optional 2-config `DATASET_CARD.md` to `dhariwal27/ScopeConflict-Bench-200`) once human IAA is complete.
3. **Optional Branch Merge:** Merge `v1.4-fixes` into `main` once you have reviewed this report and the recompiled `paper/deco_rag_paper.pdf`.
