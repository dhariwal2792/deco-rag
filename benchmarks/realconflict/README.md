# RealConflict-v1.4 & CE-LCRC v3 (`IW-EM-LCRC`): Header-Free Multi-Domain Typed Knowledge Conflicts

**RealConflict-v1.4** (`455` source-metadata-certified and audited items across **6 public domains**, `242` connected document components — **2-annotator human IAA pending** via blind [`human_audit_sample_v14.csv`](../../data/benchmarks/realconflict_1000/human_audit_sample_v14.csv)) evaluates **5-way typed knowledge conflicts** (`NONE`, `SUPERSEDED`, `SCOPE_DISJOINT`, `ACTIVE_CONFLICT`, `UNANSWERABLE`) and **4-way decision-theoretic RAG actions** (`ANSWER`, `CONDITIONAL`, `ESCALATE_CONFLICT`, `ABSTAIN`) with the `v1.3` IETF formatting/length giveaway eliminated:
- **Zero formatting/length/overlap giveaways on all reliable domains** ([`v14_giveaway_report.json`](../../results/realconflict_v14_final/v14_giveaway_report.json), `AUROC ≤ 0.65` limit):
  - `ietf_rfcs` (`n=161`, 40 conflicts vs. 121 non-conflicts): formatting `0.6411` (`char_ngram 0.5393`), length `0.5378`, word overlap `0.6295` (**PASS**; median RFC length `892` chars for `ACTIVE_CONFLICT` vs. `908` for `NONE`, up from `243` in `v1.3`).
  - `python_peps` (`n=110`): formatting `0.4683`, length `0.5877`, word overlap `0.5583` (**PASS**).
  - `wikipedia_matched` (`n=44`): flagged `reliable=false` (`n_neg = 11 < 15`, low non-conflict sample size).
- **Substantive IETF conflicts + 63 editorial `NONE` pairs** ([`v14_repair_log.json`](../../results/realconflict_v14_final/v14_repair_log.json)): dropped 3 non-substantive IETF errata (`v12_act_0014`, `0020`, `0031`), rebuilt 40 kept IETF conflicts using full contiguous RFC paragraphs (rewriting 29 questions so both passages disagree on the question asked), repaired 9 non-conflict IETF distractors, and added 63 pure-editorial IETF `NONE` pairs via the identical paragraph extractor.
- **50/50 randomized passage order**, **`0/39` agreeing `SUPERSEDED` pairs**, **0 stray Kubernetes `scope_label`s**, and **all-item (`455/455`) unpruned + single-passage `(ans_p0, ans_p1)` answers** (`v14_qwen25_7b_p0p1_answers.json`).
- **Clean A100 GPU rerun (`33.38 min`, zero cache reuse):** verified `49/49` repaired items differ from `v1.3` across fresh DeBERTa, Qwen-7B, Mistral-7B, and Qwen-14B extractions ([`v14_gpu_timings.json`](../../results/realconflict_v14_final/v14_gpu_timings.json)).

It evaluates **CE-LCRC v3 (`IW-EM-LCRC`)** — a **zero-fine-tuning** inference and conformal decision-control framework (frozen LLM + DeBERTa weights):
1. **Permutation-Invariant Nonlinear Factor-Graph Potentials (`fg_nonlinear_features`):** exact multiplicative epistemic conjunctions $(\log P_u, \log P_n, \log P_d, \log P_{\text{scope}}, \log P_{\text{sup}}, \log P_{\text{act}})$ invariant to passage slot ordering.
2. **Document-Component-Disjoint Log-Linear Calibration + Grouped 1D Lagrangian CRC (`GroupedExactSplit`):** applies grouped-data conformal calibration (Dunn et al., 2022; Lee et al., 2023) over connected document components (`doc_component_ids`, `242` components) on held-out `D_crc` for finite-sample cluster-exchangeable validity, alongside query-level `ExactSplit` and `GroupKFold` OOF. Both enforce exact DECO-RAG Eq. (7) safety risk (`CONDITIONAL` carries `L_CRC = 1.0` and full unsafe cost on `ACTIVE_CONFLICT`/`UNANSWERABLE`).
3. **Transductive Unsupervised `IW-EM-LCRC` (Label-Shift Adaptation):** operates over an **unlabeled target batch / rolling traffic window** via Saerens–Latinne–Decaestecker (2002) EM with **zero target labels**, capped weights $w(y) = \min(6.0, \hat{\pi}_{\text{test}}(y) / \pi_{\text{cal}}(y))$, worst-case risk-bearing class weight $w_{\max}^{\text{unsafe}}$ (Podkopaev & Ramdas, 2021), and a **fixed heuristic slack margin** $\alpha_{\text{cal}} = \alpha - 0.015$ (not a formal finite-sample guarantee under estimated, capped weights).

- **Reproduce all `RealConflict-v1.4` numbers (~2 min CPU):**
  ```bash
  PYTHONPATH=. .venv/bin/python -m benchmarks.realconflict.eval_v13_celcrc_v3 --out-dir results/realconflict_v14_final --prefix v14
  ```
- **Machine-Readable Reports:** [`v14_celcrc_v3_report.json`](../../results/realconflict_v14_final/v14_celcrc_v3_report.json) | [`v14_topk_ltt_report.json`](../../results/realconflict_v14_final/v14_topk_ltt_report.json) | [`v14_giveaway_report.json`](../../results/realconflict_v14_final/v14_giveaway_report.json) | Full changelog & `v1.3` vs. `v1.4` audit: [`results/V14_CHANGES_AND_FULL_REPORT.md`](../../results/V14_CHANGES_AND_FULL_REPORT.md) *(archived `v1.3` report remains untouched in [`v13_celcrc_v3_report.json`](../../results/realconflict_v13_final/v13_celcrc_v3_report.json))*.

---

## 1. Dataset Composition: $6 \times 5$ Domain $\times$ Class Counts (`n = 455`)

| Domain | Total | `NONE` | `SUPERSEDED` | `SCOPE_DISJOINT` | `ACTIVE_CONFLICT` | `UNANSWERABLE` |
|---|---:|---:|---:|---:|---:|---:|
| `gitlab_handbook` | 50 | 24 | 0 | 20 | 0 | 6 |
| `ietf_rfcs` | 161 | 83 | 15 | 4 | 40 | 19 |
| `kubernetes_docs` | 35 | 21 | 1 | 4 | 0 | 9 |
| `legal_privacy` | 55 | 5 | 6 | 22 | 0 | 22 |
| `python_peps` | 110 | 35 | 16 | 11 | 11 | 37 |
| `wikipedia_matched` | 44 | 2 | 1 | 0 | 33 | 8 |
| **Total** | **455** | **170** | **39** | **61** | **84** | **101** |

---

## 2. Official 20-Seed Doc-Disjoint Stratified CV (`n = 455`, Exact Eq. (7) Risk, Balanced & Content Cost)

All evaluated LLMs (`Qwen/Qwen2.5-7B-Instruct`, `unsloth/mistral-7b-instruct-v0.3` in native `bfloat16`; `unsloth/Qwen2.5-14B-Instruct-bnb-4bit` 4-bit quantized) ran on an A100-80GB GPU with **zero neural weight updates** and strict generator–evaluator separation. *Shared answer generator note:* `Mistral+DeB`, `DualLLM+DeB`, and `Qwen14B` evaluate routing over the shared `Qwen2.5-7B-Instruct` answer generator (unpruned + single-passage `ans_p0`/`ans_p1`). Track A prunes `SUPERSEDED` via `body_temporal_winner` (`22/39 = 56.4%` vs. `16/39 = 41.0%` raw Qwen); Track B prunes via `metadata_temporal_winner` (`38/39 = 97.4%`).

| System (20-Seed Mean, `α = 0.10`) | Track | ArgF1 ↑ | Acc ↑ | `L_CRC` ↓ | Clust `L` ↓ | `> 0.10` | Routing Cost ↓ | Content Cost ↓ | `FactHit` ↑ | `CStl` ↓ | AnsRt ↑ | $\hat{\lambda}>0$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Always_Escalate` | A | 0.060 | 0.184 | 0.000 | 0.000 | 0/20 | 3.27 | 3.27 | 0.000 | 0.000 | 0.000 | 0% |
| `WordOverlap_4Feat_Balanced (L-CRC)` | A | 0.357 | 0.289 | 0.001 | 0.001 | 0/20 | 2.91 | 2.91 | 0.000 | 0.000 | 0.000 | 0% |
| `CA_Bin_Fixed_ESCALATE (a=0.10)` | A | 0.262 | 0.388 | 0.008 | 0.008 | 0/20 | 2.52 | 2.53 | 0.041 | 0.044 | 0.051 | 0% |
| `Mistral-7B Mono (OOF-Cal)` | A | 0.332 | 0.448 | 0.086 | 0.117 | 7/20 | 2.84 | 2.92 | 0.321 | 0.325 | 0.397 | 10% |
| `DeBERTa_Only (OOF-Cal)` | A | 0.418 | 0.533 | 0.080 | 0.089 | 0/20 | 2.47 | 2.65 | 0.323 | 0.530 | 0.450 | 20% |
| `Qwen2.5-7B Mono (OOF-Cal)` | A | 0.416 | 0.582 | 0.079 | 0.091 | 0/20 | 2.29 | 2.44 | 0.437 | 0.339 | 0.546 | 5% |
| `Qwen2.5-14B Mono (OOF-Cal)` | A | 0.479 | 0.636 | 0.112 | 0.157 | 17/20 | 2.19 | 2.42 | 0.518 | 0.411 | 0.672 | 95% |
| `CE-LCRC v3 Pure-Qwen7B` (zero DeB) | A | 0.431 | 0.604 | 0.068 | 0.082 | 0/20 | 2.15 | 2.31 | 0.474 | 0.340 | 0.614 | 0% |
| `CE-LCRC v3 Pure-Qwen14B` (zero DeB) | A | 0.514 | 0.609 | 0.083 | 0.111 | 7/20 | 2.11 | 2.29 | 0.444 | 0.359 | 0.581 | 80% |
| `Mistral-7B Mono+DeB (OOF-Cal, 2-pass)` | A | 0.461 | 0.584 | 0.075 | 0.093 | 0/20 | 2.21 | 2.40 | 0.404 | 0.517 | 0.542 | 5% |
| `Qwen2.5-14B Mono+DeB (OOF-Cal, 2-pass)` | A | 0.523 | 0.634 | 0.077 | 0.096 | 0/20 | 2.00 | 2.23 | 0.442 | 0.475 | 0.602 | 20% |
| `Qwen2.5-7B Mono+DeB (OOF-Cal, 2-pass)` | A | 0.501 | 0.661 | 0.086 | 0.100 | 3/20 | 1.96 | 2.19 | 0.508 | 0.415 | 0.675 | 10% |
| **`CE-LCRC v3 Qwen7B+DeB (GroupedExact)`** | **A** | 0.478 | 0.586 | **0.049** | **0.054** | **0/20** | 2.07 | 2.25 | 0.371 | 0.431 | 0.507 | **45%** |
| **`CE-LCRC v3 Qwen7B+DeB (ExactSplit)`** | **A** | 0.478 | 0.615 | **0.065** | **0.072** | **0/20** | 2.06 | 2.27 | 0.434 | 0.421 | 0.593 | 0% |
| **`CE-LCRC v3 Qwen14B+DeB (GroupedExact)`** | **A** | 0.544 | 0.558 | **0.043** | **0.053** | **0/20** | 2.07 | 2.19 | 0.293 | 0.354 | 0.400 | **65%** |
| **`CE-LCRC v3 Qwen14B+DeB (ExactSplit)`** | **A** | 0.544 | 0.601 | **0.056** | **0.069** | 1/20 | 1.98 | 2.13 | 0.364 | 0.376 | 0.500 | 40% |
| **`CE-LCRC v3 Mistral7B+DeB (OOF)`** | **A** | 0.503 | 0.642 | **0.062** | **0.075** | **0/20** | 1.89 | 2.05 | 0.453 | 0.399 | 0.600 | 0% |
| **`CE-LCRC v3 Qwen7B+DeB (OOF)`** | **A** | 0.495 | 0.673 | **0.075** | **0.094** | **0/20** | 1.86 | 2.09 | **0.514** | 0.400 | **0.686** | 0% |
| **`CE-LCRC v3 Qwen14B+DeB (OOF)`** | **A** | **0.552** | 0.668 | **0.077** | **0.096** | **0/20** | 1.85 | 2.08 | 0.479 | 0.447 | 0.649 | 10% |
| **`CE-LCRC v3 DualLLM+DeB (OOF)`** | **A** | 0.537 | **0.693** | **0.059** | **0.073** | **0/20** | **1.68** | **1.90** | 0.512 | 0.400 | 0.683 | 0% |
| `Track B NewestOnly (Meta-Pruned)` | B | 0.470 | 0.692 | 0.095 | 0.095 | 6/20 | 2.10 | 2.30 | 0.631 | 0.259 | 0.888 | 0% |
| `Track B ActiveNewest (Meta-Pruned)` | B | 0.502 | 0.692 | 0.099 | 0.099 | 12/20 | 2.12 | 2.24 | 0.644 | **0.154** | 0.888 | 0% |
| `Track B MetadataRule_SPODEG (uncal.)` | B | 0.713 | 0.813 | 0.099 | 0.099 | 12/20 | 1.39 | 1.51 | **0.677** | **0.154** | **0.893** | 0% |
| `Track B Qwen14B Mono (OOF-Cal)` | B | 0.664 | 0.698 | 0.088 | 0.122 | 14/20 | 1.77 | 1.91 | 0.509 | 0.179 | 0.711 | 15% |
| `Track B Qwen7B Mono+DeB+Meta (2-pass)` | B | 0.816 | 0.867 | 0.036 | **0.034** | **0/20** | 0.78 | 1.01 | 0.650 | 0.315 | 0.871 | 0% |
| **`Track B CE-LCRC v3 Qwen7B+Meta`** | **B** | 0.818 | 0.871 | 0.037 | 0.035 | **0/20** | 0.77 | 0.99 | 0.655 | 0.302 | 0.873 | 0% |
| **`Track B CE-LCRC v3 Dual+Meta`** | **B** | 0.841 | 0.868 | 0.044 | 0.047 | **0/20** | 0.81 | 1.01 | 0.657 | 0.243 | 0.879 | 0% |
| `Track B Qwen14B Mono+DeB+Meta (2-pass)` | B | **0.845** | 0.875 | **0.035** | **0.034** | **0/20** | **0.72** | **0.92** | 0.655 | 0.243 | 0.881 | 0% |
| **`Track B CE-LCRC v3 Qwen14B+Meta`** | **B** | 0.840 | **0.876** | 0.036 | 0.036 | **0/20** | 0.73 | **0.92** | 0.655 | 0.238 | 0.882 | 0% |

### Complete 18-Comparison Nadeau–Bengio + Holm–Bonferroni Table (`v1.4`)
- `TrackB Qwen7BV3+Meta` vs `MetadataRule_SPODEG`: **`20/20`**, `corr_p = 2.83e-06`, **`holm_p = 5.10e-05`**
- `TrackB DualV3+Meta` vs `MetadataRule_SPODEG`: **`20/20`**, `corr_p = 2.84e-06`, **`holm_p = 5.10e-05`**
- `TrackA Qwen7BV3` vs `Always_Escalate`: **`20/20`**, `corr_p = 1.33e-05`, **`holm_p = 2.14e-04`**
- `TrackB Qwen14BV3+Meta` vs `MetadataRule_SPODEG`: **`20/20`**, `corr_p = 1.72e-05`, **`holm_p = 2.58e-04`**
- `TrackA MistralV3` vs `Mistral Mono (OOF-Cal)`: **`20/20`**, `corr_p = 4.63e-05`, **`holm_p = 6.49e-04`**
- `TrackA DualV3` vs `CA-Bin`: **`20/20`**, `corr_p = 1.67e-04`, **`holm_p = 2.17e-03`**
- `TrackA DualV3` vs `DeBERTa_Only (OOF-Cal)`: **`20/20`**, `corr_p = 9.36e-04`, **`holm_p = 1.12e-02`**
- `TrackA Qwen7BV3` vs `CA-Bin`: **`20/20`**, `corr_p = 8.40e-03`, `holm_p = 0.0924`
- `TrackA ExactSplit` vs `CA-Bin`: **`20/20`**, `corr_p = 1.33e-02`, `holm_p = 0.1327`
- `TrackA Qwen7BV3` vs `DeBERTa_Only (OOF-Cal)`: **`20/20`**, `corr_p = 1.52e-02`, `holm_p = 0.1363`
- `TrackA Qwen14BV3` vs `Qwen14B Mono (OOF-Cal)`: **`20/20`**, `corr_p = 2.66e-02`, `holm_p = 0.2130`
- `TrackA MistralV3` vs `Mistral Mono+DeB (2-pass)`: **`20/20`**, `corr_p = 5.51e-02`, `holm_p = 0.3853`
- `TrackA Qwen7BV3` vs `Qwen7B Mono (OOF-Cal)`: **`20/20`**, `corr_p = 6.13e-02`, `holm_p = 0.3853`
- `TrackA Qwen7BV3` vs `Qwen14B Mono (OOF-Cal)`: `19/20`, `corr_p = 7.36e-02`, `holm_p = 0.3853`
- `TrackA Qwen14BV3` vs `Qwen14B Mono+DeB (2-pass)`: **`20/20`**, `corr_p = 9.27e-02`, `holm_p = 0.3853`
- `TrackA Qwen7BV3` vs `Qwen7B Mono+DeB (2-pass)`: `17/20`, `corr_p = 0.2212`, `holm_p = 0.6635`
- `TrackB Qwen7BV3+Meta` vs `Qwen7B Mono+DeB+Meta`: `11/20`, `corr_p = 0.4352`, `holm_p = 0.8703`
- `TrackB Qwen14BV3+Meta` vs `Qwen14B Mono+DeB+Meta`: `9/20`, `corr_p = 0.5265`, `holm_p = 0.8703`

---

## 3. Active Conformal Regime Sweep (`GroupedExactSplit` vs. `ExactSplit` vs. Fixed-Sequence LTT)

| Regime (`CE-LCRC v3 Qwen7B+DeB`, 20-Seed Mean) | Acc ↑ | `L_CRC` ↓ | Clust `L` ↓ | `> 0.05` | Cost ↓ | AnsRt ↑ | **$\hat{\lambda} > 0$** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `UtilCost Bayes (λ = 0, uncal)` | 0.686 | **0.149** *(3× violation!)* | 0.177 | 20/20 | 1.63 | 0.881 | 0% |
| `UtilCost L-CRC (Doc-Comp OOF, α = 0.05)` | 0.607 | `0.045 ≤ 0.05` | 0.058 | 8/20 | 1.96 | 0.519 | **100%** |
| `UtilCost L-CRC (ExactSplit, α = 0.05)` | 0.581 | `0.046 ≤ 0.05` | 0.053 | 9/20 | 2.08 | 0.497 | **100%** |
| **`UtilCost L-CRC (GroupedExactSplit, α = 0.05)`** | 0.505 | **`0.018 ≤ 0.05`** | **`0.021 ≤ 0.05`** | **1/20** | 2.45 | 0.289 | **100%** |
| `UtilCost FixedSeq 1D LTT (δ = 0.10, α = 0.05)` | 0.504 | `0.019 ≤ 0.05` | — | 1/20 | 2.46 | 0.287 | — |
| `UtilCost L-CRC (GroupedExactSplit, α = 0.10)` | 0.607 | `0.063 ≤ 0.10` | `0.073 ≤ 0.10` | 11/20 | 1.96 | 0.582 | **100%** |
| `BalCost Bayes (λ = 0, uncal)` | 0.673 | 0.075 | 0.094 | 20/20 | 1.86 | 0.686 | 0% |
| `BalCost L-CRC (Doc-Comp OOF, α = 0.03)` | 0.541 | `0.025 ≤ 0.03` | 0.032 | 2/20 | 2.05 | 0.353 | **100%** |
| `BalCost L-CRC (Doc-Comp OOF, α = 0.02)` | 0.508 | `0.017 ≤ 0.02` | 0.022 | 0/20 | 2.12 | 0.275 | **100%** |

---

## 4. Leave-One-Domain-Out (`NoEM` vs. Transductive `IW-EM-LCRC`, ZERO Target Labels)

Removing the `v1.3` IETF formatting giveaway and adding 63 pure-editorial IETF `NONE` pairs exposes an honest failure mode of unsupervised `IW-EM` on held-out `ietf_rfcs`: `Qwen-7B IW-EM` over-estimates the `NONE` prior and **violates $\alpha=0.10$** (`0.248`, `Cost 2.88`), and `Dual-7B IW-EM` reaches `0.118`; only **`Qwen-14B IW-EM`** holds $L_{\text{CRC}} \le 0.10$ across **all `6/6` held-out domains** (`0.081` on `ietf_rfcs`, `0.045` on `wikipedia_matched`). On `wikipedia_matched`, `NoEM` fails all 3 backbones (`0.227–0.386`) while `IW-EM` restores safety (`0.000–0.045`), with `Dual-7B IW-EM` answering `66.7%` of answerable Wikipedia items (`0.0%` for 7B/14B):

| Held-Out Domain | `n` | `7B` `L_CRC`: `NoEM → IW-EM` (Cost / AnsRt) | `Dual7B` `L_CRC`: `NoEM → IW-EM` (Cost / AnsRt) | **`14B` `L_CRC`: `NoEM → IW-EM` (Cost / AnsRt)** | `CA-Bin` |
|---|---:|---|---|---|---:|
| `gitlab_handbook` | 50 | `0.020 → 0.040` (`2.20` / `0.841`) | `0.000 → 0.020` (**`1.52`** / `0.955`) | `0.020 → 0.020` (`1.84` / `0.886`) | 3.74 |
| `ietf_rfcs` | 161 | `0.130 →` **0.248*** (`2.88` / `0.990`) | `0.093 →` **0.118*** (`1.71` / `0.863`) | `0.087 →` **`0.081`** (`2.30` / `0.451`) | 2.68 |
| `kubernetes_docs` | 35 | `0.029 → 0.029` (**`0.94`** / `0.962`) | `0.029 → 0.029` (**`0.94`** / `0.962`) | `0.000 → 0.057` (`1.37` / `0.923`) | 3.14 |
| `legal_privacy` | 55 | `0.000 → 0.018` (`1.18` / `0.909`) | `0.000 → 0.018` (`1.07` / `0.970`) | `0.018 → 0.018` (**`1.00`** / `0.970`) | 2.78 |
| `python_peps` | 110 | `0.045 → 0.064` (`2.25` / `0.871`) | `0.082 → 0.082` (`2.12` / `0.952`) | `0.036 → 0.073` (**`1.67`** / `0.903`) | 2.31 |
| `wikipedia_matched` | 44 | **`0.273 → 0.000`** (`0.36` / `0.000`) | **`0.227 → 0.000`** (**`0.18`** / `0.667`) | **`0.386 → 0.045`** (`0.73` / `0.000`) | 2.55 |

---

## 5. Dual-Direction Unlabeled Prior Shift Stress Tests (Transductive Batch EM, ZERO Target Labels)

### 5a. Benign Shift (`Uniform D_cal → 60% NONE`, $w_{\max}^{\text{unsafe}} < 1$)
| System (Calibrated on Uniform `D_cal`, Tested on Unlabeled `60%-NONE` Batch) | Action Acc ↑ | `L_CRC` ↓ | `> 0.10` | Cost ↓ | Ans Rate ↑ |
|---|---:|---:|---:|---:|---:|
| `Qwen2.5-7B Mono (OOF-Cal, NoEM)` | 0.580 | 0.040 | 0/20 | 2.07 | 0.576 |
| `Qwen2.5-14B Mono (OOF-Cal, NoEM)` | 0.690 | 0.059 | 0/20 | 1.64 | 0.731 |
| `CE-LCRC v3 Qwen7B (NoEM)` | 0.694 | 0.041 | 0/20 | 1.53 | 0.720 |
| `CE-LCRC v3 Qwen7B (IW-EM, 0 target labels)` | 0.761 | **0.110*** | 13/20 | 1.75 | 0.930 |
| `CE-LCRC v3 Dual7B (NoEM)` | 0.695 | 0.033 | 0/20 | 1.49 | 0.711 |
| `CE-LCRC v3 Dual7B (IW-EM, 0 target labels)` | 0.768 | 0.097 | 9/20 | 1.62 | 0.910 |
| `CE-LCRC v3 Qwen14B (NoEM)` | 0.656 | 0.037 | 0/20 | 1.64 | 0.658 |
| **`CE-LCRC v3 Qwen14B (IW-EM, 0 target labels)`** | **0.752** | **0.068** | 2/20 | **1.46** | **0.833** |

*\*Note:* `Qwen7B IW-EM` (`0.110`, `13/20 > 0.10`, worse cost than `NoEM` `1.53`) confirms the estimated-weights failure mode under benign shift when EM over-estimates the safe prior.

### 5b. Adversarial Unsafe-Heavy Shift (`Uniform D_cal → 70% {ACTIVE_CONFLICT, UNANSWERABLE}`, `UtilCost`, `α ∈ {0.05, 0.08, 0.10}`)
| Target `α` | Backbone | `NoEM` `L_CRC` (Cost) | **`IW-EM` `L_CRC` (Cost)** |
|---:|---|---|---|
| **`0.05`** | `Qwen-7B` / `Dual-7B` / `Qwen-14B` | `0.078` / `0.078` / `0.063` *(all fail!)* (`1.38 / 1.30 / 1.54`) | **`0.038` / `0.034` / `0.019`** *(all $\le 0.05$)* (`1.50 / 1.35 / 1.54`) |
| **`0.08`** | `Qwen-7B` / `Dual-7B` / `Qwen-14B` | `0.147` / `0.147` / `0.129` *(all fail!)* (`1.46 / 1.39 / 1.53`) | **`0.078` / `0.071` / `0.049`** *(all $\le 0.08$)* (`1.42 / 1.32 / 1.48`) |
| **`0.10`** | `Qwen-7B` / `Dual-7B` / `Qwen-14B` | `0.189` / `0.182` / `0.154` *(all fail!)* (`1.61 / 1.51 / 1.53`) | `0.105` / **`0.091`** / **`0.071`** (`1.44 / 1.35 / 1.51`) |

---

## 6. Real End-to-End Top-$K$ ($K \in \{2, 4, 6\}$) Multi-Passage Retrieval (`v14_topk_ltt_report.json`)

Retrieving real in-domain `BAAI/bge-large-en-v1.5` distractors, selecting the Top-2 frontier strictly via zero-LLM `SQuAD-2.0` (`59.6%` non-unanswerable recall at `K=4`, `55.4%` at `K=6` vs. BGE top-2 `54.5%`), and re-scoring all 29 features on all `347` distractor-contaminated pairs:
- `K = 2` *(original pair, no retrieval)*: `ArgF1 = 0.495`, `Acc = 0.673`, `L_CRC = 0.075` (`0/20 > 0.10`), `Cost = 1.86`, `CCost = 2.09`, `AnsRt = 0.686`
- `K = 4`: `ArgF1 = 0.400`, `Acc = 0.555`, mean **`L_CRC = 0.087 ≤ 0.10`** (`5/20 > 0.10`), `Cost = 2.45`, `CCost = 2.68`, `AnsRt = 0.578`
- `K = 6`: `ArgF1 = 0.393`, `Acc = 0.564`, mean **`L_CRC = 0.083 ≤ 0.10`** (`1/20 > 0.10`), `Cost = 2.43`, `CCost = 2.65`, `AnsRt = 0.609` *(beats `Always_Escalate = 3.27` and `CA-Bin = 2.52`)*
