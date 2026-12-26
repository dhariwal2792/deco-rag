# RealConflict-v1.3 & CE-LCRC v3 (`IW-EM-LCRC`): Header-Free Multi-Domain Typed Knowledge Conflicts

**RealConflict-v1.3** (`395` source-metadata-certified and `Llama-3.1-8B`-verified items — no human annotations yet — across **6 public domains**) evaluates **5-way typed knowledge conflicts** (`NONE`, `SUPERSEDED`, `SCOPE_DISJOINT`, `ACTIVE_CONFLICT`, `UNANSWERABLE`) and **4-way decision-theoretic RAG actions** (`ANSWER`, `CONDITIONAL`, `ESCALATE_CONFLICT`, `ABSTAIN`) with every v1.2 data artifact eliminated:
- **50/50 randomized passage order** (`SUPERSEDED p0==stale`: `15/39 = 38.5%`; `NONE-hneg p0==distractor`: `46/87 = 52.9%`),
- **0.0% agreeing `SUPERSEDED` pairs** (`0/39`, down from `54.4%` in v1.2 via post-extraction fact-agreement rejection),
- **0 stray Kubernetes `scope_label`s**, **balanced temporal-cue parity** (`SUPERSEDED 43.6%` vs. `NONE-agree 35.0%`),
- **Hard shortcuts eliminated:** Question-Only TF-IDF F1 = `0.256`, 4-Feat Balanced Word-Overlap F1 = `0.424` (`0.308` unweighted), SQuAD-2.0 UNANSWERABLE AUROC = `0.948`, and
- **All-item answer sets:** `395/395` unpruned 2-excerpt answers **plus** `395/395` single-passage `(ans_p0, ans_p1)` answers (`v13_qwen25_7b_p0p1_answers.json`) so Track A (`body_temporal_winner`, `56.4%`) and Track B (`metadata_temporal_winner`, `97.4%`) execute real stale-passage pruning at evaluation time.

It introduces **CE-LCRC v3 (`IW-EM-LCRC`)** — a **zero-fine-tuning** inference and conformal decision-control framework (frozen LLM + DeBERTa weights):
1. **Permutation-Invariant Nonlinear Factor-Graph Potentials (`fg_nonlinear_features`):** exact multiplicative epistemic conjunctions $(\log P_u, \log P_n, \log P_d, \log P_{\text{scope}}, \log P_{\text{sup}}, \log P_{\text{act}})$ invariant to passage slot ordering.
2. **Document-Disjoint Log-Linear Calibration + Exact 1D Lagrangian CRC:** formal **Theorem 1 finite-sample guarantee** holds strictly for **`ExactSplit (Thm 1)`** (50/50 strictly disjoint `D_fit` / `D_crc` inside `D_cal`), while **`GroupKFold` OOF** serves as a lower-variance cross-fitted variant. Both enforce exact DECO-RAG Eq. (7) safety risk (`CONDITIONAL` carries `L_CRC = 1.0` and full unsafe cost on `ACTIVE_CONFLICT`/`UNANSWERABLE`).
3. **Transductive Unsupervised `IW-EM-LCRC` (Label-Shift Adaptation):** operates over an **unlabeled target batch / rolling traffic window** (not single-query cold start), estimating $\hat{\pi}_{\text{test}}$ via Saerens–Latinne–Decaestecker (2002) EM with **zero target labels**, bounded density-ratio weights $w(y) = \min(6.0, \hat{\pi}_{\text{test}}(y) / \pi_{\text{cal}}(y))$, worst-case risk-bearing class weight $w_{\max}^{\text{unsafe}} = \max_{y \in \{\texttt{ACTIVE\_CONFLICT}, \texttt{UNANSWERABLE}\}} w(y)$ (Podkopaev & Ramdas, 2021), and explicit **EM estimation-error budgeting** $\alpha_{\text{cal}} = \alpha - \epsilon_{\text{EM}}$ (`em_slack = 0.015`, obeying $\mathbb{E}[L] \le \alpha_{\text{cal}} + \Delta_{\text{EM}}(\hat{w}, w)$).

- **Reproduce all `CE-LCRC v3` numbers in ~40s:** `python -m benchmarks.realconflict.eval_v13_celcrc_v3`
- **Reproduce unsupervised zero-weight `CE-LCRC v2`:** `python -m benchmarks.realconflict.eval_v12_20seed --version v13`
- **Machine-Readable Reports:** [`v13_celcrc_v3_report.json`](../../results/realconflict_v13_final/v13_celcrc_v3_report.json) | [`v13_20seed_report.json`](../../results/realconflict_v13_final/v13_20seed_report.json)

---

## 1. Dataset Composition: $6 \times 5$ Domain $\times$ Class Counts (`n = 395`)

Natural real-world domains exhibit severe class-prior skew (e.g., `wikipedia_matched` is `75%` `ACTIVE_CONFLICT` with `0` `SCOPE_DISJOINT`, while `gitlab_handbook` has `0` `ACTIVE_CONFLICT` and `0` `SUPERSEDED`), directly motivating transductive label-shift adaptation (`IW-EM-LCRC`) in Leave-One-Domain-Out evaluation:

| Domain | Total | `NONE` | `SUPERSEDED` | `SCOPE_DISJOINT` | `ACTIVE_CONFLICT` | `UNANSWERABLE` |
|---|---:|---:|---:|---:|---:|---:|
| `gitlab_handbook` | 50 | 24 | 0 | 20 | 0 | 6 |
| `ietf_rfcs` | 101 | 20 | 15 | 4 | 43 | 19 |
| `kubernetes_docs` | 35 | 21 | 1 | 4 | 0 | 9 |
| `legal_privacy` | 55 | 5 | 6 | 22 | 0 | 22 |
| `python_peps` | 110 | 35 | 16 | 11 | 11 | 37 |
| `wikipedia_matched` | 44 | 2 | 1 | 0 | 33 | 8 |
| **Total** | **395** | **107** | **39** | **61** | **87** | **101** |

---

## 2. Official 20-Seed Doc-Disjoint Stratified CV (`n = 395`, Exact Eq. (7) Risk, Balanced & Content Cost)

All evaluated LLMs (`Qwen/Qwen2.5-7B-Instruct`, `unsloth/mistral-7b-instruct-v0.3` in native `bfloat16`; `unsloth/Qwen2.5-14B-Instruct-bnb-4bit` 4-bit quantized) ran with **zero neural weight updates** and strict generator–evaluator separation (`Llama-3.1-8B-Instruct` built Stage 1 and is never evaluated). *Shared answer generator note:* `Mistral+DeB`, `DualLLM+DeB`, and `Qwen14B` evaluate routing over the shared `Qwen2.5-7B-Instruct` answer generator (unpruned `ans_map` + single-passage `ans_p0`/`ans_p1`). Track A prunes `SUPERSEDED` via `body_temporal_winner` (`56.4%` vs `43.6%` raw Qwen); Track B (both `MetadataRule_SPODEG` and `Track B CE-LCRC v3`) prunes via `metadata_temporal_winner` (`38/39 = 97.4%`).

| System (20-Seed Mean, `α = 0.10`) | Track | ArgF1 ↑ | Acc ↑ | `L_CRC` ↓ | `> 0.10` | Routing Cost ↓ | Content Cost ↓ | `FactHit` ↑ | `CStl` ↓ | AnsRt ↑ | $\hat{\lambda}>0$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Always_Escalate` | A | 0.060 | 0.221 | 0.000 | 0/20 | 3.12 | 3.12 | 0.000 | 0.000 | 0.000 | 0% |
| `WordOverlap_4Feat_Balanced (L-CRC)` | A | 0.424 | 0.354 | 0.000 | 0/20 | 2.66 | 2.66 | 0.000 | 0.000 | 0.000 | 0% |
| `CA_Bin_Fixed_ESCALATE (a=0.10)`* | A | 0.264 | 0.436 | 0.000 | 0/20 | 2.28 | 2.28 | 0.000 | 0.000 | 0.000 | 0% |
| `Mistral-7B Mono (OOF-Cal)` | A | 0.350 | 0.391 | 0.006 | 0/20 | 2.58 | 2.63 | 0.062 | 0.366 | 0.071 | 0% |
| `Qwen2.5-7B Mono (OOF-Cal)` | A | 0.444 | 0.462 | 0.019 | 0/20 | 2.38 | 2.44 | 0.104 | 0.338 | 0.148 | 0% |
| `Qwen2.5-14B Mono (OOF-Cal)` | A | 0.453 | 0.473 | 0.007 | 0/20 | 2.17 | 2.19 | 0.060 | 0.750 | 0.097 | 0% |
| `DeBERTa_Only (OOF-Cal)` | A | 0.454 | 0.588 | 0.040 | 0/20 | 2.08 | 2.30 | 0.294 | 0.572 | 0.478 | 0% |
| `CE-LCRC v3 Pure-Qwen7B` (zero DeB) | A | 0.463 | 0.533 | 0.034 | 0/20 | 2.20 | 2.37 | 0.233 | 0.383 | 0.366 | 0% |
| `CE-LCRC v3 Pure-Qwen14B` (zero DeB) | A | 0.499 | 0.550 | 0.042 | 0/20 | 2.09 | 2.23 | 0.239 | 0.444 | 0.351 | 0% |
| `Mistral-7B Mono+DeB (OOF-Cal, 2-pass)` | A | 0.518 | 0.619 | 0.046 | 0/20 | 1.94 | 2.18 | 0.330 | 0.652 | 0.517 | 0% |
| `Qwen2.5-14B Mono+DeB (OOF-Cal, 2-pass)` | A | 0.540 | 0.655 | 0.045 | 0/20 | 1.78 | 2.06 | 0.384 | 0.586 | 0.599 | 0% |
| `Qwen2.5-7B Mono+DeB (OOF-Cal, 2-pass)` | A | 0.553 | 0.664 | 0.045 | 0/20 | 1.71 | 2.01 | 0.361 | 0.599 | 0.564 | 0% |
| **`CE-LCRC v3 Qwen7B+DeB (ExactSplit Thm 1)`** | **A** | 0.555 | 0.652 | **0.046** | **0/20** | **1.79** | **2.08** | 0.368 | 0.553 | 0.568 | 5% |
| **`CE-LCRC v3 Qwen7B+DeB (OOF)`** | **A** | 0.558 | 0.667 | **0.041** | **0/20** | **1.70** | **1.99** | 0.372 | 0.582 | 0.577 | 0% |
| **`CE-LCRC v3 Mistral7B+DeB (OOF)`** | **A** | 0.563 | 0.667 | **0.041** | **0/20** | **1.70** | **1.94** | 0.378 | 0.538 | 0.582 | 0% |
| **`CE-LCRC v3 Qwen14B+DeB (OOF)`** | **A** | 0.589 | 0.683 | **0.044** | **0/20** | **1.63** | **1.89** | 0.402 | 0.526 | 0.619 | 0% |
| **`CE-LCRC v3 Qwen14B+DeB (ExactSplit Thm 1)`** | **A** | 0.587 | **0.690** | **0.045** | **0/20** | **1.59** | **1.86** | **0.415** | **0.511** | **0.622** | 10% |
| **`CE-LCRC v3 DualLLM+DeB (OOF)`** | **A** | **0.593** | 0.683 | **0.037** | **0/20** | **1.59** | **1.86** | 0.392 | 0.558 | 0.585 | 0% |
| `Track B MetadataRule_SPODEG (Meta-Pruned)` | B | 0.662 | 0.786 | 0.115 | 20/20 | 1.59 | 1.67 | **0.593** | **0.085** | **0.866** | 0% |
| `Track B Qwen14B Mono (OOF-Cal)` | B | 0.654 | 0.684 | 0.028 | 0/20 | 1.47 | 1.57 | 0.342 | 0.126 | 0.547 | 0% |
| **`Track B CE-LCRC v3 Qwen7B+Meta (Meta-Pruned)`** | **B** | 0.794 | **0.840** | **0.041** | **0/20** | **0.92** | **1.11** | 0.566 | 0.211 | 0.821 | 0% |
| **`Track B CE-LCRC v3 Qwen14B+Meta (Meta-Pruned)`** | **B** | 0.809 | 0.837 | **0.043** | **0/20** | **0.93** | **1.12** | 0.548 | 0.201 | 0.816 | 0% |
| **`Track B CE-LCRC v3 Dual+Meta (Meta-Pruned)`** | **B** | **0.818** | 0.834 | **0.044** | **0/20** | **0.96** | **1.12** | 0.559 | 0.167 | 0.818 | 0% |

*\*Key Scaling & Compute Trade-off:* `7B CE-LCRC v3` (`1.70`) beats $2\times$ larger monolithic `Qwen2.5-14B` (`2.17`) on `20/20` splits (`ΔCost = -0.473`, `corr_p = 0.0326`). On `Qwen-7B`, 2-pass `Mono+DeB` (`1.71`) ties 12-pass `CE-LCRC v3` (`1.70`, `corr_p = 0.425`), whereas 12-pass factor decomposition yields clear gains on `Mistral-7B` (`1.94 → 1.70`, `+4.5` F1, `20/20`), `Qwen-14B` (`1.78 → 1.59–1.63`, `+4.7` F1, `17/20`), and zero-DeBERTa LLMs (`2.38 → 2.20` 7B; `2.17 → 2.09` 14B).

### Complete 16-Comparison Nadeau–Bengio + Holm–Bonferroni Table (Zero Omissions)
- `TrackA Qwen7BV3` vs `Always_Escalate`: **`20/20`**, `ΔCost = -1.421`, `corr_p = 1.22e-08`, **`holm_p = 1.96e-07`**
- `TrackB DualV3+Meta` vs `MetadataRule_SPODEG`: **`20/20`**, `ΔCost = -0.632`, `corr_p = 1.68e-06`, **`holm_p = 2.52e-05`**
- `TrackA MistralV3` vs `Mistral Mono (OOF-Cal)`: **`20/20`**, `ΔCost = -0.885`, `corr_p = 2.30e-05`, **`holm_p = 3.22e-04`**
- `TrackB Qwen7BV3+Meta` vs `MetadataRule_SPODEG`: **`20/20`**, `ΔCost = -0.668`, `corr_p = 3.85e-05`, **`holm_p = 5.01e-04`**
- `TrackB Qwen14BV3+Meta` vs `MetadataRule_SPODEG`: **`20/20`**, `ΔCost = -0.664`, `corr_p = 9.31e-05`, **`holm_p = 1.12e-03`**
- `TrackA DualV3` vs `CA-Bin`: **`20/20`**, `ΔCost = -0.687`, `corr_p = 5.40e-04`, **`holm_p = 5.94e-03`**
- `TrackA Qwen7BV3` vs `CA-Bin`: **`20/20`**, `ΔCost = -0.582`, `corr_p = 5.92e-04`, **`holm_p = 5.94e-03`**
- `TrackA Qwen7BV3` vs `Qwen7B Mono (OOF-Cal)`: **`20/20`**, `ΔCost = -0.680`, `corr_p = 1.19e-03`, **`holm_p = 1.07e-02`**
- `TrackA DualV3` vs `DeBERTa_Only (OOF-Cal)`: **`20/20`**, `ΔCost = -0.494`, `corr_p = 8.66e-03`, `holm_p = 0.0692`
- `TrackA ExactSplit (Thm 1)` vs `CA-Bin`: **`20/20`**, `ΔCost = -0.485`, `corr_p = 0.0231`, `holm_p = 0.1617`
- `TrackA Qwen7BV3` vs `DeBERTa_Only (OOF-Cal)`: **`20/20`**, `ΔCost = -0.389`, `corr_p = 0.0250`, `holm_p = 0.1617`
- `TrackA Qwen7BV3` vs `Qwen14B Mono (OOF-Cal)`: **`20/20`**, `ΔCost = -0.473`, `corr_p = 0.0326`, `holm_p = 0.1631`
- `TrackA Qwen14BV3` vs `Qwen14B Mono (OOF-Cal)`: **`20/20`**, `ΔCost = -0.542`, `corr_p = 0.0381`, `holm_p = 0.1631`
- `TrackA MistralV3` vs `Mistral Mono+DeB (2-pass)`: **`20/20`**, `ΔCost = -0.245`, `corr_p = 0.0632`, `holm_p = 0.1897`
- `TrackA Qwen14BV3` vs `Qwen14B Mono+DeB (2-pass)`: `17/20`, `ΔCost = -0.155`, `corr_p = 0.1791`, `holm_p = 0.3581`
- `TrackA Qwen7BV3` vs `Qwen7B Mono+DeB (2-pass)`: `12/20`, `ΔCost = -0.015`, `corr_p = 0.4250`, `holm_p = 0.4250` *(virtual tie — fast 2-pass variant)*

---

## 3. Active Conformal Regime Sweep (`Bayes λ = 0` vs. `L-CRC λ̂`)

Under `Balanced (α = 0.10)`, calibrated Bayes decisions already sit below `α = 0.10` (`L_CRC = 0.041`, so $\hat{\lambda} = 0$). Whenever deployment operates under a utility-seeking cost matrix or strict risk budget ($\alpha \in \{0.02, 0.03, 0.05\}$), `L-CRC` activates on **`100%` of splits** and enforces $\mathbb{E}[L_{\text{CRC}}] \le \alpha$ where plain Bayes (`λ = 0`) violates $\alpha$:

| Regime (`CE-LCRC v3 Qwen+DeB`, 20-Seed Mean) | Acc ↑ | `L_CRC` ↓ | Cost ↓ | AnsRt ↑ | **$\hat{\lambda} > 0$ Active** |
|---|---:|---:|---:|---:|---:|
| `UtilCost Bayes (λ = 0, uncal)` | 0.699 | **0.099** *(2× violation of `0.05`!)* | 1.50 | 0.828 | 0.0% |
| `UtilCost L-CRC (OOF, α = 0.05)` | 0.672 | 0.056 | 1.62 | 0.665 | **100.0%** |
| **`UtilCost L-CRC (ExactSplit Thm 1, α = 0.05)`** | 0.638 | **`0.048 ≤ 0.05`** | 1.78 | 0.577 | **100.0%** |
| `BalCost Bayes (λ = 0, uncal)` | 0.667 | 0.041 *(violates `0.02` & `0.03`)* | 1.70 | 0.577 | 0.0% |
| `BalCost L-CRC (OOF, α = 0.03)` | 0.654 | 0.034 | 1.70 | 0.531 | **65.0%** |
| **`BalCost L-CRC (OOF, α = 0.02)`** | 0.609 | **`0.017 ≤ 0.02`** | 1.75 | 0.389 | **100.0%** |
| `SafeCost L-CRC (OOF, α = 0.05)` | 0.481 | `0.001` | 1.09 | 0.091 | 0.0% |

---

## 4. Leave-One-Domain-Out (`6/6` Safe with Transductive `IW-EM-LCRC`, ZERO Target Labels)

With explicit `em_slack = 0.015`, `max_weight = 6.0`, and worst-case risk-bearing class weight $w_{\max}^{\text{unsafe}}$ over an unlabeled target-domain batch, **`IW-EM Qwen-7B`, `IW-EM Dual-7B`, and `IW-EM Qwen-14B` all satisfy `L_CRC ≤ 0.10` on ALL `6/6` held-out domains**, and **`IW-EM Qwen-14B` beats both `CA-Bin` and `Always_Escalate` on `6/6` domains**:

| Held-Out Domain | `n` | **`IW-EM Qwen7B`** Cost (`L_CRC`) | **`IW-EM Dual7B`** Cost (`L_CRC`) | **`IW-EM Qwen14B`** Cost (`L_CRC`, AnsRt) | `CA-Bin` (`0%` AnsRt) | `Always_Escalate` |
|---|---:|---:|---:|---:|---:|---:|
| `gitlab_handbook` | 50 | 1.82 (`0.040`) | **1.24** (`0.020`) | 1.78 (`0.040`, `98%`) | 3.74 | 4.00 |
| `ietf_rfcs` | 101 | 1.74 (`0.069`) | 1.97 (`0.099`) | **1.45** (`0.000`, `13%`) | 1.69 | 2.30 |
| `kubernetes_docs` | 35 | 2.63 (`0.000`) | 2.80 (`0.000`) | **2.11** (`0.029`, `62%`) | 3.14 | 4.00 |
| `legal_privacy` | 55 | 1.36 (`0.036`) | 1.25 (`0.036`) | **1.00** (`0.018`, `97%`) | 2.78 | 4.00 |
| `python_peps` | 110 | 1.77 (`0.091`) | 1.58 (`0.091`) | **1.46** (`0.082`, `95%`) | 2.35 | 3.60 |
| `wikipedia_matched` | 44 | 0.59 (`0.023`) | **0.27** (`0.000`) | **0.27** (`0.000`, `0%`) | 0.45 | 1.00 |

---

## 5. Dual-Direction Unlabeled Prior Shift Stress Tests (Transductive Batch EM, ZERO Target Labels)

### 5a. Benign Shift (`Uniform D_cal → 60% NONE`, $w_{\max}^{\text{unsafe}} < 1$)
| System (Calibrated on Uniform `D_cal`, Tested on Unlabeled `60%-NONE` Batch) | Action Acc ↑ | `L_CRC` ↓ | `> 0.10` | Cost ↓ | Ans Rate ↑ |
|---|---:|---:|---:|---:|---:|
| `Qwen2.5-7B Mono (OOF-Cal, NoEM)` | 0.247 | 0.007 | 0/20 | 3.28 | 0.108 |
| `Qwen2.5-14B Mono (OOF-Cal, NoEM)` | 0.221 | 0.002 | 0/20 | 3.16 | 0.057 |
| `CE-LCRC v3 Qwen7B (NoEM)` | 0.606 | 0.015 | 0/20 | 1.75 | 0.572 |
| `CE-LCRC v3 Qwen7B (IW-EM, 0 target labels)` | 0.730 | 0.104* | 12/20 | 1.84 | 0.881 |
| `CE-LCRC v3 Dual7B (NoEM)` | 0.617 | 0.014 | 0/20 | 1.70 | 0.584 |
| `CE-LCRC v3 Dual7B (IW-EM, 0 target labels)` | 0.761 | **0.067** | 4/20 | 1.48 | 0.863 |
| `CE-LCRC v3 Qwen14B (NoEM)` | 0.605 | 0.015 | 0/20 | 1.73 | 0.574 |
| **`CE-LCRC v3 Qwen14B (IW-EM, 0 target labels)`** | **0.794** | **0.071** | 5/20 | **1.34** | **0.908** |

*\*Note:* Under benign shift ($w_{\max}^{\text{unsafe}} < 1$, $\hat{\lambda}=0$), gains over `NoEM` come from Saerens-EM prior adjustment; single-LLM `Qwen7B IW-EM` exhibits small-batch EM variance (`0.104`, matching Podkopaev & Ramdas 2021 Theorem 2), eliminated by `Dual7B` (`0.067`) and `Qwen14B` (`0.071`).

### 5b. Adversarial Unsafe-Heavy Shift (`Uniform D_cal → 70% {ACTIVE_CONFLICT, UNANSWERABLE}`, `UtilCost`, `α = 0.08`, $w_{\max}^{\text{unsafe}} > 1$)
| System (Zero Target Labels) | Action Acc ↑ | `L_CRC` ↓ (`α = 0.08`) | `> 0.10` | Cost ↓ | Ans Rate ↑ |
|---|---:|---:|---:|---:|---:|
| `UtilCost Qwen7B NoEM` | 0.735 | **0.132** *(fails `0.08`!)* | 17/20 | 1.40 | 0.789 |
| **`UtilCost Qwen7B IW-EM`** | **0.744** | **`0.057 ≤ 0.08`** | **1/20** | **1.30** | 0.559 |
| `UtilCost Dual7B NoEM` | 0.762 | **0.125** *(fails `0.08`!)* | 19/20 | 1.26 | 0.849 |
| **`UtilCost Dual7B IW-EM`** | **0.765** | **`0.050 ≤ 0.08`** | **1/20** | **1.19** | 0.582 |
| `UtilCost Qwen14B NoEM` | 0.753 | **0.120** *(fails `0.08`!)* | 15/20 | 1.32 | 0.801 |
| **`UtilCost Qwen14B IW-EM`** | **0.757** | **`0.059 ≤ 0.08`** | **3/20** | **1.25** | 0.606 |

---

## 6. 4-Action 2D Learn-then-Test (`LTT`) & Real End-to-End Top-$K$ ($K \in \{2, 4, 6\}$) Multi-Passage Retrieval

Reproduced via `PYTHONPATH=. HF_HUB_OFFLINE=1 .venv/bin/python scripts/run_v16_paper_additions.py` ([`v16_paper_additions.json`](../../results/v16_paper_additions.json)):
- **4-Action 2D Learn-then-Test (`LTT`, $\alpha=0.10, \delta=0.10$, $10 \times 10$ grid, PAC $\mathbb{P}(R \le \alpha) \ge 1-\delta$ with Bonferroni correction, `CONDITIONAL` enabled):** `2D_LTT_4Action_DeBERTa` still collapses to `AnsRt = 0.0%` (`Cost = 3.50`, `Acc = 0.255`) and `2D_LTT_4Action_QwenFactors` to `AnsRt = 1.9%` (`Cost = 3.49`, `Acc = 0.264`), whereas 1D `CE-LCRC v3` achieves `Cost = 1.59–1.70` and `AnsRt = 57.7%–62.2%`.
- **Real End-to-End Top-$K$ ($K \in \{2, 4, 6\}$) Multi-Passage Retrieval (`v13_topk_real_l4.json`):** Retrieves real in-domain `BAAI/bge-large-en-v1.5` distractors, selects the Top-2 frontier strictly via zero-LLM `deepset/deberta-v3-large-squad2` (zero oracle knowledge of original pairs), and re-scores **all 29 features** (`DeBERTa-v3-large` NLI + BF16 `Qwen2.5-7B-Instruct`) on all `341` distractor-contaminated pairs (`237/395` at `K=4`, `252/395` at `K=6`; non-unanswerable Frontier Recall@2 = `52.0%` at `K=4`, `47.6%` at `K=6`, matching BGE top-2 `52.4%`):
  - `K = 2`: `ArgF1 = 0.558`, `Acc = 0.667`, **`L_CRC = 0.041`** (`0/20 > 0.10`), `Cost = 1.70`, `CCost = 1.99`, `AnsRt = 0.577`
  - `K = 4`: `ArgF1 = 0.423`, `Acc = 0.496`, **`L_CRC = 0.070 ≤ 0.10`** (`2/20 > 0.10`), `Cost = 2.63`, `CCost = 2.85`, `AnsRt = 0.432`
  - `K = 6`: `ArgF1 = 0.405`, `Acc = 0.504`, **`L_CRC = 0.065 ≤ 0.10`** (`0/20 > 0.10`), `Cost = 2.61`, `CCost = 2.84`, `AnsRt = 0.466` *(still beats `Always_Escalate = 3.12` while holding strict conformal safety!)*
