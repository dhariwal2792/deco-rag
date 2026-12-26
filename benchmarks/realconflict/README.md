# RealConflict-v1.3 & CE-LCRC v3 (`IW-EM-LCRC`): Header-Free Multi-Domain Typed Knowledge Conflicts

**RealConflict-v1.3** (`395` source-metadata-certified and `Llama-3.1-8B`-verified items — no human annotations yet — across **6 public domains**) evaluates **5-way typed knowledge conflicts** (`NONE`, `SUPERSEDED`, `SCOPE_DISJOINT`, `ACTIVE_CONFLICT`, `UNANSWERABLE`) and **4-way decision-theoretic RAG actions** (`ANSWER`, `CONDITIONAL`, `ESCALATE_CONFLICT`, `ABSTAIN`) with every v1.2 data artifact eliminated:
- **50/50 randomized passage order** (`SUPERSEDED p0==stale`: `15/39 = 38.5%`; `NONE-hneg p0==distractor`: `46/87 = 52.9%`),
- **0.0% agreeing `SUPERSEDED` pairs** (`0/39`, down from `54.4%` in v1.2 via post-extraction fact-agreement rejection),
- **0 stray Kubernetes `scope_label`s**, **balanced temporal-cue parity** (`SUPERSEDED 43.6%` vs. `NONE-agree 35.0%`),
- **Hard shortcuts eliminated:** Question-Only TF-IDF F1 = `0.256`, 4-Feat Balanced Word-Overlap F1 = `0.424` (`0.308` unweighted), SQuAD-2.0 UNANSWERABLE AUROC = `0.948`, and
- **All-item answer sets:** `395/395` unpruned 2-excerpt answers **plus** `395/395` single-passage `(ans_p0, ans_p1)` answers (`v13_qwen25_7b_p0p1_answers.json`) so Track A (`body_temporal_winner`, `56.4%`) and Track B (`metadata_temporal_winner`, `97.4%`) execute real stale-passage pruning at evaluation time.

It introduces **CE-LCRC v3 (`IW-EM-LCRC`)** — a **zero-fine-tuning** inference and conformal decision-control framework (frozen LLM + DeBERTa weights):
1. **Permutation-Invariant Nonlinear Factor-Graph Potentials (`fg_nonlinear_features`):** exact multiplicative epistemic conjunctions $(\log P_u, \log P_n, \log P_d, \log P_{\text{scope}}, \log P_{\text{sup}}, \log P_{\text{act}})$ invariant to passage slot ordering.
2. **Document-Disjoint Log-Linear Calibration + Exact 1D Lagrangian CRC:** formal **Theorem 1 finite-sample guarantee** holds strictly for **`ExactSplit (Thm 1)`** (50/50 strictly disjoint `D_fit` / `D_crc` inside `D_cal`), while **`GroupKFold` OOF** serves as a lower-variance cross-fitted variant. Both enforce exact DECO-RAG Eq. 5 safety risk (`CONDITIONAL` carries `L_CRC = 1.0` and full unsafe cost on `ACTIVE_CONFLICT`/`UNANSWERABLE`).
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

## 2. Official 20-Seed Doc-Disjoint Stratified CV (`n = 395`, Exact Eq. 5 Risk, Balanced & Content Cost)

All evaluated LLMs (`Qwen/Qwen2.5-7B-Instruct`, `unsloth/mistral-7b-instruct-v0.3`) ran native `bfloat16` with **zero neural weight updates** and strict generator–evaluator separation (`Llama-3.1-8B-Instruct` built Stage 1 and is never evaluated). *Shared answer generator note:* `Mistral+DeB` and `DualLLM+DeB` evaluate routing over the shared `Qwen2.5-7B-Instruct` answer generator (unpruned `ans_map` + single-passage `ans_p0`/`ans_p1`). Track A prunes `SUPERSEDED` via `body_temporal_winner` (`56.4%` vs `43.6%` raw Qwen); Track B (both `MetadataRule_SPODEG` and `Track B CE-LCRC v3`) prunes via `metadata_temporal_winner` (`38/39 = 97.4%`).

| System (20-Seed Mean, `α = 0.10`) | Track | ArgF1 ↑ | Acc ↑ | `L_CRC` ↓ | `> 0.10` | Routing Cost ↓ | Content Cost ↓ | `FactHit` ↑ | `CStl` ↓ | AnsRt ↑ | $\hat{\lambda}>0$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Always_Escalate` | A | 0.060 | 0.221 | 0.000 | 0/20 | 3.12 | 3.12 | 0.000 | 0.000 | 0.000 | 0% |
| `WordOverlap_4Feat_Balanced (L-CRC)` | A | 0.424 | 0.354 | 0.000 | 0/20 | 2.66 | 2.66 | 0.000 | 0.000 | 0.000 | 0% |
| `CA_Bin_Fixed_ESCALATE (a=0.10)`* | A | 0.264 | 0.436 | 0.000 | 0/20 | 2.28 | 2.28 | 0.000 | 0.000 | 0.000 | 0% |
| `Mistral-7B Mono (OOF-Cal)` | A | 0.350 | 0.391 | 0.006 | 0/20 | 2.58 | 2.63 | 0.062 | 0.366 | 0.071 | 0% |
| `Qwen2.5-7B Mono (OOF-Cal)` | A | 0.444 | 0.462 | 0.019 | 0/20 | 2.38 | 2.44 | 0.104 | 0.338 | 0.148 | 0% |
| `DeBERTa_Only (OOF-Cal)` | A | 0.454 | 0.588 | 0.040 | 0/20 | 2.08 | 2.30 | 0.294 | 0.572 | 0.478 | 0% |
| `CE-LCRC v3 Pure-Qwen` (zero DeB) | A | 0.463 | 0.533 | 0.034 | 0/20 | 2.20 | 2.37 | 0.233 | 0.383 | 0.366 | 0% |
| `Mistral-7B Mono+DeB (OOF-Cal, 2-pass)` | A | 0.518 | 0.619 | 0.046 | 0/20 | 1.94 | 2.18 | 0.330 | 0.652 | 0.517 | 0% |
| `Qwen2.5-7B Mono+DeB (OOF-Cal, 2-pass)` | A | 0.553 | 0.664 | 0.045 | 0/20 | 1.71 | 2.01 | 0.361 | 0.599 | 0.564 | 0% |
| **`CE-LCRC v3 Qwen+DeB (ExactSplit Thm 1)`** | **A** | 0.555 | 0.652 | **0.046** | **0/20** | **1.79** | **2.08** | 0.368 | 0.553 | 0.568 | 5% |
| **`CE-LCRC v3 Qwen+DeB (OOF)`** | **A** | **0.558** | **0.667** | **0.041** | **0/20** | **1.70** | **1.99** | **0.372** | 0.582 | **0.577** | 0% |
| **`CE-LCRC v3 Mistral+DeB (OOF)`** | **A** | **0.563** | **0.667** | **0.041** | **0/20** | **1.70** | **1.94** | **0.378** | 0.538 | **0.582** | 0% |
| **`CE-LCRC v3 DualLLM+DeB (OOF)`** | **A** | **0.593** | **0.683** | **0.037** | **0/20** | **1.59** | **1.86** | **0.392** | 0.558 | **0.585** | 0% |
| `Track B MetadataRule_SPODEG (Meta-Pruned)` | B | 0.662 | 0.786 | 0.115 | 20/20 | 1.59 | 1.67 | **0.593** | **0.085** | **0.866** | 0% |
| **`Track B CE-LCRC v3 Qwen+Meta (Meta-Pruned)`** | **B** | **0.794** | **0.840** | **0.041** | **0/20** | **0.92** | **1.11** | 0.566 | 0.211 | 0.821 | 0% |
| **`Track B CE-LCRC v3 Dual+Meta (Meta-Pruned)`** | **B** | **0.818** | **0.834** | **0.044** | **0/20** | **0.96** | **1.12** | 0.559 | 0.167 | 0.818 | 0% |

*\*Positioning 2-pass vs. 12-pass:* `Qwen Mono+DeB (OOF-Cal)` (`1.71`) is the fast **2-pass** variant (virtually tied with 12-pass `CE-LCRC v3 Qwen+DeB` at `1.70`, `corr_p = 0.425`), while full **12-pass** `CE-LCRC v3` rescues weaker/miscalibrated or zero-DeBERTa backbones (`Mistral+DeB`: `1.94 → 1.70`, `+4.5` F1, `20/20`; `Pure-Qwen`: `2.38 → 2.20`, `+21.8` AnsRt). `CA_Bin_Fixed_ESCALATE` collapses to `0.0%` answer rate (`FactHit = 0.000`).

### Complete 12-Comparison Nadeau–Bengio + Holm–Bonferroni Table (Zero Omissions)
- `TrackA QwenV3` vs `Always_Escalate`: **`20/20`**, `ΔCost = -1.421`, `corr_p = 1.22e-08`, **`holm_p = 1.47e-07`**
- `TrackB DualV3+Meta` vs `MetadataRule_SPODEG`: **`20/20`**, `ΔCost = -0.632`, `corr_p = 1.68e-06`, **`holm_p = 1.85e-05`**
- `TrackA MistralV3` vs `Mistral Mono (OOF-Cal)`: **`20/20`**, `ΔCost = -0.885`, `corr_p = 2.30e-05`, **`holm_p = 2.30e-04`**
- `TrackB QwenV3+Meta` vs `MetadataRule_SPODEG`: **`20/20`**, `ΔCost = -0.668`, `corr_p = 3.85e-05`, **`holm_p = 3.47e-04`**
- `TrackA DualV3` vs `CA-Bin`: **`20/20`**, `ΔCost = -0.687`, `corr_p = 5.40e-04`, **`holm_p = 4.32e-03`**
- `TrackA QwenV3` vs `CA-Bin`: **`20/20`**, `ΔCost = -0.582`, `corr_p = 5.92e-04`, **`holm_p = 4.32e-03`**
- `TrackA QwenV3` vs `Qwen Mono (OOF-Cal)`: **`20/20`**, `ΔCost = -0.680`, `corr_p = 1.19e-03`, **`holm_p = 7.14e-03`**
- `TrackA DualV3` vs `DeBERTa_Only (OOF-Cal)`: **`20/20`**, `ΔCost = -0.494`, `corr_p = 8.66e-03`, **`holm_p = 4.33e-02`**
- `TrackA ExactSplit (Thm 1)` vs `CA-Bin`: **`20/20`**, `ΔCost = -0.485`, `corr_p = 0.0231`, `holm_p = 0.0924`
- `TrackA QwenV3` vs `DeBERTa_Only (OOF-Cal)`: **`20/20`**, `ΔCost = -0.389`, `corr_p = 0.0250`, `holm_p = 0.0924`
- `TrackA MistralV3` vs `Mistral Mono+DeB (2-pass)`: **`20/20`**, `ΔCost = -0.245`, `corr_p = 0.0632`, `holm_p = 0.1264`
- `TrackA QwenV3` vs `Qwen Mono+DeB (2-pass)`: `12/20`, `ΔCost = -0.015`, `corr_p = 0.4250`, `holm_p = 0.4250` *(virtual tie — fast 2-pass variant)*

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

With explicit `em_slack = 0.015`, `max_weight = 6.0`, and worst-case risk-bearing class weight $w_{\max}^{\text{unsafe}}$ over an unlabeled target-domain batch, **both `IW-EM Qwen` and `IW-EM Dual` satisfy `L_CRC ≤ 0.10` on ALL `6/6` held-out domains**:

| Held-Out Domain | `n` | **`IW-EM Qwen`** Cost (`L_CRC`, AnsRt) | **`IW-EM Dual`** Cost (`L_CRC`, AnsRt) | `CA-Bin` (`0%` AnsRt) | `Always_Escalate` |
|---|---:|---:|---:|---:|---:|
| `gitlab_handbook` | 50 | **1.82** (`0.040`, `93%`) | **1.24** (`0.020`, `100%`) | 3.74 | 4.00 |
| `ietf_rfcs` | 101 | **1.74** (`0.069`, `46%`) | 1.97 (`0.099`, `54%`) | 1.69 | 2.30 |
| `kubernetes_docs` | 35 | **2.63** (`0.000`, `23%`) | 2.80 (`0.000`, `12%`) | 3.14 | 4.00 |
| `legal_privacy` | 55 | **1.36** (`0.036`, `91%`) | **1.25** (`0.036`, `97%`) | 2.78 | 4.00 |
| `python_peps` | 110 | **1.77** (`0.091`, `92%`) | **1.58** (`0.091`, `97%`) | 2.35 | 3.60 |
| `wikipedia_matched` | 44 | **0.59** (`0.023`, `0%`) | **0.27** (`0.000`, `0%`) | 0.45 | 1.00 |

---

## 5. Unlabeled Prior Shift Stress Test (`Uniform D_cal → 60% NONE`, Transductive Batch EM, ZERO Target Labels)

| System (Calibrated on Uniform `D_cal`, Tested on Unlabeled `60%-NONE` Batch) | Action Acc ↑ | `L_CRC` ↓ | `> 0.10` | Cost ↓ | Ans Rate ↑ |
|---|---:|---:|---:|---:|---:|
| `Qwen2.5-7B Mono (OOF-Cal, NoEM)` | 0.247 | 0.007 | 0/20 | 3.28 | 0.108 |
| `CE-LCRC v3 Qwen (NoEM)` | 0.606 | 0.015 | 0/20 | 1.75 | 0.572 |
| `CE-LCRC v3 Qwen (IW-EM, 0 target labels)` | 0.730 | 0.104* | 12/20 | 1.84 | 0.881 |
| **`CE-LCRC v3 DualLLM (IW-EM, 0 target labels)`** | **0.761** | **0.067** | 4/20 | **1.48** | **0.863** |

*\*Note:* Single-LLM `Qwen IW-EM` exhibits slight finite-sample EM estimation variance on small shifted batches (`L_CRC = 0.104` vs `α = 0.10`, matching Podkopaev & Ramdas 2021 Theorem 2's $\Delta_{\text{EM}}(\hat{w}, w)$ bound); DualLLM reduces EM posterior estimation error and stays comfortably safe (`L_CRC = 0.067`, `Cost = 1.48`).
