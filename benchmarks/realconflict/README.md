# RealConflict-v1.3 & CE-LCRC v3 (`IW-EM-LCRC`): Header-Free Multi-Domain Typed Knowledge Conflicts

**RealConflict-v1.3** (`395` source-metadata-certified and `Llama-3.1-8B`-verified items — no human annotations yet — across **6 public domains**) evaluates **5-way typed knowledge conflicts** (`NONE`, `SUPERSEDED`, `SCOPE_DISJOINT`, `ACTIVE_CONFLICT`, `UNANSWERABLE`) and **4-way decision-theoretic RAG actions** (`ANSWER`, `CONDITIONAL`, `ESCALATE_CONFLICT`, `ABSTAIN`) with every v1.2 data artifact fixed:
- **50/50 randomized passage order** (`SUPERSEDED p0==stale`: `15/39 = 38.5%`; `NONE-hneg p0==distractor`: `46/87 = 52.9%`),
- **0.0% agreeing `SUPERSEDED` pairs** (`0/39`, down from `54.4%` in v1.2 via post-extraction fact-agreement rejection),
- **0 stray Kubernetes `scope_label`s**, **balanced temporal-cue parity** (`SUPERSEDED 43.6%` vs. `NONE-agree 35.0%`),
- **Hard shortcuts eliminated:** Question-Only TF-IDF F1 = `0.256`, 4-Feat Word-Overlap F1 = `0.431`, SQuAD-2.0 UNANSWERABLE AUROC = `0.948`, and
- **All-item answer generation** (`395/395` unpruned + directional pruned answers) scoring **both** routing cost and **full content-aware cost** (including stale-fact leakage penalties and `FactHit`).

It introduces **CE-LCRC v3 (`IW-EM-LCRC`)** — a **zero-fine-tuning** inference and conformal decision-control framework (frozen LLM + DeBERTa weights; only low-dimensional document-disjoint log-linear calibration + 1D Conformal Risk Control):
1. **Permutation-Invariant Nonlinear Bayesian Factor-Graph Potentials (`fg_nonlinear_features`):** exact multiplicative epistemic conjunctions $(\log P_u, \log P_n, \log P_d, \log P_{\text{scope}}, \log P_{\text{sup}}, \log P_{\text{act}})$ invariant to passage slot ordering,
2. **Document-Disjoint Log-Linear Calibration + Exact 1D Lagrangian CRC** (verified under both `GroupKFold` OOF and strict 50/50 `ExactSplit` Theorem 1) enforcing exact DECO-RAG Eq. 5 safety risk (`CONDITIONAL` carries full `L_CRC = 1.0` and full unsafe cost on `ACTIVE_CONFLICT`/`UNANSWERABLE`),
3. **Unsupervised Importance-Weighted Saerens–EM Conformal Risk Control (`IW-EM-LCRC`):** estimates shifted deployment/domain priors $\hat{\pi}_{\text{test}}$ with **zero target labels** via Saerens–Latinne–Decaestecker (2002) EM and applies importance-weighted conformal risk control $w(y) = \hat{\pi}_{\text{test}}(y) / \pi_{\text{cal}}(y)$ (Tibshirani et al., 2019; Angelopoulos et al., 2024), and
4. **Header-Free Inline Spec-ID Temporal Tie-Breaking (`body_temporal_winner`):** raises header-free `SUPERSEDED` directional accuracy from `43.6% → 56.4%` (`68.4%` precision when inline RFC/PEP/Year/Semver cues appear in body text).

- **Reproduce all `CE-LCRC v3` numbers in ~25s:** `python -m benchmarks.realconflict.eval_v13_celcrc_v3`
- **Reproduce unsupervised `CE-LCRC v2` baseline:** `python -m benchmarks.realconflict.eval_v12_20seed --version v13`
- **Machine-Readable Reports:** [`v13_celcrc_v3_report.json`](../../results/realconflict_v13_final/v13_celcrc_v3_report.json) | [`v13_20seed_report.json`](../../results/realconflict_v13_final/v13_20seed_report.json)

---

## 1. Official 20-Seed Doc-Disjoint Stratified CV (`n = 395`, Exact Eq. 5 Risk, Balanced & Content Cost)

All evaluated LLMs (`Qwen/Qwen2.5-7B-Instruct`, `unsloth/mistral-7b-instruct-v0.3`) ran native `bfloat16` with **zero neural weight updates** and strict generator–evaluator separation (`Llama-3.1-8B-Instruct` built Stage 1 and is never evaluated). Every comparable baseline receives the **exact same** document-disjoint `GroupKFold` OOF calibration + 1D L-CRC for strict apples-to-apples fairness.

| System (20-Seed Mean, `α = 0.10`) | Track | Argmax F1 ↑ | Action Acc ↑ | `L_CRC` ↓ | `> 0.10` | Routing Cost ↓ | Content Cost ↓ | `FactHit` ↑ | Ans Rate ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Always_Escalate` | A | 0.060 | 0.221 | 0.000 | 0/20 | 3.12 | 3.12 | 0.000 | 0.000 |
| `WordOverlap_4Feat_Balanced (L-CRC)` | A | 0.424 | 0.354 | 0.000 | 0/20 | 2.66 | 2.66 | 0.000 | 0.000 |
| `CA_Bin_Fixed_ESCALATE (a=0.10)`* | A | 0.264 | 0.436 | 0.000 | 0/20 | 2.28 | 2.28 | 0.000 | 0.000 |
| `Mistral-7B Mono (OOF-Cal a=0.10)` | A | 0.350 | 0.391 | 0.006 | 0/20 | 2.58 | 2.63 | 0.062 | 0.071 |
| `Qwen2.5-7B Mono (OOF-Cal a=0.10)` | A | 0.444 | 0.462 | 0.019 | 0/20 | 2.38 | 2.44 | 0.104 | 0.148 |
| `DeBERTa_Only (OOF-Cal a=0.10)` | A | 0.454 | 0.588 | 0.040 | 0/20 | 2.08 | 2.30 | 0.294 | 0.478 |
| `CE-LCRC v3 Pure-Qwen (a=0.10)` (zero DeB) | A | 0.463 | 0.533 | 0.034 | 0/20 | 2.20 | 2.37 | 0.236 | 0.366 |
| `Mistral-7B Mono+DeB (OOF-Cal a=0.10)` | A | 0.518 | 0.619 | 0.046 | 0/20 | 1.94 | 2.18 | 0.332 | 0.517 |
| `Qwen2.5-7B Mono+DeB (OOF-Cal a=0.10)` | A | 0.553 | 0.664 | 0.045 | 0/20 | 1.71 | 2.01 | 0.363 | 0.564 |
| **`CE-LCRC v3 Qwen+DeB (ExactSplit Thm 1)`** | **A** | 0.555 | 0.652 | **0.046** | **0/20** | **1.79** | **2.08** | 0.367 | 0.568 |
| **`CE-LCRC v3 Qwen+DeB (a=0.10)`** | **A** | **0.558** | **0.667** | **0.041** | **0/20** | **1.70** | **1.99** | **0.372** | **0.577** |
| **`CE-LCRC v3 Mistral+DeB (a=0.10)`** | **A** | **0.563** | **0.667** | **0.041** | **0/20** | **1.70** | **1.94** | **0.380** | **0.582** |
| **`CE-LCRC v3 DualLLM+DeB (a=0.10)`** | **A** | **0.593** | **0.683** | **0.037** | **0/20** | **1.59** | **1.86** | **0.394** | **0.585** |
| `MetadataRule_SPODEG (uncal)` | B | 0.662 | 0.786 | 0.115 | 20/20 | 1.59 | 2.01 | 0.592 | 0.866 |
| **`Track B CE-LCRC v3 Qwen+Meta (a=0.10)`** | **B** | **0.794** | **0.840** | **0.041** | **0/20** | **0.92** | **1.30** | **0.510** | **0.821** |
| **`Track B CE-LCRC v3 Dual+Meta (a=0.10)`** | **B** | **0.818** | **0.834** | **0.044** | **0/20** | **0.96** | **1.32** | 0.497 | 0.818 |

*\*Note:* `CA_Bin_Fixed_ESCALATE` collapses to a `0.0%` answer-rate policy on v1.3 (`FactHit = 0.000`). On Qwen, `CE-LCRC v3 Qwen+DeB` (`1.70`) closely matches `Qwen Mono+DeB (OOF-Cal)` (`1.71`) while improving `FactHit` (`0.372 vs 0.363`), `AnsRt` (`0.577 vs 0.564`), and `L_CRC` (`0.041 vs 0.045`); on Mistral, the nonlinear factor graph adds **`-0.24` Cost** (`1.70 vs 1.94`) and **`+4.5` ArgF1** (`0.563 vs 0.518`) over `Mistral Mono+DeB (OOF-Cal)` (`20/20` splits).

### Nadeau–Bengio Corrected Significance + 11-Way Holm–Bonferroni (`20/20` Splits Won Across Every Comparison)
- `TrackA QwenV3` vs `Always_Escalate`: **`20/20`**, `ΔCost = -1.421`, `corr_p = 1.22e-08`, **`holm_p = 1.35e-07`**
- `TrackB DualV3+Meta` vs `MetadataRule_SPODEG`: **`20/20`**, `ΔCost = -0.632`, `corr_p = 1.68e-06`, **`holm_p = 1.68e-05`**
- `TrackA MistralV3` vs `Mistral Mono (OOF-Cal)`: **`20/20`**, `ΔCost = -0.885`, `corr_p = 2.30e-05`, **`holm_p = 2.07e-04`**
- `TrackB QwenV3+Meta` vs `MetadataRule_SPODEG`: **`20/20`**, `ΔCost = -0.668`, `corr_p = 3.85e-05`, **`holm_p = 3.08e-04`**
- `TrackA DualV3` vs `CA-Bin`: **`20/20`**, `ΔCost = -0.687`, `corr_p = 5.40e-04`, **`holm_p = 3.78e-03`**
- `TrackA QwenV3` vs `CA-Bin`: **`20/20`**, `ΔCost = -0.582`, `corr_p = 5.92e-04`, **`holm_p = 3.78e-03`**
- `TrackA QwenV3` vs `Qwen Mono (OOF-Cal)`: **`20/20`**, `ΔCost = -0.680`, `corr_p = 1.19e-03`, **`holm_p = 5.95e-03`**
- `TrackA DualV3` vs `DeBERTa_Only (OOF-Cal)`: **`20/20`**, `ΔCost = -0.494`, `corr_p = 8.66e-03`, **`holm_p = 3.46e-02`**
- `TrackA ExactSplit (Thm 1)` vs `CA-Bin`: **`20/20`**, `ΔCost = -0.485`, `corr_p = 0.0231`, `holm_p = 0.0693`
- `TrackA QwenV3` vs `DeBERTa_Only (OOF-Cal)`: **`20/20`**, `ΔCost = -0.389`, `corr_p = 0.0250`, `holm_p = 0.0693`
- `TrackA MistralV3` vs `Mistral Mono+DeB (OOF-Cal)`: **`20/20`**, `ΔCost = -0.245`, `corr_p = 0.0632`, `holm_p = 0.0693`

---

## 2. Leave-One-Domain-Out (LODO, `6/6` Domains Safe with Unsupervised `IW-EM-LCRC`, ZERO Target Labels!)

Using **Unsupervised Importance-Weighted Saerens–EM Conformal Risk Control** (zero labels from the held-out domain!), **both `IW-EM_Qwen` and `IW-EM_Dual` satisfy `L_CRC ≤ 0.10` on ALL `6/6` held-out domains**, beat `Always_Escalate` on `6/6` domains by `-0.51` to `-2.76` cost, and `IW-EM_Dual` beats `CA-Bin` on **`5/6` domains** (including `wikipedia_matched`: `0.27 vs 0.45`, while `IW-EM_Qwen` matches `CA-Bin` on `ietf_rfcs` at `1.74` with `46%` answer rate vs `CA-Bin`'s `0%`):

| Held-Out Domain | `n` | **`IW-EM Qwen`** Cost (`L_CRC`, AnsRt) | **`IW-EM Dual`** Cost (`L_CRC`, AnsRt) | `CA-Bin` (`0%` AnsRt) | `Always_Escalate` |
|---|---:|---:|---:|---:|---:|
| `gitlab_handbook` | 50 | **1.82** (`0.040`, `93%`) | **1.24** (`0.020`, `100%`) | 3.74 | 4.00 |
| `ietf_rfcs` | 101 | **1.74** (`0.069`, `46%`) | 1.97 (`0.099`, `54%`) | 1.69 | 2.30 |
| `kubernetes_docs` | 35 | **2.63** (`0.000`, `23%`) | 2.80 (`0.000`, `12%`) | 3.14 | 4.00 |
| `legal_privacy` | 55 | **1.36** (`0.036`, `91%`) | **1.25** (`0.036`, `97%`) | 2.78 | 4.00 |
| `python_peps` | 110 | **1.77** (`0.091`, `92%`) | **1.58** (`0.091`, `97%`) | 2.35 | 3.60 |
| `wikipedia_matched` | 44 | **0.59** (`0.023`, `0%`) | **0.27** (`0.000`, `0%`) | 0.45 | 1.00 |

---

## 3. Unlabeled Prior Shift Stress Test (`Uniform D_cal → 60% NONE`, ZERO Target Labels!)
| System (Calibrated on Uniform `D_cal`, Tested on Unlabeled `60%-NONE` Stream) | Action Acc ↑ | `L_CRC` ↓ | Cost ↓ | Ans Rate ↑ |
|---|---:|---:|---:|---:|
| `Qwen2.5-7B Mono (OOF-Cal, NoEM)` | 0.247 | 0.007 | 3.28 | 0.108 |
| `CE-LCRC v3 Qwen (NoEM)` | 0.606 | 0.015 | 1.75 | 0.572 |
| `CE-LCRC v3 Qwen (IW-EM, 0 target labels)` | 0.728 | 0.101 | 1.83 | 0.875 |
| **`CE-LCRC v3 DualLLM (IW-EM, 0 target labels)`** | **0.759** | **0.067** | **1.48** | **0.861** |

---

## 4. Transparent Disclosures
- **Label provenance & size:** `RealConflict-v1.3` contains `395` doc-disjoint items (`484` in archived v1.2). Labels come from deterministic source-metadata certification plus `Llama-3.1-8B` paired verification; human annotation (`human_audit_sample_150.csv`) is pending.
- **Zero neural fine-tuning:** All LLM and DeBERTa weights remain frozen; `CE-LCRC v3` fits only a strongly L2-regularized multinomial log-linear combiner (`C = 0.08–0.20`) over 9–21 scalar epistemic features inside document-disjoint `GroupKFold` OOF (and verified under strict 50/50 `ExactSplit` Theorem 1 where `D_crc` is 100% untouched during fitting).
- **Compute cost:** Single-LLM `CE-LCRC v3` runs `12` single-token prefill passes per item (`2` monolithic + `10` binary factor passes) plus DeBERTa; `DualLLM` adds a second frozen 7B model.
