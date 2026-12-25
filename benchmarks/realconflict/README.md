# RealConflict-v1.2 & CE-LCRC v2: Header-Free Multi-Domain Typed Knowledge Conflicts

**RealConflict-v1.2** (`484` source-metadata-certified and `Llama-3.1-8B`-verified items — no human annotations yet — across **6 public domains**) evaluates **5-way typed knowledge conflicts** (`NONE`, `SUPERSEDED`, `SCOPE_DISJOINT`, `ACTIVE_CONFLICT`, `UNANSWERABLE`) and **4-way decision-theoretic RAG actions** (`ANSWER`, `CONDITIONAL`, `ESCALATE_CONFLICT`, `ABSTAIN`) under **20-seed joint `(domain, conflict_type)` document-disjoint cross-validation** (`0` shared documents across splits on every seed) and **Leave-One-Domain-Out (LODO)** evaluation.

It accompanies **CE-LCRC v2** (*Counterfactual Epistemic Factor-Graph & Lagrangian Conformal Decision Control*) — a **zero-fine-tuning** inference framework (frozen LLM weights; only a single scalar conformal multiplier $\hat{\lambda}$ is calibrated on labeled $\mathcal{D}_{\text{cal}}$) combining:
1. **Atomic Binary Factor Decomposition** ($A_1, A_2, K_{\text{raw}}, K_{\text{scoped}}, S, T$) + **LLM Counterfactual Scope-Invariance Drop** ($\Delta_{\text{scope}}^{\text{LLM}}$),
2. **Unsupervised Sinkhorn-Knopp Marginal Debiasing**,
3. **Unit-Weight Log-Linear Product of Experts**, and
4. **Exact 1D Lagrangian Conformal Decision Control (`L-CRC`)** satisfying exact DECO-RAG Eq. 5 safety risk (`L_CRC = 1` whenever `ANSWER` or `CONDITIONAL` is emitted on `ACTIVE_CONFLICT` or `UNANSWERABLE`, with full unsafe cost for `CONDITIONAL`).

- **Reproduce all numbers in ~80s from cached A100 outputs:** `python -m benchmarks.realconflict.eval_v12_20seed`
- **Machine-Readable Report:** [`results/realconflict_v12_final/v12_20seed_report.json`](../../results/realconflict_v12_final/v12_20seed_report.json)
- **Dataset & Cached BF16 Outputs:** [`results/realconflict_v12_final/`](../../results/realconflict_v12_final/)

---

## 1. Official 20-Seed Doc-Disjoint Stratified CV (`n = 484`, Exact Eq. 5 Risk, Balanced Cost)

All evaluated LLMs (`Qwen/Qwen2.5-7B-Instruct`, `unsloth/mistral-7b-instruct-v0.3`) ran native `bfloat16` with **zero model weight updates** and **strict generator–evaluator separation** (`Llama-3.1-8B-Instruct` generated & verified Stage 1 and is never evaluated).

| System (20-Seed Mean ± Std) | Track | Argmax F1 | Action Acc | `L_CRC` ↓ | `> 0.10` | Exp. Cost ↓ | Ans Rate ↑ | $\hat{\lambda}>0$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Always_Escalate` | A (No-Dates) | 0.060 | 0.205 | 0.000 | 0/20 | 3.18 ± 0.00 | 0.000 | 0% |
| `CA_Bin_Fixed_ESCALATE (a=0.10)` | A (No-Dates) | 0.252 | 0.372 | 0.000 | 0/20 | 2.53 ± 0.01 | 0.000 | 0% |
| `WordOverlap_4Feat_Unweighted (L-CRC)` | A (No-Dates) | 0.420 ± 0.010 | 0.319 ± 0.008 | 0.003 | 0/20 | 2.89 ± 0.03 | 0.005 | 0% |
| `WordOverlap_4Feat_Balanced (L-CRC)`* | A (No-Dates) | 0.488 ± 0.015 | 0.310 ± 0.008 | 0.002 | 0/20 | 2.85 ± 0.03 | 0.005 | 0% |
| `Qwen2.5-7B Monolithic (CostRule, λ=0)` | A (No-Dates) | 0.452 ± 0.016 | 0.586 ± 0.013 | 0.105 | 11/20 | 2.44 ± 0.13 | 0.668 | 0% |
| `Qwen2.5-7B Monolithic (L-CRC a=0.10)` | A (No-Dates) | 0.452 ± 0.016 | 0.542 ± 0.012 | 0.080 | 0/20 | 2.47 ± 0.05 | 0.522 | 100% |
| **`Pure-LLM CE-LCRC v2 Qwen` (`a=0.10`)** | **A (No-Dates)** | **0.486 ± 0.019** | **0.592 ± 0.018** | **0.064** | **0/20** | **2.17 ± 0.05** | **0.565** | **100%** |
| `CE-LCRC v2 Qwen + SQuAD2` (`λ=0`, uncal) | A (No-Dates) | 0.488 ± 0.019 | 0.649 ± 0.014 | 0.076 | 1/20 | 2.00 ± 0.12 | 0.702 | 0% |
| **`CE-LCRC v2 Qwen + SQuAD2` (`a=0.10`)** | **A (No-Dates)** | **0.488 ± 0.019** | **0.619 ± 0.017** | **0.058** | **0/20** | **2.02 ± 0.04** | **0.588** | **100%** |
| **`CE-LCRC v2 Qwen + SQuAD2` (`a=0.05`)** | **A (No-Dates)** | **0.488 ± 0.019** | 0.546 ± 0.015 | **0.036** | **0/20** | 2.16 ± 0.04 | 0.386 | **100%** |
| `Mistral-7B Monolithic (L-CRC a=0.10)` | A (No-Dates) | 0.367 ± 0.012 | 0.424 ± 0.018 | 0.124 | 16/20 | 3.13 ± 0.11 | 0.448 | 100% |
| **`Pure-LLM CE-LCRC v2 Mistral` (`a=0.10`)** | **A (No-Dates)** | **0.489 ± 0.011** | **0.534 ± 0.015** | **0.082** | 3/20 | **2.43 ± 0.08** | **0.511** | **100%** |
| **`CE-LCRC v2 Mistral + SQuAD2` (`a=0.10`)** | **A (No-Dates)** | **0.489 ± 0.012** | **0.578 ± 0.010** | **0.096** | 7/20 | **2.35 ± 0.12** | **0.644** | **100%** |
| **`MetadataRule_SPODEG` (Track B)** | **B (Metadata)** | **0.692 ± 0.010** | **0.806 ± 0.008** | 0.094 | 3/20 | **1.39 ± 0.07** | **0.887** | 0% |
| `Qwen2.5-7B Track B (Matched-Defs)` | B (Metadata) | 0.512 ± 0.009 | 0.575 ± 0.010 | 0.133 | 20/20 | 2.62 ± 0.11 | 0.676 | 0% |
| **`CE-LCRC v2 Qwen Track B` (`a=0.10`)** | **B (Metadata)** | **0.553 ± 0.012** | **0.603 ± 0.010** | **0.070** | **0/20** | **2.13 ± 0.09** | 0.587 | **100%** |
| `Mistral-7B Track B (Matched-Defs)` | B (Metadata) | 0.497 ± 0.009 | 0.605 ± 0.010 | 0.188 | 20/20 | 2.78 ± 0.09 | 0.780 | 0% |
| **`CE-LCRC v2 Mistral Track B` (`a=0.10`)** | **B (Metadata)** | **0.621 ± 0.012** | **0.666 ± 0.010** | **0.096** | 7/20 | **1.98 ± 0.08** | **0.741** | **100%** |

*\*Note on lexical geometry:* Class-weighted `WordOverlap_4Feat` achieves `0.488` type F1 (matching `CE-LCRC v2`'s `0.488`, and up to `0.500` with stronger regularization `C=1.5`), though under the conformal decision rule it collapses to `0.5%` answer rate and `2.85` cost (vs. `CE-LCRC v2`'s `58.8%` answer rate and `2.02` cost).

### Nadeau-Bengio Corrected Significance Across Overlapping 20 Splits (Holm-Bonferroni Corrected)
Using the Nadeau & Bengio (2003) corrected resampled t-test (accounting for test-item overlap across the 20 seeds) with Holm-Bonferroni correction:
- `CE-LCRC v2 Qwen+SQuAD2` vs `Qwen Monolithic (L-CRC a=0.10)`: `ΔCost = -0.446`, `p_corr = 2.96e-07`, `p_Holm = 2.07e-06` (`20/20` seeds)
- `Pure-LLM CE-LCRC v2 Qwen` vs `Qwen Monolithic (L-CRC a=0.10)`: `ΔCost = -0.297`, `p_corr = 2.55e-04`, `p_Holm = 5.09e-04` (`20/20` seeds)
- `CE-LCRC v2 Qwen+SQuAD2` vs `CA-Bin (ESCALATE)`: `ΔCost = -0.509`, `p_corr = 1.50e-07`, `p_Holm = 1.20e-06` (`20/20` seeds)
- `CE-LCRC v2 Qwen+SQuAD2` vs `WordOverlap_4Feat_Balanced (L-CRC)`: `ΔCost = -0.831`, `p_corr = 3.76e-10`, `p_Holm = 3.38e-09` (`20/20` seeds)
- `CE-LCRC v2 Qwen+SQuAD2` vs `Always_Escalate`: `ΔCost = -1.162`, `p_corr = 3.82e-14`, `p_Holm = 3.82e-13` (`20/20` seeds)
- `Pure-LLM CE-LCRC v2 Mistral` (`-0.700`, `p_Holm = 2.74e-04`) and `CE-LCRC v2 Mistral+SQuAD2` (`-0.783`, `p_Holm = 1.84e-04`) vs `Mistral (L-CRC a=0.10)` (`20/20` seeds)
- **Conformal payoff:** Calibrating $\hat{\lambda}$ (`λ > 0` in `20/20` seeds) cuts `CE-LCRC v2 Qwen+SQuAD2` test `L_CRC` from `0.076` (`1/20` seeds `> 0.10`) to `0.058` (`0/20` seeds `> 0.10`) for only `+0.02` Balanced Cost (`2.00 → 2.02`).

---

## 2. Leave-One-Domain-Out (LODO, Balanced Cost, $\alpha = 0.10$)

`CE-LCRC v2` beats the single 5-way prompt on **5 of 6 held-out domains** (losing slightly on Wikipedia), while on the two conflict-heavy domains (`ietf_rfcs`, `wikipedia_matched`) never-answering policies (`CA-Bin`, `Always_Escalate`) still score lower raw Balanced Cost:

| Held-Out Domain | `n` | `CE-LCRC v2 Qwen` Cost (`L_CRC`) | `Qwen Single Prompt` Cost | `CA-Bin` Cost | `Always_Escalate` Cost |
|---|---:|---:|---:|---:|---:|
| `kubernetes_docs` | 80 | **1.64** (`0.025`) | 2.64 | 2.98 | 4.00 |
| `legal_privacy` | 53 | **1.89** (`0.057`) | 2.34 | 3.04 | 4.00 |
| `python_peps` | 109 | **2.12** (`0.046`) | 2.81 | 2.58 | 3.56 |
| `gitlab_handbook` | 58 | **2.33** (`0.000`) | 2.57 | 3.74 | 4.00 |
| `ietf_rfcs` | 116 | 2.66 (`0.181`) | 2.73 | **2.07** | 2.48 |
| `wikipedia_matched` | 68 | 2.44 (`0.191`) | 2.35 | **0.96** | 1.59 |

---

## 3. Non-Uniform Traffic & Prior-Shift Stress Test (`60% NONE / 10% each conflict`)
- `Qwen Monolithic (cal-estimated prior, L-CRC a=0.10)`: `ArgF1 = 0.434`, `Acc = 0.649`, `L_CRC = 0.083`, `Cost = 2.06`, `AnsRt = 0.766`
- `CE-LCRC v2 Qwen (Uniform Sinkhorn, a=0.10)`: `ArgF1 = 0.400`, `Acc = 0.581`, `L_CRC = 0.027`, `Cost = 2.06`, `AnsRt = 0.644`
- `CE-LCRC v2 Qwen (Cal-Estimated Prior, a=0.10)`: `ArgF1 = 0.427`, `Acc = 0.668`, `L_CRC = 0.073`, `Cost = 1.95`, `AnsRt = 0.788`
- `CE-LCRC v2 Qwen (Prior Shift: Uniform cal → 60% NONE test)`: `ArgF1 = 0.404`, `Acc = 0.548`, **`L_CRC = 0.024`** (fails safe), `Cost = 2.17`, `AnsRt = 0.564`
- **Honest verdict:** **No statistically significant difference** between Cal-Estimated-Prior `CE-LCRC v2` and monolithic `Qwen` under 60%-NONE traffic (`13/20` seeds, Nadeau-Bengio `p_corr = 0.319`); under uncalibrated prior shift (`Uniform cal → 60% NONE`), `CE-LCRC v2` remains strictly safe (`L_CRC = 0.024 ≤ 0.10`) at lower answer rate (`0.564`).

---

## 4. Transparent Disclosures & Known Artifacts in the Cached 484-Item Set
- **Label provenance & size:** `RealConflict-v1.2` contains `484` items (archived v1.0 had `1,151`, v1.1 had `623`). Labels come from deterministic source-metadata certification plus `Llama-3.1-8B` paired verification; `human_audit_sample_150.csv` has not yet been annotated by humans.
- **Compute cost:** `CE-LCRC v2` runs `12` single-token prefill forward passes per item (`2` monolithic + `10` binary factor passes, `0` extra token generation) vs. `2` passes for the symmetrized 5-way prompt.
- **Temporal-cue selection artifact:** In this cached 484-item artifact, `SUPERSEDED` pairs were drawn before `NONE-agree` from a temporal-cue-sorted pool, leaving `2/32` (`6.2%`) `NONE-agree` items with a temporal/version cue vs. `52/103` (`50.5%`) `SUPERSEDED` items (fixed via random pre-split shuffling in `build_v12_full_candidates.py` for the next rebuild).
- **Routing vs. Content Cost Note:** `Exp. Cost` in the 20-seed tables above is **routing decision cost** (`cost_mat[pred_action][true_type]`) because the cached A100 output only stores generated answers on 310/484 items (`run_v12_full_a100.py` has been updated to generate answers on all items in the next rebuild so 20-seed CV includes stale-leak generation penalties).
- **Kubernetes role inversion & metadata baseline note:** `13` reclassified Kubernetes `v1.26 vs v1.31` `SUPERSEDED` items in this cached artifact have old/new reference facts swapped and still carry `native_status="active"` / `scope_label="Kubernetes v1.26"` vs. `"v1.31"` (causing `_metadata_rule_trackB` to predict `SCOPE_DISJOINT` on those 13 items; fixed in `build_v12_full_candidates.py` for the next rebuild, along with 50/50 passage-order randomization and post-extraction fact-agreement filtering).
