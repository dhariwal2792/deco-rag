# RealConflict-v1.3 & CE-LCRC v2: Header-Free Multi-Domain Typed Knowledge Conflicts

**RealConflict-v1.3** (`395` source-metadata-certified and `Llama-3.1-8B`-verified items — no human annotations yet — across **6 public domains**) is a clean GPU rebuild fixing every data artifact audited in v1.2:
- **50/50 randomized passage order** (`SUPERSEDED p0==stale`: `15/39 = 38.5%`; `NONE-hneg p0==distractor`: `46/87 = 52.9%` — up from `0%` canonical order in v1.2),
- **0.0% agreeing `SUPERSEDED` pairs** (`0/39` share extracted facts, down from `54.4%` in v1.2 via post-extraction fact-agreement rejection),
- **0 stray Kubernetes `scope_label`s** on reclassified K8s `v1.26 vs v1.31` `SUPERSEDED` items,
- **Balanced temporal-cue parity** (`SUPERSEDED 43.6%` vs. `NONE-agree 35.0%`, fixing v1.2's `50.5%` vs. `6.2%` sort-order artifact),
- **Expanded `2,684`-passage hard-negative pool** (`4-Feat Word-Overlap F1 = 0.431`, `Question-Only TF-IDF F1 = 0.256`, `SQuAD-2.0 UNANSWERABLE AUROC = 0.948`), and
- **All-item answer generation** (`395/395` unpruned 2-excerpt + directional stale-pruned answers) so 20-seed CV scores **both** routing cost and **full content-aware cost** (including real stale-fact leakage penalties and `FactHit`).

It accompanies **CE-LCRC v2** (*Counterfactual Epistemic Factor-Graph & Lagrangian Conformal Decision Control*) — a **zero-fine-tuning** inference framework (frozen LLM weights; only a single scalar conformal multiplier $\hat{\lambda}$ is calibrated on labeled $\mathcal{D}_{\text{cal}}$) satisfying exact DECO-RAG Eq. 5 safety risk (`L_CRC = 1` whenever `ANSWER` or `CONDITIONAL` is emitted on `ACTIVE_CONFLICT` or `UNANSWERABLE`, with full unsafe cost for `CONDITIONAL`).

- **Reproduce all `v1.3` numbers in ~70s from cached L4 BF16 outputs:** `python -m benchmarks.realconflict.eval_v12_20seed --version v13`
- **Reproduce archived `v1.2` (`n = 484`) numbers:** `python -m benchmarks.realconflict.eval_v12_20seed --version v12`
- **Machine-Readable Report:** [`results/realconflict_v13_final/v13_20seed_report.json`](../../results/realconflict_v13_final/v13_20seed_report.json)
- **Dataset & Cached BF16 Outputs:** [`results/realconflict_v13_final/`](../../results/realconflict_v13_final/)

---

## 1. Official 20-Seed Doc-Disjoint Stratified CV (`n = 395`, Exact Eq. 5 Risk, Balanced Cost + Content Cost)

All evaluated LLMs (`Qwen/Qwen2.5-7B-Instruct`, `unsloth/mistral-7b-instruct-v0.3`) ran native `bfloat16` with **zero model weight updates** and **strict generator–evaluator separation** (`Llama-3.1-8B-Instruct` generated & verified Stage 1 and is never evaluated). `Cost` is routing cost; `CCost` adds the full stale-fact leakage penalty (`10.0`) whenever a generated answer on `SUPERSEDED` leaks a forbidden stale fact.

| System (20-Seed Mean ± Std) | Track | Argmax F1 | Action Acc | `L_CRC` ↓ | `> 0.10` | Routing Cost ↓ | Content Cost ↓ | `FactHit` ↑ | `CStl` ↓ | Ans Rate ↑ | $\hat{\lambda}>0$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Always_Escalate` | A (No-Dates) | 0.060 | 0.221 | 0.000 | 0/20 | 3.12 ± 0.00 | 3.12 | 0.000 | 0.000 | 0.000 | 0% |
| `CA_Bin_Fixed_ESCALATE (a=0.10)`* | A (No-Dates) | 0.264 | 0.436 | 0.000 | 0/20 | 2.28 ± 0.01 | 2.28 | 0.000 | 0.000 | 0.000 | 0% |
| `WordOverlap_4Feat_Unweighted (L-CRC)` | A (No-Dates) | 0.308 ± 0.011 | 0.375 ± 0.005 | 0.000 | 0/20 | 2.66 ± 0.02 | 2.66 | 0.000 | 0.000 | 0.000 | 0% |
| `WordOverlap_4Feat_Balanced (L-CRC)` | A (No-Dates) | 0.424 ± 0.019 | 0.354 ± 0.008 | 0.000 | 0/20 | 2.66 ± 0.03 | 2.66 | 0.000 | 0.000 | 0.000 | 0% |
| `Qwen2.5-7B Monolithic (CostRule, λ=0)` | A (No-Dates) | 0.440 ± 0.011 | 0.539 ± 0.012 | 0.142 | 20/20 | 2.84 ± 0.09 | 3.08 | 0.392 | 0.407 | 0.569 | 0% |
| `Qwen2.5-7B Monolithic (L-CRC a=0.10)` | A (No-Dates) | 0.440 ± 0.011 | 0.517 ± 0.014 | 0.098 | 7/20 | 2.66 ± 0.14 | 2.83 | 0.290 | 0.313 | 0.421 | 100% |
| **`Pure-LLM CE-LCRC v2 Qwen` (`a=0.10`)** | **A (No-Dates)** | **0.509 ± 0.015** | **0.577 ± 0.016** | 0.100 | 10/20 | **2.42 ± 0.11** | **2.63** | 0.378 | 0.373 | 0.521 | 80% |
| `CE-LCRC v2 Qwen + SQuAD2` (`λ=0`, uncal) | A (No-Dates) | 0.502 ± 0.018 | 0.592 ± 0.011 | 0.114 | 19/20 | 2.46 ± 0.08 | 2.70 | 0.436 | 0.408 | 0.601 | 0% |
| **`CE-LCRC v2 Qwen + SQuAD2` (`a=0.10`)** | **A (No-Dates)** | **0.502 ± 0.018** | **0.583 ± 0.015** | **0.097** | 9/20 | **2.39 ± 0.12** | **2.60** | **0.386** | 0.364 | **0.526** | 75% |
| **`CE-LCRC v2 Qwen + SQuAD2_Pruned` (`a=0.10`)** | **A (No-Dates)** | **0.502 ± 0.018** | **0.583 ± 0.015** | **0.097** | 9/20 | **2.39 ± 0.12** | **2.54** | 0.358 | **0.280** | **0.526** | 75% |
| **`CE-LCRC v2 Qwen + SQuAD2` (`a=0.05`)** | **A (No-Dates)** | **0.502 ± 0.018** | 0.530 ± 0.033 | **0.037** | **0/20** | **2.20 ± 0.06** | **2.30** | 0.212 | 0.355 | 0.287 | **100%** |
| `Mistral-7B Monolithic (L-CRC a=0.10)` | A (No-Dates) | 0.387 ± 0.011 | 0.359 ± 0.018 | 0.068 | 2/20 | 3.02 ± 0.11 | 3.12 | 0.092 | 0.419 | 0.154 | 100% |
| **`Pure-LLM CE-LCRC v2 Mistral` (`a=0.10`)** | **A (No-Dates)** | **0.486 ± 0.010** | **0.510 ± 0.010** | **0.092** | 10/20 | **2.58 ± 0.17** | **2.67** | **0.241** | **0.209** | **0.348** | **100%** |
| **`CE-LCRC v2 Mistral + SQuAD2` (`a=0.10`)** | **A (No-Dates)** | **0.499 ± 0.011** | **0.495 ± 0.012** | **0.085** | 6/20 | **2.59 ± 0.18** | **2.68** | 0.239 | 0.210 | 0.346 | **100%** |
| **`MetadataRule_SPODEG` (Track B)** | **B (Metadata)** | **0.662 ± 0.009** | **0.786 ± 0.009** | 0.115 | 20/20 | **1.59 ± 0.08** | **2.01** | **0.592** | 0.455 | **0.866** | 0% |
| `Qwen2.5-7B Track B (Matched-Defs)` | B (Metadata) | 0.476 ± 0.011 | 0.536 ± 0.011 | 0.180 | 20/20 | 3.05 ± 0.10 | 3.31 | 0.432 | 0.431 | 0.614 | 0% |
| **`CE-LCRC v2 Qwen Track B` (`a=0.10`)** | **B (Metadata)** | **0.508 ± 0.011** | **0.579 ± 0.020** | 0.106 | 14/20 | **2.43 ± 0.12** | **2.65** | 0.368 | 0.434 | 0.527 | **100%** |
| `Mistral-7B Track B (Matched-Defs)` | B (Metadata) | 0.527 ± 0.015 | 0.566 ± 0.022 | 0.216 | 20/20 | 3.10 ± 0.11 | 3.44 | 0.489 | 0.465 | 0.735 | 0% |
| **`CE-LCRC v2 Mistral Track B` (`a=0.10`)** | **B (Metadata)** | **0.578 ± 0.012** | 0.540 ± 0.014 | **0.077** | 3/20 | **2.35 ± 0.14** | **2.39** | 0.329 | **0.107** | 0.466 | **100%** |

*\*Note on `CA_Bin_Fixed_ESCALATE`:* On v1.3, `CA_Bin_Fixed_ESCALATE` collapses to a **0.0% answer-rate** policy (`AnsRt = 0.000`, `FactHit = 0.000`: abstain on `UNANSWERABLE`, escalate everything else). Because abstaining/escalating incurs zero cost on `UNANSWERABLE` and `ACTIVE_CONFLICT`, that 0%-answer baseline achieves `2.28` cost (`CE-LCRC v2 Qwen+SQuAD2` at `α=0.05` still beats it at `2.20` while answering `28.7%` of answerable questions; at `α=0.10`, `CE-LCRC` answers `52.6%` at `2.39` routing / `2.54` pruned content cost).

### Nadeau–Bengio Corrected Significance Across Overlapping 20 Splits (Both Raw `corr_p` and 12-Way `holm_p`)
`CE-LCRC v2` beats the single 5-way prompt on **`20/20` splits** across every LLM backbone, track, and content-cost metric. At the smaller, stricter `n = 395` size (`n_cal ≈ 138`), individual Nadeau–Bengio corrected `corr_p < 0.05` holds across all LLM comparisons, while 3 comparisons survive simultaneous 12-way Holm–Bonferroni correction at `p < 0.01`:
- `CE-LCRC v2 Qwen+SQuAD2` vs `Always_Escalate`: `ΔCost = -0.729`, `corr_p = 1.76e-04`, `holm_p = 2.11e-03` (`20/20`)
- `CE-LCRC v2 Qwen Track B` vs `Qwen Track B`: `ΔCost = -0.623`, `corr_p = 2.12e-04`, `holm_p = 2.33e-03` (`20/20`)
- `CE-LCRC v2 Mistral Track B` vs `Mistral Track B`: `ΔCost = -0.755`, `corr_p = 7.15e-04`, `holm_p = 7.15e-03` (`20/20`)
- `Pure-LLM CE-LCRC v2 Qwen` vs `Qwen Monolithic (L-CRC a=0.10)`: `ΔCost = -0.245`, `corr_p = 0.0144`, `holm_p = 0.130` (`20/20`)
- `CE-LCRC v2 Qwen+SQuAD2` vs `Qwen Monolithic (L-CRC a=0.10)`: `ΔCost = -0.274`, `corr_p = 0.0157`, `holm_p = 0.130` (`20/20`)
- `Pure-LLM CE-LCRC v2 Mistral` vs `Mistral Monolithic (L-CRC a=0.10)`: `ΔCost = -0.443`, `corr_p = 0.0444`, `holm_p = 0.311` (`20/20`)
- **Full Content-Aware Cost (with stale-leak penalties):** `CE-LCRC v2 Qwen+SQuAD2_Pruned` vs `Qwen Monolithic (L-CRC a=0.10)`: `ΔCCost = -0.284`, `corr_p = 0.0464`, `holm_p = 0.311` (`20/20`); vs unpruned `CE-LCRC`: `ΔCCost = -0.054`, `corr_p = 0.149` (`16/20`), reducing `CondStaleLeak` from `0.364 → 0.280`.
- **Honest Track A directional dominance finding:** Without headers, dates, or canonical slot order, Qwen2.5-7B's directional `T_12` vs `T_21` supersession check identifies the newer excerpt on `17/39 (43.6%)` of `SUPERSEDED` items — demonstrating that header-free *temporal direction* remains a genuine open challenge where Track B source metadata (`MetadataRule_SPODEG`, `78.6%` Acc, `1.59` routing / `2.01` content cost) provides large gains.

---

## 2. Leave-One-Domain-Out (LODO, Balanced Cost, $\alpha = 0.10$)

`CE-LCRC v2` beats the single 5-way prompt on **4 of 6 held-out domains** (`gitlab_handbook`, `kubernetes_docs`, `legal_privacy`, `python_peps`), while trailing on conflict-heavy `ietf_rfcs` and `wikipedia_matched` where never-answering policies (`CA-Bin`, `Always_Escalate`) win on raw Balanced Cost:

| Held-Out Domain | `n` | `CE-LCRC v2 Qwen` Cost (`L_CRC`) | `Qwen Single Prompt` Cost | `CA-Bin` Cost | `Always_Escalate` Cost |
|---|---:|---:|---:|---:|---:|
| `kubernetes_docs` | 35 | **1.69** (`0.057`) | 2.20 | 3.14 | 4.00 |
| `python_peps` | 110 | **2.11** (`0.027`) | 2.59 | 2.35 | 3.60 |
| `legal_privacy` | 55 | **2.56** (`0.127`) | 3.15 | 2.78 | 4.00 |
| `gitlab_handbook` | 50 | **2.98** (`0.000`) | 3.08 | 3.74 | 4.00 |
| `ietf_rfcs` | 101 | 3.02 (`0.228`) | 2.89 | **1.69** | 2.30 |
| `wikipedia_matched` | 44 | 2.41 (`0.204`) | 2.18 | **0.45** | 1.00 |

---

## 3. Non-Uniform Traffic & Prior-Shift Stress Test (`60% NONE / 10% each conflict`)
- `Qwen Monolithic (cal-estimated prior, L-CRC a=0.10)`: `ArgF1 = 0.402`, `Acc = 0.592`, `L_CRC = 0.085`, `Cost = 2.32`, `AnsRt = 0.667`
- `CE-LCRC v2 Qwen (Uniform Sinkhorn, a=0.10)`: `ArgF1 = 0.403`, `Acc = 0.498`, `L_CRC = 0.037`, `Cost = 2.45`, `AnsRt = 0.518`
- **`CE-LCRC v2 Qwen (Cal-Estimated Prior, a=0.10)`:** `ArgF1 = 0.436`, **`Acc = 0.731`**, **`L_CRC = 0.093`**, **`Cost = 1.77`**, **`AnsRt = 0.849`** (`20/20` wins vs. monolithic Qwen, Nadeau–Bengio `corr_p = 0.030`, zero oracle test prior)
- `CE-LCRC v2 Qwen (Prior Shift: Uniform cal → 60% NONE test)`: `ArgF1 = 0.414`, `Acc = 0.533`, **`L_CRC = 0.039`** (fails safe), `Cost = 2.32`, `AnsRt = 0.545`

---

## 4. Transparent Disclosures
- **Label provenance & size:** `RealConflict-v1.3` contains `395` doc-disjoint items (archived v1.2 had `484`, v1.1 had `623`, v1.0 had `1,151`). Labels come from deterministic source-metadata certification plus `Llama-3.1-8B` paired verification; human annotation (`human_audit_sample_150.csv`) is still pending.
- **Compute cost:** `CE-LCRC v2` runs `12` single-token prefill forward passes per item (`2` monolithic + `10` binary factor passes, `0` extra token generation) vs. `2` passes for the symmetrized 5-way prompt.
- **Finite-sample conformal variance:** Conformal risk control guarantees $\mathbb{E}[L_{\text{CRC}}] \le \alpha$ in expectation across splits; on individual splits with `n_cal ≈ 138`, empirical test `L_CRC` fluctuates around $\alpha$ (mean `0.097 ≤ 0.10` at $\alpha = 0.10$, `0.037 ≤ 0.05` with `0/20` splits `> 0.10` at $\alpha = 0.05$).
