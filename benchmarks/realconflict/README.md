# RealConflict-v1.2 & CE-LCRC v2: Header-Free Multi-Domain Typed Knowledge Conflicts

**RealConflict-v1.2** (`484` strictly verified, AFLite-pruned, zero-header-leak items across **6 public domains**) evaluates **5-way typed knowledge conflicts** (`NONE`, `SUPERSEDED`, `SCOPE_DISJOINT`, `ACTIVE_CONFLICT`, `UNANSWERABLE`) and **4-way decision-theoretic RAG actions** (`ANSWER`, `CONDITIONAL`, `ESCALATE_CONFLICT`, `ABSTAIN`) under **20-seed joint `(domain, conflict_type)` document-disjoint cross-validation** (`0` shared documents across splits on every seed).

It accompanies **CE-LCRC v2** (*Counterfactual Epistemic Factor-Graph & Lagrangian Conformal Decision Control*) — a **100% training-free, zero-fine-tuning** inference framework combining:
1. **Atomic Binary Factor Decomposition** ($A_1, A_2, K_{\text{raw}}, K_{\text{scoped}}, S, T$) + **LLM Counterfactual Scope-Invariance Drop** ($\Delta_{\text{scope}}^{\text{LLM}}$),
2. **Unsupervised Sinkhorn-Knopp Marginal Debiasing** (with prior-aware support for non-uniform deployment traffic),
3. **Unit-Weight Log-Linear Product of Experts**, and
4. **Exact 1D Lagrangian Conformal Decision Control (`L-CRC`)** satisfying exact Eq. 5 safety risk (`L_CRC = 1` whenever `ANSWER` or `CONDITIONAL` is emitted on `ACTIVE_CONFLICT` or `UNANSWERABLE`) with Theorem 1 pointwise monotonicity for both `L_CRC` and `L_full`.

- **Reproduce all numbers in ~60s from cached A100 outputs:** `python -m benchmarks.realconflict.eval_v12_20seed`
- **Machine-Readable 20-Seed Report:** [`results/realconflict_v12_final/v12_20seed_report.json`](../../results/realconflict_v12_final/v12_20seed_report.json)
- **Dataset & Cached BF16 Outputs:** [`results/realconflict_v12_final/`](../../results/realconflict_v12_final/)

---

## Official 20-Seed Doc-Disjoint Stratified CV (`n = 484`, Exact Eq. 5 Risk, Balanced Cost)

All evaluated LLMs (`Qwen/Qwen2.5-7B-Instruct`, `unsloth/mistral-7b-instruct-v0.3`) ran native `bfloat16` with **zero fine-tuning** and **strict generator–evaluator separation** (`Llama-3.1-8B-Instruct` generated & verified Stage 1 and is never evaluated).

| System (20-Seed Mean ± Std) | Track | Argmax F1 | Action Acc | `L_CRC` ↓ | Exp. Cost ↓ | Ans Rate ↑ | $\hat{\lambda}>0$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `Always_Escalate` | A (No-Dates) | 0.060 | 0.205 | 0.000 | 3.18 ± 0.00 | 0.000 | 0% |
| `CA_Bin_Fixed_ESCALATE (a=0.10)` | A (No-Dates) | 0.252 | 0.372 | 0.000 | 2.53 ± 0.01 | 0.000 | 0% |
| `WordOverlap_4Feat (Argmax / L-CRC)` | A (No-Dates) | 0.420 ± 0.010 | 0.319 ± 0.008 | 0.003 | 2.89 ± 0.03 | 0.005 | 0% |
| `Qwen2.5-7B Monolithic (L-CRC a=0.10)` | A (No-Dates) | 0.452 ± 0.016 | 0.542 ± 0.012 | 0.080 ± 0.011 | 2.47 ± 0.05 | 0.522 | 100% |
| **`Pure-LLM CE-LCRC v2 Qwen` (`a=0.10`)** | **A (No-Dates)** | **0.486 ± 0.019** | **0.592 ± 0.018** | **0.064 ± 0.013** | **2.17 ± 0.05** | **0.565** | **100%** |
| **`CE-LCRC v2 Qwen + SQuAD2` (`a=0.10`)** | **A (No-Dates)** | **0.488 ± 0.019** | **0.619 ± 0.017** | **0.058 ± 0.011** | **2.02 ± 0.04** | **0.588** | **100%** |
| **`CE-LCRC v2 Qwen + SQuAD2` (`a=0.05`)** | **A (No-Dates)** | **0.488 ± 0.019** | 0.546 ± 0.015 | **0.036 ± 0.012** | 2.16 ± 0.04 | 0.386 | **100%** |
| `Mistral-7B Monolithic (L-CRC a=0.10)` | A (No-Dates) | 0.367 ± 0.012 | 0.424 ± 0.018 | 0.124 ± 0.027 | 3.13 ± 0.11 | 0.448 | 100% |
| **`Pure-LLM CE-LCRC v2 Mistral` (`a=0.10`)** | **A (No-Dates)** | **0.489 ± 0.011** | **0.534 ± 0.015** | **0.082 ± 0.020** | **2.43 ± 0.08** | **0.511** | **100%** |
| **`CE-LCRC v2 Mistral + SQuAD2` (`a=0.10`)** | **A (No-Dates)** | **0.489 ± 0.012** | **0.578 ± 0.010** | **0.096 ± 0.021** | **2.35 ± 0.12** | **0.644** | **100%** |
| **`MetadataRule_SPODEG` (Track B)** | **B (Metadata)** | **0.692 ± 0.010** | **0.806 ± 0.008** | **0.094 ± 0.006** | **1.39 ± 0.07** | **0.887** | 0% |
| `Qwen2.5-7B Track B (Matched-Defs)` | B (Metadata) | 0.512 ± 0.009 | 0.575 ± 0.010 | 0.133 ± 0.013 | 2.62 ± 0.11 | 0.676 | 0% |
| **`CE-LCRC v2 Qwen Track B` (`a=0.10`)** | **B (Metadata)** | **0.553 ± 0.012** | **0.603 ± 0.010** | **0.070 ± 0.013** | **2.13 ± 0.09** | 0.587 | **100%** |
| `Mistral-7B Track B (Matched-Defs)` | B (Metadata) | 0.497 ± 0.009 | 0.605 ± 0.010 | 0.188 ± 0.013 | 2.78 ± 0.09 | 0.780 | 0% |
| **`CE-LCRC v2 Mistral Track B` (`a=0.10`)** | **B (Metadata)** | **0.621 ± 0.012** | **0.666 ± 0.010** | **0.096 ± 0.013** | **1.98 ± 0.08** | **0.741** | **100%** |

### Holm-Bonferroni Significance Across All 20 Splits
- **9/9 core comparisons win `20/20` (100%) splits at `p_Holm = 0.0010`:** `Pure-LLM CE-LCRC v2 Qwen` (`-0.297`), `CE-LCRC v2 Qwen+SQuAD2` (`-0.446` vs Qwen L-CRC, `-0.869` vs WordOverlap-4Feat, `-1.162` vs Always-Escalate, `-0.509` vs CA-Bin), `Pure-LLM CE-LCRC v2 Mistral` (`-0.700`), `CE-LCRC v2 Mistral+SQuAD2` (`-0.783`), and both Track B `CE-LCRC v2` models (`-0.498`, `-0.800`).
- **Non-Uniform Realistic Traffic (`60% NONE / 10% each conflict`):** Prior-aware Sinkhorn `CE-LCRC v2 Qwen` outperforms monolithic Qwen on every metric (`ArgF1 0.438 vs 0.434`, `Acc 0.674 vs 0.660`, `L_CRC 0.074 vs 0.085`, `Cost 1.92 vs 2.01`, `AnsRt 0.793 vs 0.780`).

### Transparent Disclosures & Known Limitations
- **Dataset Size & Label Provenance:** `RealConflict-v1.2` contains `484` verified items (archived v1.0 had `1,151`, v1.1 had `623`). Labels come from deterministic source-metadata certification + `Llama-3.1-8B` paired solvability verification; human inter-annotator agreement (`human_audit_sample_150.csv`) is not yet completed.
- **Compute Cost:** `CE-LCRC v2` runs `12` single-token prefill forward passes per item (`2` monolithic + `10` binary factor passes, `0` extra token generation) vs. `2` passes for the symmetrized 5-way prompt.
- **Known Artifacts in the Cached 484-Item Set:** As noted in independent audits, a portion of `v1.2` `SUPERSEDED` items still overlap in passage phrasing with `NONE-agree`, and `13` reclassified Kubernetes `v1.26 vs v1.31` pairs had inverted gold/stale roles (both fixed in `build_v12_full_candidates.py` and `run_v12_full_a100.py` for the next corpus rebuild).
