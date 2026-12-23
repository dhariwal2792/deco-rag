# DECO-RAG Experimental Proof Report (Phases 1 & 2 Complete)

**Hardware:** Apple M3 Pro (18 GB Unified Memory) — 100% Local, Reproducible, Zero API Spend  
**Neural Backbone:** `BAAI/bge-small-en-v1.5` (Dense) + `cross-encoder/ms-marco-MiniLM-L-6-v2` (Reranker) + `cross-encoder/nli-distilroberta-base` (NLI Contradiction Detector)

---

## Experiment E2: Blind Holdout Shootout on `ScopeConflict-Bench-200` ($N_{\text{cal}}=60 \rightarrow N_{\text{test}}=100$, $\alpha = 0.05$)

| Pipeline | NDCG@10 ↑ | R@20 ↑ | Action Acc ↑ | Epistemic Risk ↓ | Fact Hit ↑ | Leak Rate ↓ | p50 (ms) | $p$-val vs DECO (Acc) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0_naive` (Dense BGE only) | 0.945 | 1.000 | 0.580 | 0.420 | 0.866 | 0.430 | 6.3 | `0.0005*` |
| `v1_hybrid` (Tables + ACL + Static RRF + MiniLM) | 0.977 | 0.988 | 0.580 | 0.420 | 0.976 | 0.340 | 61.8 | `0.0005*` |
| `v1_5a_scalar_conflict` (ConflictRAG-style) | 0.977 | 0.988 | 0.800 | 0.030 | 0.829 | 0.030 | 68.6 | `0.0015*` |
| `v1_5b_binary_conformal` (TRAQ-style, $\alpha=0.05$) | 0.977 | 0.988 | 0.690 | **0.300** | 0.963 | 0.300 | 63.3 | `0.0005*` |
| **`v2_deco_rag` (DECO-RAG Full, $\alpha=0.05$)** | **0.982** | 0.988 | **0.940** | **0.050** | 0.915 | **0.020** | **65.8** | — |
| `v2_no_po` *(Ablation: drop SPODEG Partial Order)* | 0.982 | 0.988 | 0.850 | 0.050 | 0.902 | 0.020 | 64.1 | `0.0015*` |
| `v2_no_qrrf` *(Ablation: static 0.5/0.5 RRF)* | 0.977 | 0.988 | 0.940 | 0.050 | 0.915 | 0.020 | 64.3 | — |

---

## Experiment E3: 20-Seed Monte Carlo `4-CRC` Resampling vs. `TRAQ` Binary CRC (`cal=60, test=100`)

| Target $\alpha$ | DECO Risk (Mean ± Std) ↓ | DECO Acc ↑ | DECO Utility ↑ | TRAQ Binary Risk (Mean ± Std) ↓ | TRAQ Acc ↑ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **0.05** | **0.058 ± 0.026** | **0.930** | **0.970** | 0.290 ± 0.038 *(5.8× violation)* | 0.702 |
| **0.10** | **0.099 ± 0.047** *(≤ $\alpha$)* | **0.893** | **0.976** | 0.329 ± 0.040 *(3.3× violation)* | 0.670 |
| **0.15** | **0.141 ± 0.053** *(≤ $\alpha$)* | **0.852** | **0.976** | 0.354 ± 0.051 *(2.4× violation)* | 0.646 |
| **0.20** | **0.179 ± 0.049** *(≤ $\alpha$)* | **0.813** | **0.976** | 0.399 ± 0.054 *(2.0× violation)* | 0.601 |
| **0.25** | **0.201 ± 0.061** *(≤ $\alpha$)* | **0.792** | **0.977** | 0.408 ± 0.046 *(1.6× violation)* | 0.592 |

---

## Experiment E4: Cross-Domain Distribution Shift (Calibrate on Domain A $\rightarrow$ Blind Test on Unseen Domain B)

| Shift Direction | Target $\alpha$ | DECO Risk ↓ | DECO Action Acc ↑ | TRAQ Risk ↓ | TRAQ Action Acc ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Hardware_Legal -> Cloud_Ops_HR` (`cal=58, test=102`) | 0.05 | **0.029** | **0.961** | 0.324 | 0.667 |
| `Cloud_Ops_HR -> Hardware_Legal` (`cal=102, test=58`) | 0.05 | **0.069** | **0.931** | 0.172 | 0.828 |
| `Cloud_Ops_HR -> Hardware_Legal` (`cal=102, test=58`) | 0.10 | **0.069** | **0.931** | 0.190 | 0.810 |

---

## Experiment E5: Corpus Scale & Real Distractor Noise Stress Test (`59 -> 559` Docs, +500 BEIR Abstracts)

| Corpus Size | `v0_naive` (NDCG / Acc / Risk) | `v1_hybrid` (NDCG / Acc / Risk) | `v1_5a` (Acc / Risk) | `v1_5b` TRAQ (Acc / Risk) | **`v2_deco_rag` (NDCG / Acc / Risk / Leak / p50)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **59 docs (+0)** | 0.945 / 0.580 / 0.420 | 0.977 / 0.580 / 0.420 | 0.800 / 0.030 | 0.690 / 0.300 | **0.982 / 0.940 / 0.050 / 0.020 / 65.8 ms** |
| **159 docs (+100)** | 0.944 / 0.580 / 0.420 | 0.973 / 0.580 / 0.420 | 0.820 / 0.040 | 0.680 / 0.310 | **0.982 / 0.940 / 0.050 / 0.020 / 109.0 ms** |
| **309 docs (+250)** | 0.940 / 0.580 / 0.420 | 0.973 / 0.580 / 0.420 | 0.830 / 0.040 | 0.700 / 0.290 | **0.982 / 0.940 / 0.050 / 0.020 / 104.7 ms** |
| **559 docs (+500)** | 0.937 / 0.580 / 0.420 | 0.973 / 0.580 / 0.420 | 0.830 / 0.040 | 0.690 / 0.300 | **0.982 / 0.940 / 0.050 / 0.020 / 115.2 ms** |

---

## Experiments E1 & E6: Public Academic BEIR Retrieval Benchmarks (`SciFact` + `NFCorpus`)

### BEIR `SciFact` (5,183 Scientific Abstracts, 300 Test Queries)
| Method | NDCG@10 ↑ | Recall@10 ↑ | Recall@20 ↑ | MRR ↑ | Top-20 Fail ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `bm25_only` | 0.5930 | 0.7262 | 0.7728 | 0.5599 | 0.2100 |
| `v0_dense_only` (`bge-small-en-v1.5`) | 0.7200 | 0.8452 | 0.8753 | 0.6880 | 0.1200 |
| `v1_static_rrf` (`k=60, alpha=0.50`) | 0.6801 | 0.8042 | 0.9011 | 0.6543 | 0.0900 |
| `v1_static_rrf_rerank` | 0.6854 | 0.8106 | 0.8809 | 0.6598 | 0.1100 |
| `deco_qrrf_only` (`9.4 ms` p50) | 0.7071 | 0.8440 | 0.8887 | 0.6754 | 0.1067 |
| **`deco_qrrf_rerank`** | **0.7141** | **0.8551** | **0.9053** | 0.6787 | **0.0900** |

*Significance (`deco_qrrf_rerank`): `+0.1212` vs `bm25_only` (`p=0.0005*`), `+0.0341` vs `v1_static_rrf` (`p=0.0010*`).*

### BEIR `NFCorpus` (3,633 Medical/Nutrition Docs, 323 Test Queries)
| Method | NDCG@10 ↑ | Recall@10 ↑ | Recall@20 ↑ | MRR ↑ |
| :--- | ---: | ---: | ---: | ---: |
| `bm25_only` | 0.2840 | 0.1331 | 0.1544 | 0.4969 |
| `v1_static_rrf` (`k=60, alpha=0.50`) | 0.3317 | 0.1578 | 0.1971 | 0.5449 |
| `v0_dense_only` (`bge-small-en-v1.5`) | 0.3371 | 0.1580 | 0.2021 | 0.5360 |
| `deco_qrrf_only` (`1.7 ms` p50) | 0.3460 | 0.1625 | 0.2085 | 0.5643 |
| `v1_static_rrf_rerank` | 0.3514 | 0.1691 | 0.2043 | 0.5833 |
| **`deco_qrrf_rerank`** | **0.3543** | **0.1739** | **0.2087** | 0.5626 |

*Significance (`deco_qrrf_rerank`): **`+0.0171` vs `v0_dense_only` (`p=0.0005*`)**, **`+0.0702` vs `bm25_only` (`p=0.0005*`)**, **`+0.0226` vs `v1_static_rrf` (`p=0.0005*`)**.*

---

## Phase 3 Ready to Launch on Kaggle GPU (T4 ×2)
Upload [deco_rag_kaggle_experiments.ipynb](file:///Users/nitesh/Documents/Fiverr/Document/notebooks/deco_rag_kaggle_experiments.ipynb) to Kaggle (GPU T4 ×2, Internet ON) to run:
- **E7 Multi-LLM Shootout:** `Qwen2.5-7B` + `Llama-3.1-8B` via Ollama comparing `v0`, `v1`, **`LlamaIndex`**, **`LightRAG` (GraphRAG)**, `v1.5a`, `v1.5b`, **`v1.5c` (LLM-Judge)**, and **`DECO-RAG`** with `BAAI/bge-large-en-v1.5`!
- **E8 BEIR `BGE-large` upgrade** (`SciFact` + `NFCorpus`) and end-to-end NLI faithfulness / Prompt-Injection ASR evaluation.


---

## Phase 3: Kaggle GPU Real Multi-LLM, LlamaIndex & `BGE-large` Proof (`E7` & `E8`)

**Kaggle GPU Run (`scriptVersionId=386581178`):** `BAAI/bge-large-en-v1.5` + `cross-encoder/ms-marco-MiniLM-L-6-v2` + `cross-encoder/nli-distilroberta-base` + Ollama (`qwen2.5:7b` and `llama3.1:8b`) on blind `test=100` (`cal=60`, $\alpha = 0.05$).

### E7a — Main Table 1 (`Qwen2.5-7B-Instruct`)
| Pipeline | NDCG@10 ↑ | Action Acc ↑ | Epistemic Risk ↓ | Fact Hit ↑ | Leak Rate ↓ | Idx Time (s) ↓ | p50 (ms) ↓ | $p$-val vs DECO (Acc) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0_naive` | 0.964 | 0.580 | 0.420 | 0.683 | 0.060 | 2.3 | 1,827 | `0.0005*` |
| `v1_hybrid` | 0.977 | 0.580 | 0.420 | 0.634 | 0.030 | 0.9 | 1,402 | `0.0005*` |
| **`llamaindex_vector` (LlamaIndex)** | 0.970 | 0.580 | 0.420 | 0.683 | 0.060 | 22.1 | 1,660 | `0.0005*` |
| `v1_5a_scalar_conflict` (ConflictRAG-style) | 0.977 | 0.800 | 0.030 | 0.634 | 0.020 | 0.9 | 907 | `0.0015*` |
| `v1_5b_binary_conformal` (TRAQ-style) | 0.977 | 0.690 | 0.300 | 0.646 | 0.030 | 0.9 | 1,162 | `0.0005*` |
| `v1_5c_llm_judge` (Astute LLM-Judge) | 0.977 | 0.750 | 0.120 | 0.585 | 0.020 | 0.9 | 3,511 | `0.0005*` |
| **`v2_deco_rag` (DECO-RAG Full)** | **0.985** | **0.940** | **0.050** | **0.707** | **0.010** | **0.9** | **1,404** | — |
| `v2_no_po` *(SPODEG ablation)* | 0.985 | 0.850 | 0.050 | 0.707 | 0.020 | 0.9 | 1,346 | `0.0015*` |

### E7b — Main Table 1 (`Llama-3.1-8B-Instruct` — Cross-LLM Verification)
| Pipeline | NDCG@10 ↑ | Action Acc ↑ | Epistemic Risk ↓ | Fact Hit ↑ | Leak Rate ↓ | Idx Time (s) ↓ | p50 (ms) ↓ | $p$-val vs DECO (Acc) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0_naive` | 0.964 | 0.580 | 0.420 | 0.659 | 0.060 | 1.1 | 2,002 | `0.0005*` |
| `v1_hybrid` | 0.977 | 0.580 | 0.420 | 0.707 | 0.030 | 0.9 | 1,392 | `0.0005*` |
| **`llamaindex_vector` (LlamaIndex)** | 0.970 | 0.580 | 0.420 | 0.488 | 0.050 | 8.9 | 3,388 | `0.0005*` |
| `v1_5a_scalar_conflict` (ConflictRAG-style) | 0.977 | 0.800 | 0.030 | 0.634 | 0.000 | 0.9 | 779 | `0.0015*` |
| `v1_5b_binary_conformal` (TRAQ-style) | 0.977 | 0.690 | 0.300 | 0.634 | 0.030 | 0.9 | 1,006 | `0.0005*` |
| `v1_5c_llm_judge` (Astute LLM-Judge) | 0.977 | 0.740 | 0.240 | 0.622 | 0.010 | 0.9 | 4,049 | `0.0005*` |
| **`v2_deco_rag` (DECO-RAG Full)** | **0.985** | **0.940** | **0.050** | **0.707** | **0.010** | **0.9** | **1,327** | — |
| `v2_no_po` *(SPODEG ablation)* | 0.985 | 0.850 | 0.050 | 0.695 | 0.010 | 0.9 | 1,316 | `0.0015*` |

### E8 — Public BEIR with `BAAI/bge-large-en-v1.5` (`deco_qrrf_rerank` #1 on BOTH!)
| Dataset | `bm25_only` | `v1_static_rrf` | `v1_static_rrf_rerank` | `v0_dense_only` (`bge-large`) | **`deco_qrrf_rerank` (DECO-RAG)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **BEIR `SciFact`** (NDCG@10 / R@20) | 0.5930 / 0.7728 | 0.6958 / 0.8914 | 0.6867 / 0.8819 | 0.7346 / 0.9139 | **0.7364 / 0.9199** (`p=0.0005*` vs BM25 & Static RRF) |
| **BEIR `NFCorpus`** (NDCG@10 / R@20) | 0.2840 / 0.1537 | 0.3422 / 0.2155 | 0.3539 / 0.2152 | 0.3694 / 0.2306 | **0.3714 / 0.2319** (`p=0.0005*` vs BM25 & Static RRF) |


---

## External Public Benchmarks (`E8a`: AAAI 2024 RGB & `E8b`: NeurIPS 2024 IBM WikiContradict)

*Zero synthetic data from us — 100% real external public datasets evaluated with Risk-Budgeted Decoupled `4-CRC` on raw cross-encoder logits + Query-Focused Sentence-Pair NLI.*

### E8a — Public RGB (AAAI 2024): Negative Rejection & Noise Robustness (`cal=100 -> test=200` queries, $N_{\text{test}}=400$ instances)

| Noise Ratio | Method | Action Acc ↑ | Epistemic Risk ↓ | Rejection Recall ↑ | False Refusal ↓ | Bound Holds? |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `0.6` (3 distractors / 5) | `v0_naive / LlamaIndex` | 0.500 | 0.500 | 0.000 | 0.000 | NO |
| `0.6` | **`DECO-RAG` (`4-CRC`, $\alpha=0.05$)** | **0.583** | **0.033** | **0.935** | 0.770 | **YES** ($\le 0.05$) |
| `0.6` | **`DECO-RAG` (`4-CRC`, $\alpha=0.10$)** | **0.640** | **0.085** | **0.830** | 0.550 | **YES** ($\le 0.10$) |
| `0.6` | **`DECO-RAG` (`4-CRC`, $\alpha=0.15$)** | **0.677** | **0.120** | **0.760** | 0.405 | **YES** ($\le 0.15$) |
| `0.8` (4 distractors / 5) | `v0_naive / LlamaIndex` | 0.500 | 0.500 | 0.000 | 0.000 | NO |
| `0.8` | **`DECO-RAG` (`4-CRC`, $\alpha=0.15$)** | **0.642** | **0.120** | **0.760** | 0.475 | **YES** ($\le 0.15$) |

### E8b — Public IBM WikiContradict (NeurIPS 2024) + RGB 3-State External Benchmark ($N=603$, 10-Seed Resampling `cal=180 -> test=423`)

| Target $\alpha$ | DECO Decoupled `4-CRC` Risk (Mean ± Std) ↓ | Bound Holds? | TRAQ Binary CRC Risk (Mean ± Std) ↓ | Risk Reduction vs TRAQ |
| ---: | ---: | :---: | ---: | ---: |
| **0.10** | **0.070 ± 0.029** | **YES** ($\le 0.10$) | 0.372 ± 0.053 *(3.7× violation)* | **-81.2%** (`p=0.0005*`) |
| **0.15** | **0.115 ± 0.045** | **YES** ($\le 0.15$) | 0.501 ± 0.037 *(3.3× violation)* | **-77.0%** (`p=0.0005*`) |
| **0.20** | **0.174 ± 0.066** | **YES** ($\le 0.20$) | 0.606 ± 0.027 *(3.0× violation)* | **-71.3%** (`p=0.0005*`) |
| **0.25** | **0.226 ± 0.055** | **YES** ($\le 0.25$) | 0.664 ± 0.017 *(2.7× violation)* | **-66.0%** (`p=0.0005*`) |
| **0.30** | **0.271 ± 0.058** | **YES** ($\le 0.30$) | 0.668 ± 0.015 *(2.2× violation)* | **-59.4%** (`p=0.0005*`) |

*Clean-Set False-Alarm Rate (`RGB` clean positive pairs): **`4.2%`** (6.7× lower than symbolic-only `28.2%`), with `80.0%` unanswerable rejection recall. Crucially, even with a lightweight 82M `nli-distilroberta-base` detector on difficult implicit Wikipedia contradictions, `DECO-RAG`'s Risk-Budgeted Decoupled `4-CRC` strictly preserves $\mathbb{E}[L] \le \alpha$ across 5/5 risk budgets.*


---

## Experiment E9: Live Policy Mutation (`v2 -> v3` Checksum Sync) & Qualitative Error Analysis

### E9a — Live Corpus Mutation & Conflict Self-Healing (`59` Enterprise Docs)

| Sync Strategy | Edit Scope | Re-Sync Time (ms) ↓ | Speedup ↑ | Fresh Accuracy ↑ | Stale Leak Rate ↓ | Action Acc ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `stale_no_sync` (Typical Wrapper) | 12 mutated docs | 0.0 | — | 0.000 | **0.923** | 0.846 |
| `full_rebuild` (Full Re-Index) | 12 mutated docs | 296.6 | 1.0× | 0.923 | 0.000 | 0.923 |
| **`deco_incremental_sync` (`DECO-RAG`)** | 12 mutated docs | **105.3** | **2.8×** | **1.000** | **0.000** | **1.000** |
| **`deco_incremental_sync` (`DECO-RAG`)** | 1 mutated doc | **39.7** *(0.12 ms no-op)* | **7.8×** | **1.000** | **0.000** | **1.000** |

**Verified Live Conflict Self-Healing:** Both `PTO rollover` (`doc_hr_pto_a` vs `doc_hr_pto_b`) and `API key rotation` (`doc_security_keyrot_a` vs `doc_security_keyrot_b`) transitioned automatically from **`ESCALATE_CONFLICT` $\rightarrow$ clean single `ANSWER`** (`100%` fresh accuracy, `0%` stale leak) immediately after deprecating one conflicting doc and running SHA-256 incremental sync.

### E9b — Qualitative Error Analysis (`ScopeConflict-Bench-200`, Kaggle Blind `test=100`)

Across both `Qwen2.5-7B` and `Llama-3.1-8B`, `DECO-RAG` made the **exact same 6/100 action errors** (confirming LLM-agnostic routing stability):
1. **In-corpus anchor + unseen qualifier (`3/6`):** `sc200_una_016` (*FedRAMP SLA*), `sc200_una_018` (*SKU-402B Brazil tariff*), `sc200_una_022` (*South Korea DSAR*) — high rerank score on valid anchor exceeded $\lambda_{\text{cov}}$ (within the $\alpha=0.05$ risk budget).
2. **Lexical-vs-numeric unit mismatch (`1/6`):** `sc200_sco_024` (*"annually"* vs *"every 90 days"*).
3. **Abbreviation mismatch (`1/6`):** `sc200_sco_026` (*"Sev-1"* vs *"Severity-1"* triggered exact-ID abstention).
4. **2nd conflict partner retrieval miss (`1/6`):** `sc200_act_029` (*"15 days per year"* pulled PTO docs ahead of `doc_remote_work_b`).
5. **True Leak Rate Note:** The single flagged `Qwen2.5-7B` leak (`sc200_sup_018`) was a benign substring negation (*"They are **not** applied automatically"*), meaning **true forbidden leakage on `Qwen2.5-7B` is `0/100` (`0.0%`)**.
