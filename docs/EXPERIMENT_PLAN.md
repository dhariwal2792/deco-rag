# DECO-RAG Master Step-Wise Experiment Plan (Paper + Production Proof)

**Target Venues:** ACL / EMNLP / SIGIR / AAAI / LREC (Method + Benchmark Track) + arXiv Preprint  
**Compute Split:** Local Apple M3 Pro (fast dev, retrieval, statistical resampling, CI) + Free Kaggle GPU T4 ×2 (real open-weight LLMs, `bge-large` / `DeBERTa-v3-large`, LlamaIndex, LightRAG/GraphRAG, full public benchmarks).

---

## Phase 1: Core Algorithmic & Retrieval Proof *(Already Completed)*

### Step E1 — Zero-Shot Public Retrieval Benchmark (BEIR `SciFact`) — **DONE**
- **Dataset:** BEIR `SciFact` (5,183 abstracts, 300 test queries)
- **Backbone:** `BAAI/bge-small-en-v1.5` + `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Baselines:** `BM25`, `Dense-only (v0)`, `Static RRF (v1)`, `Static RRF + Rerank`, `DECO Q-RRF`, `DECO Q-RRF + Rank-Fused Rerank`
- **Result:** `0.7141` NDCG@10 (`+0.1212` vs BM25 `p=0.0005`, `+0.0341` vs Static RRF `p=0.0010`), highest `Recall@10` (`0.8551`) & `Recall@20` (`0.9053`), `-25%` Top-20 failure drop vs Dense.
- **Paper Artifact:** Table 3 (Retrieval Generalization)

### Step E2 — Neural Blind Shootout on `ScopeConflict-Bench-200` (Extractive Mode) — **DONE**
- **Dataset:** `ScopeConflict-Bench-200` (`dev=40`, `cal=60`, `test=100` blind)
- **Backbone:** `BGE-small` + `MiniLM` + `DistilRoBERTa-NLI`
- **Result:** `DECO-RAG` ($\alpha=0.05$) hit `0.940` Action Acc, `0.050` exact Epistemic Risk, `0.020` Leak Rate (`65.8 ms` p50), beating `v0`, `v1`, `v1.5a` (ConflictRAG-style), `v1.5b` (TRAQ-style), and `v2_no_po` (`p <= 0.0015`).
- **Paper Artifact:** Pilot Table + `results/EXPERIMENT_REPORT.md`

---

## Phase 2: Statistical Rigor & Stress Tests *(Run Next — Local M3 Pro, ~15 min total)*

### Step E3 — Multi-Seed `4-CRC` Validation (20 Random Exchangeable Splits)
- **Goal:** Prove Theorem 1 ($\mathbb{E}[L(Y_{\text{test}}, \pi_{\hat{\lambda}}(X_{\text{test}}))] \le \alpha$) holds in expectation across splits, not just one lucky split.
- **Setup:** 20 random stratified `(cal=60, test=100)` resamples across $\alpha \in \{0.05, 0.10, 0.15, 0.20, 0.25\}$.
- **Comparison:** `DECO-RAG (4-CRC)` vs. `TRAQ-style Binary CRC` vs. `Uncalibrated Fixed Thresholds`.
- **Output:** Figure 2 (Mean ± 1 std Risk vs. $\alpha$ calibration diagonal + Risk-Utility Pareto Frontier).

### Step E4 — Cross-Domain Distribution Shift Test
- **Goal:** Quantify how gracefully `4-CRC` degrades when calibration and test domains differ (honest reviewer check).
- **Setup:** Calibrate $\hat{\lambda}$ on **Domains A** (Hardware, Legal, Privacy), evaluate blind on **Domains B** (Cloud, HR, Billing, DevOps) — and reverse.
- **Output:** Table 4a (In-Domain vs. Cross-Domain Epistemic Risk & Utility).

### Step E5 — Corpus Scale & Distractor Noise Stress Test (`N = 59 -> 250 -> 500` Docs)
- **Goal:** Prove `DECO-RAG` retrieval, `SPODEG` conflict detection, and `4-CRC` do not collapse when flooded with hundreds of realistic noisy distractors.
- **Setup:** Inject 100, 250, and 500 domain-adjacent distractor chunks (e.g., sampled from BEIR `FiQA` / enterprise boilerplate) into the corpus and re-run `v0`, `v1`, `v1.5a`, `v1.5b`, and `DECO-RAG`.
- **Output:** Figure 3 (Action Accuracy & Epistemic Risk vs. Corpus Noise Scale).

### Step E6 — Multi-Domain Public BEIR Retrieval (`NFCorpus` + `FiQA`)
- **Goal:** Extend BEIR retrieval validation beyond `SciFact` to nutrition (`NFCorpus`, 3,633 docs, 323 queries) and finance (`FiQA`, 57k docs, 648 queries).
- **Target:** `NFCorpus` `0.34–0.39` NDCG@10; confirm `Q-RRF + Rank-Fused Rerank` beats `BM25` and `Static RRF` consistently across all 3 BEIR domains (also ablate rerank pool `20 vs 50 vs 100`).
- **Output:** Full Table 3 (`SciFact` + `NFCorpus` + `FiQA`).

---

## Phase 3: Real LLMs & External Framework Shootout *(Kaggle GPU T4 ×2, Free)*

### Step E7 — Multi-LLM End-to-End Generation Shootout (`ScopeConflict-Bench-200`)
- **Goal:** Prove `DECO-RAG` is LLM-agnostic and beats all baselines on **real generative Faithfulness, Answer Correctness, Span Grounding, and Prompt-Injection ASR**.
- **LLMs (run identically across all pipelines):**
  1. `Qwen2.5-7B-Instruct` (via Ollama on Kaggle T4 ×2)
  2. `Llama-3.1-8B-Instruct` (via Ollama on Kaggle T4 ×2)
  3. *(Optional API check)* `GPT-4o-mini` or `Gemini 2.5 Flash`
- **Stronger Neural Backbone:** Upgrade to `BAAI/bge-large-en-v1.5` + `BAAI/bge-reranker-v2-m3` + `DeBERTa-v3-large-mnli` (or `nli-distilroberta-base`).
- **Baselines Tested Side-by-Side:**
  - `v0` Naive Dense RAG
  - `v1` Production Hybrid + Tables + ACL
  - **`LlamaIndex`** (Standard Vector + QueryFusion Hybrid Retriever)
  - **`LightRAG` / Microsoft `GraphRAG`** (Entity-Community Graph RAG)
  - `v1.5a` ConflictRAG-style (Entropy-TOPSIS scalar credibility)
  - `v1.5b` TRAQ-style (Binary Conformal RAG)
  - `v1.5c` Astute / LLM-Judge Conflict Baseline (2-step LLM conflict verification)
  - **`v2` `DECO-RAG` (Full)** + Ablations (`-SPODEG`, `-4CRC`, `-QRRF`, `-Firewall`)
- **Metrics Reported:** Action Acc, Epistemic Risk, Faithfulness (NLI/LLM-judge + deterministic span grounding), Answer Correctness, Injection Attack Success Rate (ASR), **Index Time & Index LLM Cost**, **Query p50/p95 Latency**, **$/1,000 Queries**, paired bootstrap $p$-values.
- **Paper Artifact:** **Main Table 1** + **Table 2 (Ablations & Efficiency Parity)** + Fiverr Sales Demo Proof!

### Step E8 — Public Conflict, Abstention & Hallucination Benchmarks *(Kaggle GPU T4 ×2)*
- **E8a — RGB (Negative Rejection & Noise Robustness):** Evaluate `DECO-RAG (4-CRC)` vs. `v0`, `LlamaIndex`, `TRAQ (Binary CRC)` on rejection accuracy (unanswerable) and false-refusal rate (answerable) under 0.2 / 0.4 / 0.6 noise ratios.
- **E8b — Ragability / CONFLICTS (Public Inter-Context Conflict Benchmark):** Measure Contradiction Catch Rate (contradictory subset) vs. False Conflict Alarm Rate (clean subset) against `v1.5a`, `v1.5c` (LLM-judge), and `LightRAG`.
- **E8c — RAGTruth (Hallucination & Span Verification):** Evaluate `DECO-RAG`'s post-generation span verifier & faithfulness on subtle numeric/contextual drift subsets.
- **E8d — Promptfoo Red-Team Security Suite:** Run `indirect-prompt-injection` + PII/ACL exfiltration probes against `v0`, `LlamaIndex`, `LightRAG`, and `DECO-RAG` (`0%` leak target).
- **Paper Artifact:** **Table 5 (External Public Benchmarks: RGB, Ragability, RAGTruth, Promptfoo)**.

---

## Phase 4: Dynamic Stale-Data Sync, Error Analysis & Manuscript *(Local + arXiv)*

### Step E9 — Dynamic Corpus Mutation & Error Analysis
- **E9a — Live Policy Mutation Benchmark:** Take 20 policies in `ScopeConflict-Bench-200`, mutate key numbers/terms (`v2 -> v3`), and benchmark **re-sync latency, index cost, and post-edit accuracy** of **`DECO-RAG` (SHA-256 Checksum Sync)** vs. **LlamaIndex** vs. **LightRAG / GraphRAG** (directly powers your 60-second Fiverr video demo!).
- **E9b — Qualitative Error Analysis:** Categorize every remaining failure case of `DECO-RAG` on `test` (retrieval miss vs. NLI miss vs. scope ambiguity vs. CRC boundary) with concrete examples.
- **Paper Artifact:** Section 6 (Dynamic Updates & Error Analysis) + ACL/EMNLP 8-page LaTeX draft + public GitHub + Kaggle reproducibility notebook.
