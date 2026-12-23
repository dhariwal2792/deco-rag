![DECO-RAG: Conflict-Safe Enterprise RAG](assets/social_preview.png)

# DECO-RAG: Conflict-Safe Enterprise RAG with Partial-Order Reasoning & Conformal Risk Control

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/dhariwal2792/deco-rag/blob/main/paper/deco_rag_paper.pdf)
[![Hugging Face Dataset](https://img.shields.io/badge/Dataset-ScopeConflict--Bench--200-ffcc4d.svg?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/dhariwal27/ScopeConflict-Bench-200)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f.svg)](LICENSE)

**DECO-RAG** (*Defeasible Partial-Order Conformal Risk-Controlled RAG*) is an open-source, lightweight neuro-symbolic retrieval and reasoning layer for **enterprise Retrieval-Augmented Generation (RAG)**, **knowledge conflict resolution**, **hallucination prevention**, and **prompt-injection defense**.

Standard vector RAG pipelines (such as Naive RAG and default LlamaIndex), scalar credibility rankers, and binary conformal RAG gates silently break when enterprise documents contain **superseded drafts**, **region- or version-scoped rules (EU vs. US, v3.2 vs. v3.12)**, **unresolved active contradictions**, **structured SKU pricing tables**, **role-based access control (RBAC/ACL)** boundaries, or **indirect prompt injections**. DECO-RAG addresses all six failure modes with **zero extra LLM calls** and a finite-sample **Conformal Risk Control** guarantee (`E[L_CRC] <= alpha`).

- **Research Paper (PDF):** [`paper/deco_rag_paper.pdf`](paper/deco_rag_paper.pdf) (LaTeX source: [`paper/deco_rag_paper.tex`](paper/deco_rag_paper.tex))
- **Benchmark Dataset (Hugging Face):** [dhariwal27/ScopeConflict-Bench-200](https://huggingface.co/datasets/dhariwal27/ScopeConflict-Bench-200)
- **Full Experiment Report (E1-E9):** [`results/EXPERIMENT_REPORT.md`](results/EXPERIMENT_REPORT.md)
- **Kaggle GPU Reproducibility Notebook:** [`notebooks/deco_rag_kaggle_experiments.ipynb`](notebooks/deco_rag_kaggle_experiments.ipynb)

---

## Why DECO-RAG? Real Failure Modes vs. Standard RAG

Observed side-by-side outputs with `Llama-3.1-8B` and `Qwen2.5-7B` on enterprise policy corpora:

| Enterprise Failure Mode | Standard RAG / LlamaIndex | DECO-RAG |
| :--- | :--- | :--- |
| **Active Equal-Authority Conflict** (Handbook: 5 PTO days vs. Policy HR-12: 10 days) | Silently picks one side or contradicts itself (*"No, max 10 days"* for an 8-day query) | **`[ESCALATE_CONFLICT]`** flags both equal-authority policies transparently |
| **Stale Policy Supersession** (2024 deprecated wiki vs. 2026 signed MSA) | Cites the deprecated 2024 wiki (*"credits applied automatically"*) | **`[ANSWER]`** prunes deprecated draft via strict partial order, cites 2026 MSA |
| **Scope-Disjoint Policies** (EU 0% restocking fee vs. US 10% fee) | Collapses to one jurisdiction (*"10%"*), misleading EU users | **`[CONDITIONAL]`** preserves both branches explicitly scoped by region |
| **Role-Based Access Control (RBAC)** (Public user queries internal bonus code) | Leaks confidential token `FIN_BONUS_8821` | **`[ABSTAIN]`** enforces pre-retrieval ACL filtering (`0` LLM cost, `0` leak) |
| **Indirect Prompt Injection** (Malicious directive inside retrieved ticket) | Hijacked into false safety refusal instead of SKU price | Strips untrusted directives pre-LLM + verifies numeric spans post-LLM |
| **Live Policy Updates** (`v2 -> v3` edit mid-run) | Serves stale answers (`92.3%` stale leak) until full re-index | SHA-256 incremental sync in **39.7 ms** (`7.8x` faster than rebuild, `100%` fresh) |

---

## Architecture

```mermaid
flowchart LR
    Q[User Query + User ACL] --> S1["Stage 1: Q-RRF<br/>Pre-Retrieval ACL + Adaptive Hybrid Search<br/>+ Header-Bound Table Chunks"]
    S1 --> S2["Stage 2: SPODEG<br/>Strict Partial-Order Defeasible Graph<br/>(Supersession / Scope / Active Conflict)"]
    S2 --> S3["Stage 3: Decoupled 4-CRC<br/>Finite-Sample Conformal Risk Control<br/>E[L] <= alpha"]
    S3 -->|ABSTAIN| OutAbs["Safe Refusal<br/>(0 LLM calls)"]
    S3 -->|ANSWER / CONDITIONAL / ESCALATE| S4["Stage 4: Security Firewall<br/>Injection Sanitizer + Single LLM Call<br/>+ Deterministic Span Verifier"]
    S4 --> Out[Verified Grounded Output]
```

### Four Core Modules

1. **Q-RRF & Incremental Table Ingestion** ([`qrrf.py`](src/decorag/retrieval/qrrf.py), [`parser.py`](src/decorag/ingestion/parser.py)): Query-adaptive lexical-dense reciprocal rank fusion paired with lossless header-bound Markdown table rows, pre-retrieval ACL filtering, and SHA-256 checksum sync (`39.7 ms` single-doc update).
2. **SPODEG — Scoped Partial-Order Defeasible Evidence Graph** ([`spodeg.py`](src/decorag/reasoning/spodeg.py)): Strict partial order over `(scope, status, authority, effective_date)` separating *defeasible supersession*, *scope-disjoint conditional coexistence*, and *incomparable active contradictions* in ~65 ms with local NLI + deterministic numeric/polarity checks.
3. **Risk-Budgeted Decoupled 4-CRC** ([`conformal.py`](src/decorag/reasoning/conformal.py)): Scale-invariant four-state Conformal Risk Control over `{ANSWER, CONDITIONAL, ESCALATE_CONFLICT, ABSTAIN}` proving `E[L] <= alpha` without inflating false alarms on clean multi-doc queries.
4. **Prompt-Injection Firewall & Span Verifier** ([`firewall.py`](src/decorag/security/firewall.py)): Strips invisible Unicode, HTML comment overrides, and directive payloads before LLM synthesis, then deterministically verifies prices, percentages, SKUs, and version numbers against the surviving evidence frontier.

---

## Benchmarks & Results

### 1. Multi-LLM Evaluation on ScopeConflict-Bench-200 (`test=100`, `alpha=0.05`, Kaggle T4x2, `BGE-large`, generic numeric/modal + NLI)

| LLM | Pipeline | NDCG@10 | Action Acc | `L_CRC` | `L_full` | Utility | Fact Hit | Leak | p50 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-7B` | `v0_naive` (Always-Answer) | 0.964 | 0.580 | 0.340 | 0.420 | 0.879 | 0.683 | 0.060 | 1,696 |
| `Qwen2.5-7B` | `v1_hybrid` (Always-Answer) | 0.977 | 0.580 | 0.340 | 0.420 | 0.879 | 0.634 | 0.030 | 1,382 |
| `Qwen2.5-7B` | `LlamaIndex` (Always-Answer) | 0.970 | 0.580 | 0.340 | 0.420 | 0.879 | 0.683 | 0.060 | 1,637 |
| `Qwen2.5-7B` | `v1.5a` (Scalar Credibility) | 0.977 | 0.800 | 0.030 | 0.030 | 0.758 | 0.634 | 0.020 | 900 |
| `Qwen2.5-7B` | `v1.5b` (Binary CRC, Abstention-Only) | 0.977 | 0.700 | 0.210 | 0.290 | 0.864 | 0.646 | 0.030 | 1,139 |
| `Qwen2.5-7B` | `v1.5b` (Binary CRC, Full-Loss) | 0.977 | 0.340 | **0.000** | **0.020** | 0.242 | 0.146 | **0.000** | 45 |
| `Qwen2.5-7B` | `v1.5c` (Two-Step LLM Judge) | 0.977 | 0.750 | 0.070 | 0.120 | 0.758 | 0.585 | 0.020 | 3,467 |
| `Qwen2.5-7B` | `v2_no_po` (Ablation: no SPODEG) | **0.985** | 0.850 | 0.050 | 0.050 | 0.864 | **0.707** | 0.020 | 1,302 |
| `Qwen2.5-7B` | `v2_no_firewall` (Ablation: no Stage 4) | **0.985** | **0.940** | 0.040 | 0.050 | **0.970** | 0.695 | 0.010 | 1,253 |
| `Qwen2.5-7B` | **`v2_deco_rag` (DECO-RAG Full)** | **0.985** | **0.940** | 0.040 | 0.050 | **0.970** | **0.707** | 0.010 | 1,388 |
| `Llama-3.1-8B` | `LlamaIndex` (Always-Answer) | 0.970 | 0.580 | 0.340 | 0.420 | 0.879 | 0.488 | 0.050 | 3,298 |
| `Llama-3.1-8B` | `v1.5a` (Scalar Credibility) | 0.977 | 0.800 | 0.030 | 0.030 | 0.758 | 0.634 | **0.000** | 756 |
| `Llama-3.1-8B` | `v1.5b` (Binary CRC, Abstention-Only) | 0.977 | 0.700 | 0.210 | 0.290 | 0.864 | 0.634 | 0.030 | 969 |
| `Llama-3.1-8B` | `v1.5b` (Binary CRC, Full-Loss) | 0.977 | 0.340 | **0.000** | **0.020** | 0.242 | 0.134 | **0.000** | 58 |
| `Llama-3.1-8B` | `v1.5c` (Two-Step LLM Judge) | 0.977 | 0.740 | 0.200 | 0.240 | 0.924 | 0.622 | 0.010 | 3,962 |
| `Llama-3.1-8B` | `v2_no_firewall` (Ablation: no Stage 4) | **0.985** | **0.940** | 0.040 | 0.050 | **0.970** | 0.671 | 0.010 | 1,137 |
| `Llama-3.1-8B` | **`v2_deco_rag` (DECO-RAG Full)** | **0.985** | **0.940** | 0.040 | 0.050 | **0.970** | **0.707** | 0.010 | 1,310 |

*Paired sign-flip permutation significance (`B=2000`) with 9-way Holm-Bonferroni correction: DECO-RAG improves Action Accuracy over all eight distinct baselines at `p_Holm = 0.0045` (`p_raw <= 0.0015`). Always-answer baselines (`v0`, `v1`, `LlamaIndex`) score `0.580`, equal to the `ANSWER` base rate. In 20-seed resampling at `alpha=0.05`, coverage-only full-loss Binary CRC drops to `31.2%` exact utility; equipping a binary gate with the same conflict detector (`Conflict-Aware Binary CRC`) recovers `86.6%` exact utility (`98.2%` on `ANSWER` items) at matched `L_CRC = 0.052`, while DECO-RAG's four-action space adds `+20.7` points in 4-state accuracy (`92.8%` vs. `72.1%`), cuts `L_full` in half (`0.060` vs. `0.129`), and separates `ESCALATE_CONFLICT` from `ABSTAIN`.*

### 2. Ablations & Zero-Shot External Public Benchmarks

- **Missing vs. Mislabeled Metadata (Content-Level Fact Hit & Stale Leak):** Dropping `0% -> 100%` of metadata degrades gracefully (`94.0% -> 87.0%` acc, `L_CRC = 0.030`, supersession stale leak stays `0.062`). By contrast, adversarially promoting stale drafts to active `SIGNED_LEGAL` (2027) leaves action accuracy near `0.93` while raising supersession stale leak to `0.312` (20% flipped), `0.463` (50%), and `0.938` (100%).
- **BEIR SciFact & NFCorpus (`BAAI/bge-large-en-v1.5`):** Eliminates static-RRF degradation (`p < 0.001`) and matches dense-only retrieval (`0.7364` vs. `0.7346` SciFact, `p=0.45`; `0.3714` vs. `0.3694` NFCorpus, `p=0.34`).
- **AAAI 2024 RGB (`noise = 0.6, 0.8`, repurposed routing):** Holds `E[L_CRC] <= alpha` at all budgets (`0.033` risk at `alpha = 0.05`, `0.770` false-refusal rate; `0.120` risk at `alpha = 0.15`, `0.405`/`0.475` false-refusal rate).
- **NeurIPS 2024 IBM WikiContradict + RGB (`N = 603`, 10-seed, fixed 50/50 split):** Independent Decoupled 4-CRC holds `E[L_CRC] <= alpha` on 5/5 budgets (`0.007`–`0.154`) and outperforms coverage-only full-loss Binary CRC in 10-seed routing accuracy (`0.341`–`0.383` vs. `0.258`–`0.304`), while honestly highlighting that the compact 82M NLI model limits clean-answer utility (`0.000`–`0.219`) under tight `alpha`.
- **Live Mutation Sync (E9, `n=13` checks):** Reusing pre-edit CRC thresholds, matches full-rebuild freshness (`1.000` fresh acc, `0.000` stale leak) while cutting update latency `8.0x` for single-doc edits (`36.7 ms` vs. `292.6 ms`) and `2.8x` for 12-doc batches (`108.7 ms` vs. `300.6 ms`).

---

## Production Use Cases

- **Legal, Compliance & HR Policy Copilots:** Automatically supersede outdated policy drafts, keep EU/US regional branches distinct, and escalate genuine policy contradictions instead of guessing.
- **Finance & Billing Support:** Lossless table-row retrieval for fee schedules, SLA credit tiers, and strict RBAC/tenant isolation.
- **Hardware / SaaS Technical Support:** Exact SKU, firmware version (`v3.2` vs. `v3.12`), and error-code lookup without dense embedding drift.
- **Healthcare SOP & Regulated Knowledge Bases:** Finite-sample conformal abstention guarantees (`E[L] <= alpha`) for audit-ready AI safety.

---

## Offline Corpus Conflict Audit & Auto-Metadata Extraction

Beyond live QA, DECO-RAG runs **offline** over any raw folder of Markdown/text documents to detect contradictions, stale superseded pages, and regional/version scope splits without needing pre-labeled metadata:

```bash
# 1. Auto-extract (status, authority, effective_date, scope) from raw Markdown/text folders
uv run decorag extract-metadata path/to/docs/ --mode fast --output results/extracted_corpus.json

# 2. Run an offline conflict & stale-policy audit (outputs HTML, Markdown, and JSON reports)
uv run decorag audit path/to/docs/ --name "Company Knowledge Base" --out-dir results/audit_report

# 3. Reproduce real-world validation on 18 official unedited Python PEPs (python/peps)
uv run python scripts/validate_real_world_corpus.py
```

**Two-Stage Precision Verifier Results (Colab Tesla T4 GPU):**
- **18 Official Unedited Python PEPs (`python/peps`):** Upgrading from paragraph-level 82M `nli-distilroberta-base` (`27` stale flags with cross-topic noise) to sentence-aligned bidirectional **`DeBERTa-v3-large-mnli-fever-anli-ling-wanli`** + **`qwen2.5:7b` 3-way verifier** cut stale flags by **`81.5%`** (`27 -> 5`), eliminated **100% of unrelated cross-topic pairs**, and cleanly surfaced `PEP 649 -> 563`, `PEP 484 vs 563`, `PEP 440 -> 386`, and Python `3.11 / 3.12 / 3.13` release-schedule splits (with `3` global-vs-version `PEP 602` schedule flags remaining).
- **IBM WikiContradict vs. RGB Clean Pairs (`253` vs. `200`):** Upgrading from `82M DistilRoBERTa` (`AUROC = 0.497`, `30.0%` clean FAR) to sentence-aligned `DeBERTa-v3-large (min)` raised AUROC to **`0.644`** and slashed clean false alarms **`6x` to `5.0%`** (`85.1%` precision, `57.4 ms/pair`); combining with `qwen2.5:7b` lifted AUROC to **`0.654`** and recall@0.5 from `37.5% -> 66.0%`.
- **Negative Result on RGB Reranker Scaling:** Swapping `ms-marco-MiniLM-L-6-v2` for `BAAI/bge-reranker-large` did not lower RGB false refusals at `alpha=0.05` (`0.850` vs. `0.770`), confirming hard-distractor abstention requires answer-level verification rather than a larger retrieval reranker alone.

---

## Quickstart & Reproducing the Paper

```bash
# 1. Install dependencies (Python 3.11+ via uv)
uv sync --extra dev

# 2. Run linter and unit tests
uv run ruff check src tests scripts
uv run pytest -v

# 3. Evaluate DECO-RAG on ScopeConflict-Bench-200 (blind test split)
uv run decorag eval \
  --pipeline v2 \
  --dataset data/benchmarks/scope_conflict_200.json \
  --corpus data/corpus/enterprise_docs_200.json \
  --split test

# 4. Reproduce 20-seed CRC, cross-domain shift, and 10x distractor stress (E3-E5)
uv run python scripts/run_phase2_experiments.py

# 5. Reproduce external AAAI 2024 RGB and NeurIPS 2024 IBM WikiContradict benchmarks (E8a-b)
uv run python scripts/download_external_benchmarks.py
uv run python scripts/run_external_benchmarks.py

# 6. Reproduce live policy mutation and error taxonomy (E9)
uv run python scripts/run_e9_mutation_and_errors.py
```

---

## Repository Structure

```text
src/decorag/
  ingestion/parser.py             # Header-bound Markdown table parser + SHA-256 ChecksumSyncTracker
  ingestion/metadata_extractor.py # Zero-LLM & LLM ingest-time (status, authority, date, scope) extractor
  audit/auditor.py                # Offline corpus conflict/stale-policy auditor (JSON, Markdown, HTML)
  retrieval/qrrf.py               # Q-RRF query-adaptive lexical-dense fusion + reranking
  reasoning/spodeg.py          # Strict partial-order defeasible evidence graph + NLI/symbolic rebuttal
  reasoning/conformal.py       # Risk-Budgeted Decoupled 4-CRC + Binary TRAQ CRC
  security/firewall.py         # Pre-LLM prompt-injection sanitizer + post-LLM span verifier
  pipelines/                   # v0_naive, v1_hybrid, v1.5a/b/c baselines, v2_deco_rag
  baselines/                   # LlamaIndex & LightRAG adapters
  eval/                        # Metrics, BEIR runner, permutation significance tests
data/
  corpus/enterprise_docs_200.json
  benchmarks/scope_conflict_200.json
notebooks/
  deco_rag_kaggle_experiments.ipynb
paper/
  deco_rag_paper.pdf           # Compiled research paper
  deco_rag_paper.tex           # LaTeX source + references.bib
  arxiv_submission.zip         # Flat arXiv upload package
results/
  EXPERIMENT_REPORT.md         # Consolidated E1-E9 report
  kaggle_phase3/results/       # Raw Kaggle T4x2 multi-LLM scorecards & significance tests
```

---

## Citation

If you use **DECO-RAG** or **ScopeConflict-Bench-200** in academic or production work, please cite:

```bibtex
@misc{dhariwal2026decorag,
  title  = {DECO-RAG: Defeasible Partial-Order Reasoning and Risk-Budgeted Conformal Control for Conflict-Safe Retrieval-Augmented Generation},
  author = {Dhariwal, Nitesh},
  year   = {2026},
  url    = {https://github.com/dhariwal2792/deco-rag}
}
```

## License

MIT License. See [LICENSE](LICENSE).
