![DECO-RAG: Conflict-Safe Enterprise RAG](assets/social_preview.png)

# DECO-RAG: Conflict-Safe Enterprise RAG with Partial-Order Reasoning & Conformal Risk Control

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/dhariwal2792/deco-rag/blob/main/paper/deco_rag_paper.pdf)
[![Hugging Face Dataset](https://img.shields.io/badge/Dataset-ScopeConflict--Bench--200-ffcc4d.svg?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/dhariwal27/ScopeConflict-Bench-200)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f.svg)](LICENSE)

**DECO-RAG** (*Defeasible Partial-Order Conformal Risk-Controlled RAG*) is an open-source, lightweight neuro-symbolic retrieval and reasoning layer for **enterprise Retrieval-Augmented Generation (RAG)**, **knowledge conflict resolution**, **hallucination prevention**, and **prompt-injection defense**.

Standard vector RAG pipelines (such as Naive RAG and default LlamaIndex), scalar credibility rankers (ConflictRAG-style), and binary conformal RAG gates (TRAQ) silently break when enterprise documents contain **superseded drafts**, **region- or version-scoped rules (EU vs. US, v3.2 vs. v3.12)**, **unresolved active contradictions**, **structured SKU pricing tables**, **role-based access control (RBAC/ACL)** boundaries, or **indirect prompt injections**. DECO-RAG fixes all six failure modes in under **75 ms** of local guardrail overhead with **zero extra LLM calls** and a finite-sample **Conformal Risk Control** guarantee (`E[L] <= alpha`).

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

### 1. Multi-LLM & Framework Shootout on ScopeConflict-Bench-200 (`test=100`, `alpha=0.05`, Kaggle T4x2, `BGE-large`)

| LLM | Pipeline | NDCG@10 | Action Acc | Epistemic Risk | Fact Hit | Leak | Index (s) | p50 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-7B` | `v0_naive` (Dense BGE-large) | 0.964 | 0.580 | 0.420 | 0.683 | 0.060 | 2.3 | 1,827 |
| `Qwen2.5-7B` | `v1_hybrid` (Tables + ACL + RRF) | 0.977 | 0.580 | 0.420 | 0.634 | 0.030 | 0.9 | 1,402 |
| `Qwen2.5-7B` | `LlamaIndex` (VectorStoreIndex) | 0.970 | 0.580 | 0.420 | 0.683 | 0.060 | 22.1 | 1,660 |
| `Qwen2.5-7B` | `v1.5b` (TRAQ Binary CRC) | 0.977 | 0.690 | 0.300 | 0.646 | 0.030 | 0.9 | 1,162 |
| `Qwen2.5-7B` | `v1.5c` (Astute 2-Step LLM-Judge) | 0.977 | 0.750 | 0.120 | 0.585 | 0.020 | 0.9 | 3,511 |
| `Qwen2.5-7B` | `v1.5a` (ConflictRAG-style scalar) | 0.977 | 0.800 | 0.030 | 0.634 | 0.020 | 0.9 | 907 |
| `Qwen2.5-7B` | `v2_no_po` (Ablation: no SPODEG) | 0.985 | 0.850 | 0.050 | 0.707 | 0.020 | 0.9 | 1,346 |
| `Qwen2.5-7B` | **`v2_deco_rag` (DECO-RAG Full)** | **0.985** | **0.940** | **0.050** | **0.707** | **0.010** | **0.9** | **1,404** |
| `Llama-3.1-8B` | `LlamaIndex` (VectorStoreIndex) | 0.970 | 0.580 | 0.420 | 0.488 | 0.050 | 8.9 | 3,388 |
| `Llama-3.1-8B` | `v1.5b` (TRAQ Binary CRC) | 0.977 | 0.690 | 0.300 | 0.634 | 0.030 | 0.9 | 1,006 |
| `Llama-3.1-8B` | `v1.5c` (Astute 2-Step LLM-Judge) | 0.977 | 0.740 | 0.240 | 0.622 | 0.010 | 0.9 | 4,049 |
| `Llama-3.1-8B` | `v1.5a` (ConflictRAG-style scalar) | 0.977 | 0.800 | 0.030 | 0.634 | **0.000** | 0.9 | 779 |
| `Llama-3.1-8B` | **`v2_deco_rag` (DECO-RAG Full)** | **0.985** | **0.940** | **0.050** | **0.707** | **0.010** | **0.9** | **1,327** |

*Paired sign-flip permutation significance (`B=2000`): DECO-RAG beats LlamaIndex, TRAQ, and Astute 2-Step LLM-Judge at `p = 0.0005`, and beats ConflictRAG-style scalar credibility and `v2_no_po` at `p = 0.0015`. Indexes `10x-24x` faster than LlamaIndex and runs `2.5x-3.0x` faster than 2-step LLM adjudication.*

### 2. Zero-Shot External Public Benchmarks

- **BEIR SciFact (`BAAI/bge-large-en-v1.5`):** **#1 overall** (`0.7364` NDCG@10, `0.9199` R@20; beats BM25 and static RRF at `p = 0.0005`).
- **BEIR NFCorpus (`BAAI/bge-large-en-v1.5`):** **#1 overall** (`0.3714` NDCG@10, `0.2319` R@20; beats BM25 and static RRF at `p = 0.0005`).
- **AAAI 2024 RGB (`noise = 0.6, 0.8`):** Holds `E[L] <= alpha` at every budget (`0.033` risk at `alpha = 0.05` vs. `0.500` Naive/LlamaIndex, `p = 0.0005`).
- **NeurIPS 2024 IBM WikiContradict + RGB (`N = 603`, 10-seed resampling):** Risk-Budgeted Decoupled 4-CRC satisfies `E[L] <= alpha` across all 5 tested budgets (`0.070` at `alpha = 0.10` vs. `0.372` TRAQ — **59% to 81% lower risk**, `p = 0.0005`, with `4.2%` clean false-alarm rate).
- **20-Seed CRC Resampling, Cross-Domain Shift & 10x Distractor Stress (E3-E5):** Zero degradation from `59 -> 559` documents (`0.982` NDCG@10, `94.0%` Action Acc, `0.050` risk).
- **Live Mutation & Self-Healing (E9):** `39.7 ms` 1-doc sync (`7.8x` faster than full rebuild), `100%` fresh accuracy, `0%` stale leaks, and automatic `ESCALATE_CONFLICT -> ANSWER` self-healing.

---

## Production Use Cases

- **Legal, Compliance & HR Policy Copilots:** Automatically supersede outdated policy drafts, keep EU/US regional branches distinct, and escalate genuine policy contradictions instead of guessing.
- **Finance & Billing Support:** Lossless table-row retrieval for fee schedules, SLA credit tiers, and strict RBAC/tenant isolation.
- **Hardware / SaaS Technical Support:** Exact SKU, firmware version (`v3.2` vs. `v3.12`), and error-code lookup without dense embedding drift.
- **Healthcare SOP & Regulated Knowledge Bases:** Finite-sample conformal abstention guarantees (`E[L] <= alpha`) for audit-ready AI safety.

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
  ingestion/parser.py          # Header-bound Markdown table parser + SHA-256 ChecksumSyncTracker
  retrieval/qrrf.py            # Q-RRF query-adaptive lexical-dense fusion + reranking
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
