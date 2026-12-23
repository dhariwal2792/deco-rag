# DECO-RAG: Defeasible Partial-Order Reasoning and Risk-Budgeted Conformal Control for Conflict-Safe RAG

**DECO-RAG** (*Defeasible Partial-Order Conformal Risk-Controlled RAG*) is a lightweight neuro-symbolic retrieval and reasoning layer built for dynamic enterprise and regulated knowledge bases where documents contain superseded drafts, region- or version-scoped policies, unresolved active contradictions, structured SKU tables, role-based access boundaries, and indirect prompt injections.

- **Paper PDF:** [`paper/deco_rag_paper.pdf`](paper/deco_rag_paper.pdf) (LaTeX source in [`paper/deco_rag_paper.tex`](paper/deco_rag_paper.tex))
- **Benchmark Dataset (Hugging Face):** [dhariwal27/ScopeConflict-Bench-200](https://huggingface.co/datasets/dhariwal27/ScopeConflict-Bench-200)
- **Full Experiment Report (E1-E9):** [`results/EXPERIMENT_REPORT.md`](results/EXPERIMENT_REPORT.md)
- **Kaggle GPU Notebook:** [`notebooks/deco_rag_kaggle_experiments.ipynb`](notebooks/deco_rag_kaggle_experiments.ipynb)

## Core Components

1. **Q-RRF & Incremental Ingestion (`src/decorag/retrieval/qrrf.py`, `src/decorag/ingestion/parser.py`)**: Query-adaptive lexical-dense fusion paired with header-bound Markdown table-row chunking, pre-retrieval ACL filtering, and SHA-256 checksum sync (`39.7 ms` single-document live update, `7.8x` faster than full rebuild).
2. **SPODEG (`src/decorag/reasoning/spodeg.py`)**: A strict partial-order defeasible evidence graph over `(scope, status, authority, effective_date)` that separates *defeasible supersession*, *scope-disjoint conditional coexistence*, and *incomparable active conflict* in ~65 ms without extra LLM calls.
3. **Risk-Budgeted Decoupled 4-CRC (`src/decorag/reasoning/conformal.py`)**: A scale-invariant extension of Conformal Risk Control over `{ANSWER, CONDITIONAL, ESCALATE_CONFLICT, ABSTAIN}` with finite-sample epistemic risk guarantee `E[L] <= alpha`.
4. **Prompt-Injection Firewall & Span Verifier (`src/decorag/security/firewall.py`)**: Pre-LLM sanitization of untrusted evidence plus post-generation deterministic verification of numeric and technical claims.

## Headline Benchmark Results

### 1. Multi-LLM Shootout on ScopeConflict-Bench-200 (`test=100`, `alpha=0.05`, Kaggle T4x2, `BGE-large`)

| LLM | Pipeline | NDCG@10 | Action Acc | Epistemic Risk | Fact Hit | Leak | Index (s) | p50 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-7B` | `v0_naive` (Dense) | 0.964 | 0.580 | 0.420 | 0.683 | 0.060 | 2.3 | 1,827 |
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
| `Llama-3.1-8B` | **`v2_deco_rag` (DECO-RAG Full)** | **0.985** | **0.940** | **0.050** | **0.707** | 0.010 | **0.9** | **1,327** |

### 2. Zero-Shot External Public Benchmarks

- **BEIR SciFact (`BGE-large`):** #1 overall (`0.7364` NDCG@10, `0.9199` R@20; beats BM25 and static RRF at `p = 0.0005`).
- **BEIR NFCorpus (`BGE-large`):** #1 overall (`0.3714` NDCG@10, `0.2319` R@20; beats BM25 and static RRF at `p = 0.0005`).
- **AAAI 2024 RGB (`noise = 0.6, 0.8`):** Holds `E[L] <= alpha` across all tested risk budgets (`0.033` risk at `alpha = 0.05` vs `0.500` Naive/LlamaIndex, `p = 0.0005`).
- **NeurIPS 2024 IBM WikiContradict + RGB (`N = 603`, 10-seed resampling):** Risk-Budgeted Decoupled 4-CRC satisfies `E[L] <= alpha` on 5/5 risk budgets (`0.070` at `alpha = 0.10` vs `0.372` TRAQ, cutting risk by 59%-81%, `p = 0.0005`).
- **Live Mutation & Self-Healing (E9):** `39.7 ms` single-document checksum sync (`7.8x` faster than full rebuild), `100%` fresh accuracy, `0%` stale leaks, and automatic `ESCALATE_CONFLICT -> ANSWER` self-healing once a policy conflict is deprecated.

## Quickstart

```bash
# 1. Install dependencies (Python 3.11+ managed via uv)
uv sync --extra dev

# 2. Run linter and unit tests
uv run ruff check src tests scripts
uv run pytest -v

# 3. Evaluate DECO-RAG on ScopeConflict-Bench-200 (blind test split)
uv run decorag eval --pipeline v2 --dataset data/benchmarks/scope_conflict_200.json --corpus data/corpus/enterprise_docs_200.json --split test

# 4. Reproduce 20-seed CRC, cross-domain shift, and 10x distractor stress (E3-E5)
uv run python scripts/run_phase2_experiments.py

# 5. Reproduce external AAAI 2024 RGB and NeurIPS 2024 IBM WikiContradict benchmarks (E8a-b)
uv run python scripts/download_external_benchmarks.py
uv run python scripts/run_external_benchmarks.py

# 6. Reproduce live policy mutation and error taxonomy (E9)
uv run python scripts/run_e9_mutation_and_errors.py
```

## Citation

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
