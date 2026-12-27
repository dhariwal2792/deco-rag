![DECO-RAG: Conflict-Safe Enterprise RAG](assets/social_preview.png)

# DECO-RAG: Conflict-Safe Enterprise RAG with Partial-Order Reasoning & Conformal Risk Control

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/dhariwal2792/deco-rag/blob/main/paper/deco_rag_paper.pdf)
[![RealConflict-1000](https://img.shields.io/badge/Benchmark-RealConflict--1000-ff9d00.svg?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/dhariwal27/RealConflict-1000)
[![ScopeConflict-Bench-200](https://img.shields.io/badge/Dataset-ScopeConflict--Bench--200-ffcc4d.svg?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/dhariwal27/ScopeConflict-Bench-200)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f.svg)](LICENSE)

**DECO-RAG** (*Defeasible Partial-Order Conformal Risk-Controlled RAG*) is an open-source, lightweight neuro-symbolic retrieval and reasoning layer for **enterprise Retrieval-Augmented Generation (RAG)**, **knowledge conflict resolution**, **hallucination prevention**, and **prompt-injection defense**.

Standard vector RAG pipelines (such as Naive RAG and default LlamaIndex), scalar credibility rankers, and binary conformal RAG gates silently break when enterprise documents contain **superseded drafts**, **region- or version-scoped rules (EU vs. US, v3.2 vs. v3.12)**, **unresolved active contradictions**, **structured SKU pricing tables**, **role-based access control (RBAC/ACL)** boundaries, or **indirect prompt injections**. DECO-RAG addresses all six failure modes with **zero extra LLM calls** and a finite-sample **Conformal Risk Control** guarantee (`E[L_CRC] <= alpha`).

- **RealConflict-v1.4 Companion Benchmark (`455` Header-Free Queries, `242` Doc Components, Zero IETF Formatting/Length Giveaways, 50/50 Randomized Order, 0% Agreeing Superseded Pairs, 20-Seed Content-Aware CV + `GroupedExactSplit` + `CE-LCRC v3`):** Hosted in this GitHub repository at [`data/benchmarks/realconflict_1000/v14_full.jsonl`](data/benchmarks/realconflict_1000/v14_full.jsonl) (and [`results/realconflict_v14_final/v14_full.jsonl`](results/realconflict_v14_final/v14_full.jsonl)) | [`benchmarks/realconflict/README.md`](benchmarks/realconflict/README.md) | Full `v1.4` changelog & `v1.3` vs. `v1.4` audit: [`results/V14_CHANGES_AND_FULL_REPORT.md`](results/V14_CHANGES_AND_FULL_REPORT.md). *(Note: [dhariwal27/RealConflict-1000](https://huggingface.co/datasets/dhariwal27/RealConflict-1000) on Hugging Face currently holds archived `v1.1`/`v1.0` releases while 2-annotator human IAA via [`human_audit_sample_v14.csv`](data/benchmarks/realconflict_1000/human_audit_sample_v14.csv) is pending.)*
- **Research Paper (PDF):** [`paper/deco_rag_paper.pdf`](paper/deco_rag_paper.pdf) (LaTeX source: [`paper/deco_rag_paper.tex`](paper/deco_rag_paper.tex))
- **Enterprise Policy Benchmark (Hugging Face):** [dhariwal27/ScopeConflict-Bench-200](https://huggingface.co/datasets/dhariwal27/ScopeConflict-Bench-200) (hosts `README.md`, `enterprise_docs_200.json`, and `scope_conflict_200.json`; all code, `PEP-RealWorld-60`, `RealConflict-v1.4`, and result JSONs live in this GitHub repo)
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

### 2. Ablations, 5,000-Doc Scale, Author-Independent PEPs & External Benchmarks (v1.5 GPU Results)

- **Opt-In Self-Defending Check (Metadata Robustness):** Dropping status, authority, and scope while retaining `effective_date` keeps stale leak at `0.062` via date tie-breaking (`Acc = 87.0%`); stripping `effective_date` as well raises blind overall leak to `0.150` and supersession stale leak to **`0.875`** (`Acc = 79.0%`). Enabling the opt-in consistency check (`verify_metadata_consistency=True`; `0/2,814` false demotions on full-length PEPs) restores `Acc = 87.0%` and `SupLeak = 0.062` under both no-date drop and `100%` CMS header mislabeling on `ScopeConflict-Bench-200` (where stale docs carry title/heading deprecation cues), while honestly hitting `0.938` stale leak on realistic unmarked stale docs lacking prose cues.
- **5,000-Doc Templated Latency Stress Test (`5,029` chunks, T4 GPU):** Adding `4,941` templated active background policies (no added conflicts) preserves **`94.0%` Action Acc**, **`0.030` `L_CRC`**, **`95.5%` Utility**, and **`0.967` NDCG@10** at **`215.6 ms` p50** (`303.2 ms` p95, `+6.6 ms` over `v1_hybrid`).
- **18 Official Python PEPs — Offline Audit & Exploratory `PEP-RealWorld-60` QA:**
  - *Offline Audit with Lex-Specialis Citation Delegation (first `3,500` chars/PEP):* **`0`** false active conflicts, **`-88.9%`** stale flags (`27 -> 3`), **`2/2`** supersession recall, and **`2/3 (66.7%)`** supersession precision (`PEP 649->563`, `440->386`; `484 vs 563` is a false positive), plus `5` LOW-severity informational version-scope splits. *(Caveats: delegation rule tuned on the same 18 PEPs; PEPs include explicit `Status`/`Replaces` headers.)*
  - *Exploratory QA (`PEP-RealWorld-60`, 60 author-written questions over 18 external PEPs, `n_docs=18`, `Qwen2.5-7B`, `test=42`):* At `alpha=0.10`, DECO-RAG reaches `0.806` Fact Hit (`25/31` vs. Hybrid `23/31 = 0.742`, Naive `22/31 = 0.710`), ties Binary CRC in accuracy (`0.738`, `L_CRC = 0.048` vs. `0.024`, `L_full = 0.095` vs. `0.214`); at `alpha=0.15`, Binary CRC outperforms DECO-RAG (`0.738` vs. `0.690` acc, `0.238` vs. `0.286` `L_full`, equal `0.774` Fact Hit).
- **NeurIPS 2024 IBM WikiContradict + RGB (`N = 603`, Zero-LLM `QF-NLI` + `s_ans`):** Best of 7 zero-LLM detectors (`qf_claim_min`, `~111 ms/pair` incl. 2 SQuAD passes) reaches **`0.772` AUROC** (`60.1%` recall, `80.4%` precision, `18.5%` clean FAR). In 10-seed routing using composite `qf_neural` (`0.747` AUROC, `22.0%` clean FAR), DECO-RAG holds `E[L_CRC] <= alpha` (`0.049` at `alpha=0.20`, `47.4%` acc, `45.3%` clean utility, `33.6%` clean escalation rate), while Conflict-Aware Binary CRC shares the exact same `L_CRC` and clean utility (`0.091 / 0.550` at `alpha=0.25`).
- **AAAI 2024 RGB (`noise = 0.6, 0.8`, Zero-LLM SQuAD-2.0 `s_ans`):** `s_ans` + `s_blend` raises AUROC `0.757 -> 0.820` (`+6.3` pts) and 10-seed `alpha=0.15` answer utility `59.2% -> 75.4%` (`-40%` false refusals; 10-seed risk `0.151`, SE `0.010`), while ultra-tight `alpha=0.05` remains at `63.6%` false refusals (`0.0565` risk, SE `0.0055`).
- **BEIR SciFact, NFCorpus & FiQA (`BAAI/bge-large-en-v1.5`):** Eliminates static-RRF degradation on SciFact/NFCorpus (`p < 0.001`, matching dense `0.7364` vs. `0.7346` and `0.3714` vs. `0.3694`) and narrows the drop on FiQA (`+7.3` over static RRF: `0.6871` vs. `0.6139`, dense `0.7148`).
- **Live Mutation Sync (E9, `n=13` checks):** Matches full-rebuild freshness (`1.000` fresh acc, `0.000` stale leak) while cutting update latency `8.0x` for single-doc edits (`36.7 ms` vs. `292.6 ms`) and `2.8x` for 12-doc batches (`108.7 ms` vs. `300.6 ms`).

---

## Target Use Cases

- **Legal, Compliance & HR Policy Copilots (Governed Corpora):** Prune superseded policy drafts when lifecycle metadata is maintained, keep EU/US regional branches distinct, and escalate equal-authority contradictions for human review.
- **Finance & Billing Support:** Lossless table-row retrieval for fee schedules, SLA credit tiers, and pre-retrieval RBAC/tenant isolation.
- **Hardware / SaaS Technical Support:** Exact SKU, firmware version (`v3.2` vs. `v3.12`), and error-code lookup via query-adaptive lexical-dense fusion (`Q-RRF`).
- **Offline Policy & Knowledge-Base Triage:** Audit versioned document folders offline to surface stale superseded specs and version-scope splits for human line-by-line review (with calibrated conformal abstention bounds when exchangeable labeled calibration data is available).

---

## Offline Corpus Conflict Audit & Auto-Metadata Extraction

Beyond live QA, DECO-RAG runs **offline** over any raw folder of Markdown/text documents to detect contradictions, stale superseded pages, and regional/version scope splits without needing pre-labeled metadata. It can miss contradictions, especially ones written in everyday wording.

```bash
# 1. Auto-extract (status, authority, effective_date, scope) from raw Markdown/text folders
uv run decorag extract-metadata path/to/docs/ --mode fast --output results/extracted_corpus.json

# 2. Run an offline conflict & stale-policy audit (outputs HTML, Markdown, and JSON reports)
uv run decorag audit path/to/docs/ --name "Company Knowledge Base" --out-dir results/audit_report

# 3. Reproduce real-world validation on 18 official unedited Python PEPs (python/peps)
uv run python scripts/validate_real_world_corpus.py
```

**v1.5 Precision Verifier & Lex-Specialis Delegation Results (Colab Tesla T4 GPU):**
- **18 Official Unedited Python PEPs (`python/peps`, `n_docs=18`, first `3,500` chars/PEP, status-free LLM prompt):** Upgrading from paragraph-level 82M `nli-distilroberta-base` (`27` stale flags + `1` false active conflict) to sentence-aligned bidirectional **`DeBERTa-v3-large`** + status-free **`qwen2.5:7b` 3-way verifier** + **document-level lex-specialis citation delegation** eliminated all false active conflicts (`0`), cut stale flags **`-88.9%`** (`27 -> 3`), and achieved **`2/2` supersession recall and `2/3` (`66.7%`) supersession precision** (both true supersessions ranked top-2: `PEP 649->563`, `440->386`; `484 vs 563` is a false positive), plus `5` LOW-severity informational version-scope splits (`PEP 602` vs. `3.11 / 3.12 / 3.13`). Exposed in CLI via `--embed-model`, `--nli-model`, `--nli-aggregation`, `--max-chars`, `--top-k-neighbors`, and `--verify-all-llm`.
- **IBM WikiContradict vs. RGB Clean Pairs (`253` vs. `200`):** Upgrading from `82M DistilRoBERTa` (`AUROC = 0.497`) to zero-LLM **Query-Focused Claim-Pair NLI** (`qf_claim_min`, SQuAD-2.0 answer-span localization + bidirectional `DeBERTa-v3-large`, `64 ms/pair`) raised AUROC to **`0.772`** (`60.1%` recall, `80.4%` precision, `0.688` F1 — beating `qwen2.5:7b`'s `0.603` AUROC at `35x` lower latency).
- **AAAI 2024 RGB Answerability (`s_ans`):** Replacing topical reranking (`s_cov`, `0.757` AUROC; `BGE-reranker-large` did not reduce tight-alpha refusals) with zero-LLM SQuAD-2.0 answerability (`deepset/deberta-v3-large-squad2`, `23.3 ms/pair`) + `s_blend` lifted AUROC to **`0.820`** (`+6.3` pts) and raised `alpha = 0.15` answer utility from `59.2% -> 75.4%` (`-40%` false refusals).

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
