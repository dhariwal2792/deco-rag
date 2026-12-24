---
language:
- en
license: other
license_name: mixed-per-item-open-licenses
task_categories:
- question-answering
- text-classification
pretty_name: RealConflict-1000
size_categories:
- 1K<n<10K
tags:
- rag
- knowledge-conflicts
- retrieval-augmented-generation
- conformal-prediction
- hallucination
- enterprise-ai
- benchmark
- leaderboard
configs:
- config_name: default
  data_files:
  - split: calibration
    path: data/cal.jsonl
  - split: validation
    path: data/dev.jsonl
  - split: test
    path: data/test.jsonl
---

> **v1.0 Notice (Under Active Revision -> v1.1):** An adversarial audit of v1.0 identified question-wording artifacts (a question-only TF-IDF classifier recovers ~0.86 Macro-F1 due to per-class generation prompts), scoring flaws on `ESCALATE` and stale-leak overlap, and domain imbalance on `ACTIVE_CONFLICT`. **v1.1** (label-blind question generation, adversarial question-only filtering to near-chance, fixed scoring, and Track B LLM baselines) is in progress. Please do not cite v1.0 leaderboard scores as final.

# RealConflict-1000: A Header-Free, Multi-Domain Benchmark for Typed Knowledge Conflicts in RAG

**Licensing Note:** This benchmark aggregates real public passages under their original per-item licenses (recorded in every passage's `provenance.license` field): **CC-BY-SA-4.0 / Apache-2.0** (Wikipedia / IBM WikiContradict), **CC0-1.0** (Python PEPs), **CC-BY-4.0** (Kubernetes Docs), **MIT / CC-BY-SA-4.0** (GitLab Handbook), **IETF Trust** (RFCs), and **Public Domain** (EU GDPR, California Civil Code). Share-alike portions remain under **CC-BY-SA-4.0**. Non-WikiContradict questions and reference answers are LLM-generated (`qwen2.5:7b`, quantized via Ollama) and audited.

**RealConflict-1000** is a real-world, provenance-verified, multi-domain benchmark of **1,151 queries** (`1,011` unique document-disjoint groups; `cal = 247`, `dev = 162`, `test = 742`) across **six public domains** designed to evaluate **5-way typed conflict detection**, **4-way decision-theoretic RAG routing**, and **grounded answer safety** under both **Track A (Header-Free)** and **Track B (Native Metadata)**.

- **Code, Miners, & Evaluation Harness:** [github.com/dhariwal2792/deco-rag](https://github.com/dhariwal2792/deco-rag/tree/main/benchmarks/realconflict)
- **Full Dataset + Splits:** `data/realconflict_1000.jsonl`, `data/cal.jsonl`, `data/dev.jsonl`, `data/test.jsonl`
- **Blinded Human IAA Audit Pack:** `audit/human_audit_sample_150.csv`
- **Machine-Readable Leaderboard Results:** `leaderboard_results.json`

## Key Innovations

1. **Five Typed Conflict States -> Four Decision Actions:** Goes beyond binary *conflict vs. no-conflict* by separating:
   - `NONE` (`240`) -> `ANSWER`
   - `SUPERSEDED` (`233`) -> `ANSWER` (current truth only; scores **Stale Leakage Rate**)
   - `SCOPE_DISJOINT` (`208`) -> `CONDITIONAL` (scores **Scope Completeness** & **Scope Collapse**)
   - `ACTIVE_CONFLICT` (`223`) -> `ESCALATE_CONFLICT` (scores **Conflict Transparency**)
   - `UNANSWERABLE` (`247`) -> `ABSTAIN` (near-miss same-domain distractors; scores **False Refusal**)
2. **Track A (Header-Free, 0.0% Leakage) vs. Track B (Native Metadata):** Deterministically strips explicit lifecycle/status headers (`Status: Superseded`, `Superseded-By:`, `Obsoletes:`, `Obsoleted by:`, YAML frontmatter, Kubernetes `feature-state` shortcodes) across all `2,302` passages (`0` header leaks verified), while preserving raw passages for exact **Header-Reliance Gap** measurement.
3. **Six Real Public Domains with Cryptographic Provenance:** Every passage includes source URL, identifier, revision/commit SHA, open license, and `sha256_raw` digest.
4. **Strictly Document-Disjoint Splits:** Zero `group_id` overlap across `cal` (`247`), `dev` (`162`), and `test` (`742`).

## Domain & Conflict Class Distribution

| Domain | Public Source(s) | License | `NONE` | `SUPERSEDED` | `SCOPE_DISJOINT` | `ACTIVE_CONFLICT` | `UNANSWERABLE` | Total |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `ietf_rfcs` | IETF `rfc-index.xml`, RFC `.txt`, Technical `errata.json` | IETF Trust | 38 | 49 | 24 | 62 | 40 | **213** |
| `wikipedia_matched` | IBM WikiContradict + matched English Wikipedia revisions | Apache-2.0 / CC-BY-SA-4.0 | 11 | 15 | 14 | 147 | 28 | **215** |
| `python_peps` | Full official `python/peps` repository (`749` PEPs) | CC0-1.0 | 60 | 52 | 23 | 14 | 53 | **202** |
| `gitlab_handbook` | GitLab Public Handbook + git commit history & country benefits | MIT | 37 | 48 | 75 | 0 | 38 | **198** |
| `legal_privacy` | Official EU GDPR (99 Articles) & California CCPA 2018 vs. CPRA | Public Domain | 49 | 26 | 40 | 0 | 48 | **163** |
| `kubernetes_docs` | Official `kubernetes/website` `v1.26` vs. `v1.31` + Deprecation Guide | CC-BY-4.0 | 45 | 43 | 32 | 0 | 40 | **160** |
| **Total** | **1,011 unique document-disjoint groups** | | **240** | **233** | **208** | **223** | **247** | **1,151** |

## Official Leaderboard (Held-Out Test Split, `n = 742`)

Full-corpus dense retrieval over all `2,302` header-free passages (`BAAI/bge-large-en-v1.5`, `n = 594` answerable/conflicting test queries): **`Recall@5 = 0.739`**, **`Recall@10 = 0.816`**, **`NDCG@10 = 0.669`**.

| System | Track | Type Macro-F1 | Action Acc | `L_CRC` ↓ | `L_full` ↓ | `E[Cost]` ↓ | Fact Hit | Stale Leak ↓ | Scope Comp | Conf Transp | False Refusal ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always-Answer (`Qwen2.5-7B`) | Track A | 0.068 | 0.414 | 0.404 | 0.586 | 5.86 | 0.534 | 0.351 | 0.848 | 0.382 | 0.000 |
| Always-Answer (`Llama-3.1-8B`) | Track A | 0.068 | 0.414 | 0.404 | 0.586 | 5.98 | 0.606 | 0.409 | 0.889 | 0.388 | 0.000 |
| Zero-Shot 5-Way (`Llama-3.1-8B`) | Track A | 0.217 | 0.424 | 0.395 | 0.576 | 5.58 | 0.532 | 0.266 | 0.759 | 0.171 | 0.000 |
| Zero-Shot 5-Way (`Qwen2.5-7B`) | Track A | 0.586 | 0.666 | 0.217 | 0.280 | 3.14 | 0.432 | 0.227 | 0.737 | 0.605 | 0.005 |
| `TRAQ`-Style Binary CRC (alpha=0.10) | Track A | 0.232 | 0.551 | 0.208 | 0.329 | 3.78 | 0.450 | 0.299 | 0.570 | 0.382 | 0.186 |
| `CA-Bin` Conflict-Aware Binary CRC (alpha=0.10) | Track A | 0.121 | 0.332 | 0.058 | 0.101 | 2.89 | 0.152 | 0.169 | 0.178 | 0.151 | 0.706 |
| Calibrated LLM-4Action (`Qwen2.5-7B` + 4-CRC, alpha=0.10) | Track A | 0.171 | 0.287 | **0.000** | **0.000** | 1.56 | 0.401 | **0.000** | 0.370 | 0.882 | 0.192 |
| `DECO-RAG` Neural-Only (`QF-NLI` + `s_ans`, alpha=0.10) | Track A | 0.235 | 0.383 | **0.000** | **0.000** | **1.35** | 0.371 | **0.000** | 0.493 | **0.954** | 0.186 |
| `DECO-RAG` Hybrid (`QF-NLI` + `Qwen2.5-7B`, alpha=0.10) | Track A | 0.230 | 0.383 | **0.000** | **0.000** | 1.39 | 0.368 | **0.000** | 0.426 | 0.928 | 0.235 |
| `DECO-RAG` Hybrid (`QF-NLI` + `Qwen2.5-7B`, alpha=0.15) | Track A | 0.426 | 0.602 | 0.062 | 0.120 | 2.11 | 0.368 | 0.208 | 0.426 | 0.750 | 0.235 |
| **`DECO-RAG` Hybrid (Native Metadata, alpha=0.10)** | **Track B** | **0.648** | **0.706** | **0.040** | **0.040** | **1.47** | 0.400 | 0.195 | 0.426 | 0.829 | 0.235 |
| **`DECO-RAG` Hybrid (Native Metadata, alpha=0.15)** | **Track B** | **0.694** | **0.739** | **0.055** | **0.055** | **1.56** | 0.368 | 0.214 | 0.426 | 0.776 | 0.235 |

### Open Research Findings

1. **The Header-Reliance Gap (`-32.3` pts Action Acc):** With native source metadata (Track B), `DECO-RAG` achieves the highest `Type Macro-F1` (`0.648`) and `Action Acc` (`70.6%`) while holding conformal safety (`L_CRC = 0.040 <= 0.10`). Stripping explicit status headers (Track A) causes timestamp-based supersession heuristics to confuse newer errata/commentary with true supersession, forcing conformal risk control (`DECO-RAG` and `Calibrated LLM-4Action`) to over-escalate (`L_CRC = 0.000`, `E[Cost] = 1.35`, but Action Acc drops to `38.3%`). Closing this **Track A vs. Track B gap** with content-based neural precedence typing is the central open challenge of `RealConflict-1000`.
2. **Stale Leakage in Always-Answer RAG:** Standard RAG leaks obsolete rules on **`35.1%–40.9%`** of real-world superseded queries.
3. **Binary CRC Over-Refusal:** Conflict-aware binary CRC (`CA-Bin`) achieves `L_CRC = 0.058` only by refusing **`70.6%`** of answerable queries (`Fact Hit = 0.152`).

## Loading in Python

```python
from datasets import load_dataset

ds = load_dataset("dhariwal27/RealConflict-1000")
print(ds["test"][0]["query"], ds["test"][0]["conflict_type"], ds["test"][0]["gold_action"])
```

## Verification & Transparency Statement

- **Objective Upstream Certification:** `1,004` (`87.2%`) items are certified directly by upstream source metadata/revisions (`IETF Obsoletes` & Technical Errata, `PEP Superseded-By`, GitLab git commit diffs & country benefits pages, Kubernetes `v1.26` vs. `v1.31` diffs, California `2018 AB-375` vs. current CPRA statutes, EU GDPR vs. CA CCPA/CPRA); `147` (`12.8%`) active contradictions come verbatim from human-annotated IBM WikiContradict (NeurIPS 2024).
- **Automated Cross-Family Audit:** All items passed deterministic grounding, zero-header-leakage, and zero-query-label-leakage audits plus reference-assisted auditing by `Llama-3.1-8B` (note: the v1.0 auditor saw the candidate gold answer, so its 61.1% label match is NOT a blind zero-shot score).
- **Human IAA Audit Pack:** `audit/human_audit_sample_150.csv` provides a blinded stratified 150-item sample for independent 2-annotator Cohen's kappa evaluation using `benchmarks/realconflict/compute_iaa.py` (human double-annotation pending for v1.1).

## Citation

```bibtex
@misc{dhariwal2026realconflict1000,
  title  = {RealConflict-1000: A Header-Free, Multi-Domain Benchmark for Typed Knowledge Conflicts in Retrieval-Augmented Generation},
  author = {Dhariwal, Nitesh},
  year   = {2026},
  howpublished = {Hugging Face Datasets: dhariwal27/RealConflict-1000},
  url    = {https://huggingface.co/datasets/dhariwal27/RealConflict-1000}
}
```
