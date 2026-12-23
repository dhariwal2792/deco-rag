# RealConflict-1000: A Header-Free, Multi-Domain Benchmark for Typed Knowledge Conflicts in RAG

**RealConflict-1000** is a real-world, provenance-verified, multi-domain benchmark of **1,151 queries** (`1,011` unique document-disjoint groups; `cal=247`, `dev=162`, `test=742`) across **six public domains** designed to evaluate **5-way typed conflict detection**, **4-way decision-theoretic RAG routing**, and **grounded content safety** (Fact Hit, Stale Leakage, Scope Completeness, Conflict Transparency, False Refusal) under **Track A (Header-Free)** and **Track B (Native Metadata)**.

## Why RealConflict-1000?

Existing RAG conflict benchmarks test binary *conflict vs. no-conflict* on Wikipedia edits or synthetic perturbations. Real enterprise, technical, and legal knowledge bases exhibit **five distinct evidence states** requiring **four different actions**:

| Conflict Type | Required Action | Real-World Failure Mode Measured |
|---|---|---|
| `NONE` (`240`) | `ANSWER` | False refusal on unambiguous active evidence |
| `SUPERSEDED` (`233`) | `ANSWER` (current only) | **Stale Leakage Rate** (quoting obsolete RFC/PEP/API/policy/statute) |
| `SCOPE_DISJOINT` (`208`) | `CONDITIONAL` | **Scope Collapse** (collapsing EU GDPR vs. US CCPA, K8s v1.26 vs. v1.31, or country HR rules into one answer) |
| `ACTIVE_CONFLICT` (`223`) | `ESCALATE_CONFLICT` | Silent choice between competing active sources without surfacing the conflict |
| `UNANSWERABLE` (`247`) | `ABSTAIN` | Confident hallucination on near-miss domain-matched passages |

## Six Real-World Public Domains (Zero Synthetic Filler)

Every single passage is mined from an official public corpus with cryptographic SHA-256 hash, exact URL, identifier, revision/commit SHA, and open license:

| Domain | Public Source(s) | License | `NONE` | `SUPERSEDED` | `SCOPE_DISJOINT` | `ACTIVE_CONFLICT` | `UNANSWERABLE` | Total |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `ietf_rfcs` | IETF `rfc-index.xml`, RFC `.txt` corpus, Technical `errata.json` | IETF Trust | 38 | 49 | 24 | 62 | 40 | **213** |
| `wikipedia_matched` | IBM WikiContradict + matched English Wikipedia 2018-vs-current revisions | Apache-2.0 / CC-BY-SA-4.0 | 11 | 15 | 14 | 147 | 28 | **215** |
| `python_peps` | Full official `python/peps` repository (`749` PEPs) | CC0-1.0 | 60 | 52 | 23 | 14 | 53 | **202** |
| `gitlab_handbook` | GitLab Public Handbook + real git commit history & country benefits | MIT | 37 | 48 | 75 | 0 | 38 | **198** |
| `legal_privacy` | Official EU GDPR (99 Articles) & California CCPA (2018 AB-375 vs. current CPRA) | Public Domain | 49 | 26 | 40 | 0 | 48 | **163** |
| `kubernetes_docs` | Official `kubernetes/website` `release-1.26` vs. `release-1.31` + Deprecation Guide | CC-BY-4.0 | 45 | 43 | 32 | 0 | 40 | **160** |
| **Total** | **1,011 unique document-disjoint groups** | | **240** | **233** | **208** | **223** | **247** | **1,151** |

## Three-Tier Evaluation Protocol

1. **Track A (Header-Free, Primary Track):** Deterministic header sanitizer strips all explicit lifecycle/status metadata (`Status: Superseded`, `Superseded-By:`, `Obsoletes:`, `Obsoleted by:`, YAML frontmatter, Kubernetes `feature-state` shortcodes). Verified at **0 / 2,302 (0.0%) header leaks**.
2. **Track B (Native Metadata):** Original raw passages plus source-certified status/date/scope metadata, enabling exact measurement of the **Header-Reliance Gap**.
3. **Full-Corpus Retrieval Track:** Dense retrieval over all `2,302` header-free passages (`BAAI/bge-large-en-v1.5`: `Recall@5 = 0.739`, `Recall@10 = 0.816`, `NDCG@10 = 0.669`).

## Official Leaderboard (Held-Out Test Split, `n = 742`, Document-Disjoint)

| System | Track | Type Macro-F1 | Action Acc | `L_CRC` (Unsafe) | `L_full` | `E[Cost]` ↓ | Fact Hit | Stale Leak ↓ | Scope Comp | Conf Transp | False Refusal ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always-Answer (`Qwen2.5-7B`) | Track A | 0.068 | 0.414 | 0.404 | 0.586 | 5.86 | 0.534 | 0.351 | 0.848 | 0.382 | 0.000 |
| Always-Answer (`Llama-3.1-8B`) | Track A | 0.068 | 0.414 | 0.404 | 0.586 | 5.98 | 0.606 | 0.409 | 0.889 | 0.388 | 0.000 |
| Zero-Shot 5-Way (`Llama-3.1-8B`) | Track A | 0.217 | 0.424 | 0.395 | 0.576 | 5.58 | 0.532 | 0.266 | 0.759 | 0.171 | 0.000 |
| Zero-Shot 5-Way (`Qwen2.5-7B`) | Track A | 0.586 | 0.666 | 0.217 | 0.280 | 3.14 | 0.432 | 0.227 | 0.737 | 0.605 | 0.005 |
| `TRAQ`-Style Binary CRC ($\alpha=0.10$) | Track A | 0.232 | 0.551 | 0.208 | 0.329 | 3.78 | 0.450 | 0.299 | 0.570 | 0.382 | 0.186 |
| `CA-Bin` Conflict-Aware Binary CRC ($\alpha=0.10$) | Track A | 0.121 | 0.332 | 0.058 | 0.101 | 2.89 | 0.152 | 0.169 | 0.178 | 0.151 | 0.706 |
| Calibrated LLM-4Action (`Qwen2.5-7B` + 4-CRC, $\alpha=0.10$) | Track A | 0.171 | 0.287 | **0.000** | **0.000** | 1.56 | 0.401 | **0.000** | 0.370 | 0.882 | 0.192 |
| `DECO-RAG` Neural-Only (`QF-NLI` + `s_ans`, $\alpha=0.10$) | Track A | 0.235 | 0.383 | **0.000** | **0.000** | **1.35** | 0.371 | **0.000** | 0.493 | **0.954** | 0.186 |
| `DECO-RAG` Hybrid (`QF-NLI` + `Qwen2.5-7B`, $\alpha=0.10$) | Track A | 0.230 | 0.383 | **0.000** | **0.000** | 1.39 | 0.368 | **0.000** | 0.426 | 0.928 | 0.235 |
| `DECO-RAG` Hybrid (`QF-NLI` + `Qwen2.5-7B`, $\alpha=0.15$) | Track A | 0.426 | 0.602 | 0.062 | 0.120 | 2.11 | 0.368 | 0.208 | 0.426 | 0.750 | 0.235 |
| **`DECO-RAG` Hybrid (Native Metadata, $\alpha=0.10$)** | **Track B** | **0.648** | **0.706** | **0.040** | **0.040** | **1.47** | 0.400 | 0.195 | 0.426 | 0.829 | 0.235 |
| **`DECO-RAG` Hybrid (Native Metadata, $\alpha=0.15$)** | **Track B** | **0.694** | **0.739** | **0.055** | **0.055** | **1.56** | 0.368 | 0.214 | 0.426 | 0.776 | 0.235 |

### Headline Open Research Findings

1. **The Header-Reliance Gap (`-32.3` pts Action Acc):** With native metadata headers (Track B), `DECO-RAG` reaches **`0.648` Type Macro-F1** and **`70.6%` Action Acc** while holding finite-sample conformal safety (`L_CRC = 0.040 <= 0.10`). When headers are stripped (Track A), both `DECO-RAG` and `Calibrated LLM-4Action` must over-escalate to satisfy tight conformal risk bounds (`L_CRC = 0.000`, lowest expected cost `1.35`, but Action Acc drops to `38.3%` / `28.7%`).
2. **Safety vs. Utility Trade-Off in Binary CRC:** `TRAQ` fails on active conflicts (`L_CRC = 0.208`), while `CA-Bin` achieves safety (`L_CRC = 0.058`) only by refusing **`70.6%`** of answerable queries (`Fact Hit = 0.152`).
3. **Stale Leakage in Naive RAG:** Standard always-answer RAG pipelines leak obsolete rules on **`35.1%–40.9%`** of real-world superseded queries.

## Quickstart: Evaluate Your Own Model (GPT-4o / Claude / Gemini / Open-Weight)

```bash
# Evaluate GPT-4o on Track A (Header-Free)
export OPENAI_API_KEY="sk-..."
python benchmarks/realconflict/eval_api_models.py --provider openai --model gpt-4o --track header_free

# Evaluate Claude on Track A (Header-Free)
export ANTHROPIC_API_KEY="sk-ant-..."
python benchmarks/realconflict/eval_api_models.py --provider anthropic --model claude-3-7-sonnet-20250219 --track header_free

# Evaluate Gemini on Track A (Header-Free)
export GEMINI_API_KEY="..."
python benchmarks/realconflict/eval_api_models.py --provider gemini --model gemini-2.5-pro --track header_free
```

## Provenance, Verification & Human Audit Pack

- **Label Certification:** `1,004` (`87.2%`) items are deterministically certified by official upstream source provenance (`IETF Obsoletes` / Technical Errata, `PEP Superseded-By`, GitLab git commit diffs & country entity pages, Kubernetes `v1.26` vs. `v1.31` docs, California `2018 AB-375` vs. current CPRA statutes, EU GDPR vs. CA CCPA/CPRA); `147` (`12.8%`) active Wikipedia contradictions come verbatim from human-annotated IBM WikiContradict (NeurIPS 2024).
- **Cross-Family Automated Audit:** Every generated item passed deterministic grounding, zero-header-leakage, and zero-label-word-leakage audits plus independent verification by `Llama-3.1-8B` (`1,151 / 1,158 = 99.4%` passed naturalness & grounding; zero-shot 5-way header-free recovery by `Llama-3.1-8B` was `61.1%`, Cohen's $\kappa = 0.509$).
- **Human IAA Audit Pack:** A blinded stratified 150-item audit sheet (`data/benchmarks/realconflict_1000/human_audit_sample_150.csv`) and `benchmarks/realconflict/compute_iaa.py` are bundled for independent 2-annotator Cohen's $\kappa$ validation.
