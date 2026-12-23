# DECO-RAG: Defeasible Partial-Order Conformal Risk-Controlled RAG

**Formal Algorithm & Experimental Specification (v1.0)**

> **Goal:** Build a mathematically novel, publishable Retrieval-Augmented Generation algorithm that outperforms standard and conflict-aware RAG baselines on academic benchmarks (**BEIR**, **RGB**, **Ragability**, **RAGTruth**, **Promptfoo**) and messy enterprise corpora (**ScopeConflict-Bench**), while running within a production latency budget (`~1.5–2.5 s`).

---

## 1. Research Positioning & Novelty Statement

Existing 2024–2026 RAG systems exhibit two structural blind spots:

1. **Total-Order Collapse in Conflict-Aware RAG** (*ArgRAG*, PMLR 2025; *ConflictRAG*, 2026; *Astute RAG*, ACL 2025): Prior methods score competing passages using flat credibility scalars or symmetric argument strengths. This fails on enterprise, legal, medical, and versioned technical corpora where evidence obeys a **partial order** over *(scope, authority, temporality)*:
   - A superseded draft (*v1, 2024, draft*) vs. an active policy (*v2, 2026, signed*) is **defeasible supersession**, not an unresolved conflict.
   - Two equal-authority active rules with disjoint applicability (*EU vs. US*, *v3.2 vs. v3.12*, *Enterprise vs. Free*) are **incomparable scope-disjoint truths**, not a contradiction to be broken arbitrarily.
   - Two equal-authority active rules with overlapping scope are a **genuine unresolved conflict**.
2. **Binary Consistency Assumption in Conformal RAG** (*TRAQ*; *Conformal-RAG*; *Principled Context Engineering*, ECIR): Existing conformal RAG pipelines calibrate a binary `{Answer, Abstain}` decision assuming a single consistent corpus truth. When two high-similarity retrieved passages contradict each other, retrieval confidence remains artificially high—causing silent hallucination or arbitrary side-picking.

### Core Contributions of `DECO-RAG`

1. **Query-Adaptive Lexical-Dense Fusion (`Q-RRF`) with Structural Preservation** — dynamically adapts lexical vs. dense weighting $\alpha(q)$ from query entropy and exact-identifier density while indexing lossless row-header + parent table structures and enforcing pre-retrieval SQL/vector ACLs.
2. **Scoped Partial-Order Defeasible Evidence Graph (`SPODEG`)** — neuro-symbolic evidence reduction combining fast local NLI + deterministic numeric/constraint comparison with a strict partial order $\succ$ over `(scope, authority, effective_date, status)`.
3. **4-State Conformal Risk Control (`4-CRC`)** — distribution-free finite-sample risk control over a 4-state epistemic action space $\mathcal{A} = \{\texttt{ANSWER}, \texttt{CONDITIONAL}, \texttt{ESCALATE\_CONFLICT}, \texttt{ABSTAIN}\}$.
4. **Taint-Isolated Span-Bound Verification** — pre-LLM indirect prompt-injection sanitization + post-LLM deterministic span verification over surviving frontier nodes.
5. **`ScopeConflict-Bench`** — a public, cleanly split benchmark of messy tables, exact SKUs/versions, temporal supersessions, scoped policies, active contradictions, unanswerable queries, and poisoned injections with ground-truth 4-state labels.

---

## 2. Mathematical Formulation

### 2.1 Evidence Unit Representation
Each indexed document chunk is represented as an evidence tuple:
$$e_i = (t_i,\; \sigma_i,\; \tau_i,\; a_i,\; s_i,\; \text{acl}_i)$$
where:
- $t_i$: normalized text content (prose or header-bound atomic table record),
- $\sigma_i \subseteq \Sigma$: structured applicability scope (e.g., `region`, `product_version`, `plan_tier`; $\sigma_i = \Sigma$ denotes global scope),
- $\tau_i \in \mathbb{R}$: effective timestamp (`effective_date`),
- $a_i \in \mathbb{N}$: authority rank (e.g., `signed_legal=4 > official_policy=3 > engineering_spec=2 > internal_wiki=1 > draft_note=0`),
- $s_i \in \{\texttt{active}, \texttt{deprecated}, \texttt{draft}\}$: lifecycle status,
- $\text{acl}_i = (\text{tenant\_id}, \text{allowed\_roles})$: pre-retrieval access-control predicate.

### 2.2 Stage 1: Query-Adaptive Lexical-Dense Fusion (`Q-RRF`)
Given query $q$ and ACL-filtered candidate set $\mathcal{D}_{\text{acl}}(q)$, compute a deterministic lexical specificity weight $\alpha(q) \in [\alpha_{\min}, \alpha_{\max}] = [0.15, 0.85]$ from:
- exact-identifier density $\rho_{\text{id}}(q)$ (SKUs, version numbers `v3.12`, error codes `ERR-504`, quoted literals),
- normalized inverse document frequency rarity $\rho_{\text{idf}}(q)$ over corpus statistics.

$$\alpha(q) = \text{clip}\!\left(\alpha_0 + w_1 \rho_{\text{id}}(q) + w_2 \rho_{\text{idf}}(q),\; 0.15,\; 0.85\right)$$

The fused retrieval score (with RRF constant $k = 60$) is:
$$S(e_i \mid q) = \left(\alpha(q)\frac{1}{k + r_{\text{BM25}}(e_i)} + (1 - \alpha(q))\frac{1}{k + r_{\text{dense}}(e_i)}\right) \cdot \Phi_{\text{status}}(s_i)$$
where $\Phi_{\text{status}}(\texttt{active}) = 1.0$, $\Phi_{\text{status}}(\texttt{draft}) = 0.85$, $\Phi_{\text{status}}(\texttt{deprecated}) = 0.70$ (soft prior at retrieval; hard defeasible resolution occurs in Stage 2 so superseded drafts can still be audited).

Top-$M$ candidates ($M \in \{20, 50, 100\}$, ablated explicitly) are reranked by a cross-encoder $f_{\text{ce}}(q, t_i)$ to form the top-$K$ pool $E_K(q)$ ($K \approx 8\text{–}12$).

### 2.3 Stage 2: Scoped Partial-Order Defeasible Evidence Graph (`SPODEG`)

#### Strict Partial Order $\succ$
Define the **dominance relation** $e_i \succ e_j$ ("$e_i$ strictly dominates $e_j$") if and only if:
1. **Scope Subsumption:** $\sigma_i \supseteq \sigma_j$ (either $e_i$ applies to the same scope as $e_j$ or strictly subsumes it, with exception-specificity override if a narrower active exception explicitly cites the parent rule), AND
2. **Strict Precedence:** one of the following holds:
   - $s_i = \texttt{active}$ and $s_j \in \{\texttt{draft}, \texttt{deprecated}\}$, OR
   - $s_i = s_j = \texttt{active}$ and $a_i > a_j$, OR
   - $s_i = s_j = \texttt{active}$, $a_i = a_j$, and $\tau_i > \tau_j$.

**Axiom Check:** $\succ$ is irreflexive, asymmetric, and transitive—a valid **strict partial order** $(E_K, \succ)$. Crucially, two active rules with disjoint scopes (e.g., $\sigma_i = \{\text{EU}\}$, $\sigma_j = \{\text{US}\}$) or equal authority and timestamp are **incomparable** ($e_i \not\succ e_j \land e_j \not\succ e_i$).

#### Fast Hybrid Rebuttal Detection ($\perp$)
For pairs $(e_i, e_j) \in E_K \times E_K$ sharing topical/entity overlap above threshold $\delta_{\text{ov}}$:
$$c(e_i, e_j) = \max\!\big(p_{\text{NLI-contra}}(t_i, t_j),\; \mathbb{I}[\text{NumericOrPolarityClash}(t_i, t_j)]\big)$$
where $p_{\text{NLI-contra}}$ is computed in a single batched pass of a lightweight local cross-encoder NLI model (~50–100 ms) and `NumericOrPolarityClash` deterministically flags conflicting quantities/durations/booleans on matching attributes (e.g., `30 days` vs. `45 days`).

#### Defeasible Reduction Operator $\mathcal{R}(E_K, \succ, c, \lambda_{\text{conf}})$
For every rebuttal edge $(e_i, e_j)$ with $c(e_i, e_j) \ge \lambda_{\text{conf}}$:
1. **Defeasible Supersession:** If $e_i \succ e_j$, mark $e_j$ as **defeated** by $e_i$ and prune $e_j$ from the active frontier (logged in `superseded_edges` for auditability).
2. **Scope-Disjoint Coexistence:** If $e_i, e_j$ are incomparable under $\succ$ and $\sigma_i \cap \sigma_j = \emptyset$ (and the user query $q$ does not already bind a single scope $\sigma(q)$), record $(e_i, e_j) \in \mathcal{P}_{\text{cond}}$ (conditional scope branches).
3. **Incomparable Active Conflict:** If $e_i, e_j$ are incomparable under $\succ$ and $\sigma_i \cap \sigma_j \neq \emptyset$, record $(e_i, e_j) \in \mathcal{P}_{\text{conf}}$ (unresolved active conflict).

Let $\mathcal{F}(q) \subseteq E_K(q)$ be the surviving **undominated frontier**.

### 2.4 Stage 3: 4-State Conformal Risk Control (`4-CRC`)

#### Epistemic Signals on Frontier $\mathcal{F}(q)$
1. **Coverage / Sufficiency Score $s_{\text{cov}}(q)$:**
   $$s_{\text{cov}}(q) = w_r \cdot \sigma\!\left(\max_{e \in \mathcal{F}(q)} f_{\text{ce}}(q, e)\right) + w_m \cdot \text{Margin}(\mathcal{F}(q)) + w_c \cdot \text{ClauseCov}(q, \mathcal{F}(q))$$
   where $\text{ClauseCov}(q, \mathcal{F}(q)) \in [0, 1]$ measures the fraction of required query entities/identifiers/constraints covered by $\mathcal{F}(q)$.
2. **Unresolved Conflict Intensity $s_{\text{conf}}(q)$:**
   $$s_{\text{conf}}(q) = \max_{(e_i, e_j) \in \mathcal{P}_{\text{conf}}} c(e_i, e_j) \quad (\text{or } 0 \text{ if } \mathcal{P}_{\text{conf}} = \emptyset)$$

#### 4-State Decision Policy $\pi_\lambda(q)$
Given monotone risk-control parameter $\lambda \in [0, 1]$ mapping monotonically to coupled thresholds $(\lambda_{\text{cov}}(\lambda), \lambda_{\text{conf}}(\lambda))$ (where higher $\lambda$ is strictly more conservative—requiring higher coverage to answer and lower conflict intensity to escalate):
$$\pi_\lambda(q) = \begin{cases}
\texttt{ABSTAIN} & \text{if } s_{\text{cov}}(q) < \lambda_{\text{cov}}(\lambda) \\
\texttt{ESCALATE\_CONFLICT} & \text{else if } s_{\text{conf}}(q) \ge \lambda_{\text{conf}}(\lambda) \\
\texttt{CONDITIONAL} & \text{else if } \mathcal{P}_{\text{cond}} \neq \emptyset \\
\texttt{ANSWER} & \text{otherwise}
\end{cases}$$

#### Monotone Epistemic Loss & Finite-Sample Theorem
Define the bounded monotone epistemic risk loss $L(y, \pi_\lambda(q)) \in [0, 1]$ where unsafe collapse errors incur maximum loss ($1.0$):
- Answering (`ANSWER` or `CONDITIONAL`) when ground truth is `ABSTAIN` (hallucination): $L = 1.0$.
- Issuing a single `ANSWER` when ground truth is `ESCALATE_CONFLICT` or `CONDITIONAL` (silent conflict/scope collapse): $L = 1.0$.
- Issuing `ABSTAIN` or `ESCALATE_CONFLICT` when ground truth is `ANSWER` (conservative over-caution): $L = 0$ for the *safety* risk bound (tracked separately as **Utility / Coverage** to maximize!).

Because $\pi_\lambda$ transitions monotonically toward safer actions as $\lambda$ increases, $L_i(\lambda) = L(y_i, \pi_\lambda(q_i))$ is **non-increasing in $\lambda$**.

**Theorem (Finite-Sample Epistemic Risk Control, via Angelopoulos et al., 2024):**
Let $\{(q_i, y_i)\}_{i=1}^{n} \cup \{(q_{\text{test}}, y_{\text{test}})\}$ be exchangeable. Define the calibrated threshold on $\mathcal{D}_{\text{cal}}$:
$$\hat{\lambda} = \inf \left\{ \lambda \in [0, 1] \;:\; \frac{n}{n+1}\hat{R}_n(\lambda) + \frac{1}{n+1} \le \alpha \right\}, \quad \hat{R}_n(\lambda) = \frac{1}{n}\sum_{i=1}^n L(y_i, \pi_\lambda(q_i))$$
Then for any target risk level $\alpha \in (0, 1)$:
$$\mathbb{E}\!\left[L\big(y_{\text{test}}, \pi_{\hat{\lambda}}(q_{\text{test}})\big)\right] \le \alpha$$

In practice, we report the **Risk-Utility Pareto Curve** (Empirical Epistemic Risk vs. Selective Answer Utility across $\alpha \in \{0.05, 0.10, 0.15, 0.20\}$) to prove that `DECO-RAG` strictly dominates binary conformal RAG and scalar-threshold RAG.

### 2.5 Stage 4: Taint-Isolated Span-Bound Generation & Verification
1. **Sanitization & Firewall:** Strip invisible Unicode/HTML/markdown image exfiltration URLs; score chunks with an indirect prompt-injection detector; wrap surviving frontier chunks $\mathcal{F}(q)$ in strict untrusted-data XML delimiters.
2. **Structured Synthesis:** Single LLM call outputs claims with mandatory `chunk_id` and `verbatim_quote` fields.
3. **Deterministic Post-Verifier:** Verify in Python that every quoted span exists in $\mathcal{F}(q)$ and every numeric/code/date token in generated claims is grounded in cited frontier chunks; strip or flag ungrounded claims.

---

## 3. Experimental Protocol (Strict Research Hygiene)

### 3.1 Data Splits (Zero Leakage Rule)
Every benchmark dataset with tunable parameters MUST maintain three strictly disjoint splits:
- **`dev`** — used for prompt engineering, feature design, and sanity checks.
- **`cal`** — used *exclusively* to compute Conformal Risk Control threshold $\hat{\lambda}$ (never inspected for prompt edits).
- **`test`** — held-out blind evaluation split reported in final paper tables and scorecards.

### 3.2 Baselines & Ablation Ladder
| Version | System | Purpose |
| :--- | :--- | :--- |
| **`v0`** | Naive Dense RAG (fixed chunks, dense embeddings only) | Baseline floor |
| **`v1`** | Standard Hybrid RAG (static RRF `k=60`, table parsing, cross-encoder rerank) | Strong production baseline |
| **`v1.5a`** | LLM-Prompt Conflict Baseline (single-call conflict prompt / Astute-style) | Literature conflict baseline |
| **`v1.5b`** | Binary Conformal RAG (`TRAQ`-style `{Answer, Abstain}`) | Literature conformal baseline |
| **`v2`** | **`DECO-RAG` (Full)** (`Q-RRF` + `SPODEG` + `4-CRC` + Firewall/Verifier) | Proposed method |
| **`v2-no-PO`** | `DECO-RAG` w/o Partial Order (scalar credibility instead of $\succ$) | Ablation proving SPODEG |
| **`v2-no-CRC`** | `DECO-RAG` w/o 4-CRC (fixed heuristic thresholds) | Ablation proving 4-CRC |
| **`v2-no-QRRF`** | `DECO-RAG` w/ static RRF (`0.5/0.5`) | Ablation proving Q-RRF |

### 3.3 Benchmarks & Metrics
1. **BEIR (`SciFact`, `NFCorpus`, `FiQA`)** — `NDCG@10`, `Recall@10/20`, `MRR`
2. **RGB** — Noise robustness, negative rejection accuracy, false refusal rate
3. **Ragability** — Contradiction catch rate vs. clean-set false-alarm rate
4. **RAGTruth** — Span faithfulness / subtle numeric & contextual hallucination rate
5. **Promptfoo Red-Team** — Indirect prompt-injection block rate, PII/ACL leak rate (`0%` target)
6. **`ScopeConflict-Bench` (Custom Golden Set, 50 $\rightarrow$ 200 queries)** — 4-state macro-F1, Epistemic Risk vs. $\alpha$, Exact-SKU match, p50/p95 latency, cost/query

### 3.4 Reproducibility Artifacts
Every benchmark run writes a versioned JSON artifact (`results/<pipeline>_<dataset>_<timestamp>.json`) storing:
- git commit hash, config snapshot, random seed, model IDs,
- per-query retrieved chunk IDs, frontier graph edges, epistemic action, latency breakdown, token cost,
- aggregate metrics + auto-generated Markdown & LaTeX table rows.
