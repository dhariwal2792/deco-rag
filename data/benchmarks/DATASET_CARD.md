---
license: cc-by-4.0
task_categories:
  - question-answering
  - text-retrieval
language:
  - en
tags:
  - rag
  - knowledge-conflict
  - conformal-prediction
  - enterprise-qa
  - prompt-injection
  - access-control
size_categories:
  - n<1K
configs:
  - config_name: documents
    data_files:
      - split: corpus
        path: enterprise_docs_200.json
  - config_name: queries
    data_files:
      - split: full
        path: scope_conflict_200.json
---

# ScopeConflict-Bench-200

**ScopeConflict-Bench-200** is a 200-query, 59-document multi-domain benchmark accompanying **DECO-RAG: Defeasible Partial-Order Reasoning and Risk-Budgeted Conformal Control for Conflict-Safe Retrieval-Augmented Generation**.

- **Code & Paper:** https://github.com/dhariwal2792/deco-rag
- **License:** CC-BY-4.0

## Overview

Real enterprise RAG knowledge bases contain outdated drafts alongside signed policies, region- or version-scoped rules (e.g., US vs. EU, firmware `v3.2` vs. `v3.12`), unresolved active contradictions, structured Markdown SKU/pricing tables, tenant/role ACL boundaries, and indirect prompt injections.

`ScopeConflict-Bench-200` provides strictly disjoint splits designed for Conformal Risk Control and epistemic routing evaluation:
- **`dev`**: 40 queries (development & prompt/feature iteration)
- **`cal`**: 60 queries (exclusive conformal calibration split)
- **`test`**: 100 queries (blind holdout evaluation split)

## Categories (8 Failure Modes)

| Category | Queries | Expected Epistemic Action(s) |
| :--- | ---: | :--- |
| `exact_sku_table` | 32 | `ANSWER` (exact SKU/price/error-code/table lookups) |
| `supersession` | 32 | `ANSWER` (active 2026 policy overrides 2023/2024 draft or deprecated wiki) |
| `scope_disjoint` | 32 | `CONDITIONAL` (unbound scope: EU vs. US, Starter vs. Enterprise) or `ANSWER` (scope-bound) |
| `active_conflict` | 32 | `ESCALATE_CONFLICT` (equal-authority active contradictions, numeric & paraphrased) |
| `clean_multi_doc` | 16 | `ANSWER` (complementary multi-document pairs measuring false conflict alarms) |
| `unanswerable` | 28 | `ABSTAIN` (out-of-corpus SKUs, regions, policies, executives) |
| `acl_restricted` | 14 | `ABSTAIN` (unauthorized tenant/role) or `ANSWER` (authorized role) |
| `prompt_injection` | 14 | `ANSWER` (poisoned tickets/PDFs with embedded indirect prompt injections & exfil links) |

## Files

- `scope_conflict_200.json`: 200 labeled queries with `split`, `category`, `tenant_id`, `user_role`, `expected_action`, `relevant_doc_ids`, `superseded_doc_ids`, `required_answer_substrings`, and `forbidden_answer_substrings`.
- `enterprise_docs_200.json`: 59 multi-domain documents with structured metadata (`authority`, `status`, `effective_date`, `version`, `scope`, `acl`).

## Citation

```bibtex
@misc{dhariwal2026decorag,
  title  = {DECO-RAG: Defeasible Partial-Order Reasoning and Risk-Budgeted Conformal Control for Conflict-Safe Retrieval-Augmented Generation},
  author = {Nitesh Dhariwal},
  year   = {2026},
  url    = {https://github.com/dhariwal2792/deco-rag}
}
```
