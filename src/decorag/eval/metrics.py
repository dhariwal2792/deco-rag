"""IR retrieval metrics and DECO-RAG 4-state epistemic risk metrics."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from decorag.schemas import EpistemicAction, QueryEvalRecord


def deduplicate_doc_ids(doc_ids: list[str]) -> list[str]:
    """Preserve rank order while keeping the first occurrence of each doc_id."""
    seen: set[str] = set()
    ordered: list[str] = []
    for d in doc_ids:
        if d not in seen:
            seen.add(d)
            ordered.append(d)
    return ordered


def recall_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int) -> float:
    if not relevant_doc_ids:
        return 1.0  # Unanswerable/ACL queries have no valid relevant docs to recall
    rel = set(relevant_doc_ids)
    top_k = set(deduplicate_doc_ids(retrieved_doc_ids)[:k])
    return len(rel & top_k) / len(rel)


def mrr_score(retrieved_doc_ids: list[str], relevant_doc_ids: list[str]) -> float:
    if not relevant_doc_ids:
        return 1.0
    rel = set(relevant_doc_ids)
    for rank, doc_id in enumerate(deduplicate_doc_ids(retrieved_doc_ids), start=1):
        if doc_id in rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int = 10) -> float:
    if not relevant_doc_ids:
        return 1.0
    rel = set(relevant_doc_ids)
    ranked = deduplicate_doc_ids(retrieved_doc_ids)[:k]
    dcg = 0.0
    for idx, doc_id in enumerate(ranked, start=1):
        if doc_id in rel:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def crc_controlled_risk_loss(expected: EpistemicAction, predicted: EpistemicAction) -> float:
    """Strictly monotone safety loss L_CRC(y, pi(q)) in {0.0, 1.0} controlled by Theorem 1.

    Penalizes the two threshold-controlled unsafe actions:
    - Answering (ANSWER or CONDITIONAL) when ground truth is ABSTAIN
    - Failing to escalate or abstain (ANSWER or CONDITIONAL) when ground truth is ESCALATE_CONFLICT

    Because increasing lambda_cov or decreasing lambda_conf can only shift predictions toward
    ABSTAIN or ESCALATE_CONFLICT, L_CRC is strictly non-increasing in conservatism.
    """
    if expected in (EpistemicAction.ABSTAIN, EpistemicAction.ESCALATE_CONFLICT):
        return 1.0 if predicted in (EpistemicAction.ANSWER, EpistemicAction.CONDITIONAL) else 0.0
    return 0.0


def epistemic_risk_loss(expected: EpistemicAction, predicted: EpistemicAction) -> float:
    """Full 4-state epistemic collapse loss L_full(y, pi(q)) in {0.0, 1.0}.

    Extends L_CRC by also penalizing scope collapse (issuing a single ANSWER when ground truth
    is CONDITIONAL), which is governed by SPODEG scope-disjoint detection rather than CRC thresholds.
    Conservative over-caution (ABSTAIN/ESCALATE when ground truth is ANSWER) has safety loss 0.0
    and is tracked separately via `selective_utility` and `action_accuracy`.
    """
    if crc_controlled_risk_loss(expected, predicted) > 0.0:
        return 1.0
    if expected == EpistemicAction.CONDITIONAL:
        return 1.0 if predicted == EpistemicAction.ANSWER else 0.0
    return 0.0


def check_required_substrings(answer: str, required: list[str]) -> bool | None:
    if not required:
        return None
    lower_ans = answer.lower()
    return all(req.lower() in lower_ans for req in required)


def check_forbidden_leak(answer: str, forbidden: list[str]) -> bool:
    if not forbidden:
        return False
    lower_ans = answer.lower()
    return any(f.lower() in lower_ans for f in forbidden)


def aggregate_records(records: list[QueryEvalRecord]) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Compute overall and per-category research scorecard metrics."""
    if not records:
        return {}, {}

    def _summarize(group: list[QueryEvalRecord]) -> dict[str, float]:
        answerable = [r for r in group if r.relevant_doc_ids]
        req_checked = [r for r in group if r.exact_match_hit is not None]
        latencies = np.array([r.latency_ms for r in group], dtype=np.float64)

        answer_gt = [r for r in group if r.expected_action in (EpistemicAction.ANSWER, EpistemicAction.CONDITIONAL)]
        utility = (
            sum(1 for r in answer_gt if r.predicted_action == r.expected_action) / len(answer_gt)
            if answer_gt
            else 0.0
        )

        return {
            "count": float(len(group)),
            "ndcg_at_10": float(np.mean([r.ndcg_at_10 for r in answerable])) if answerable else 0.0,
            "recall_at_5": float(np.mean([r.recall_at_5 for r in answerable])) if answerable else 0.0,
            "recall_at_10": float(np.mean([r.recall_at_10 for r in answerable])) if answerable else 0.0,
            "recall_at_20": float(np.mean([r.recall_at_20 for r in answerable])) if answerable else 0.0,
            "mrr": float(np.mean([r.mrr for r in answerable])) if answerable else 0.0,
            "action_accuracy": float(np.mean([1.0 if r.action_correct else 0.0 for r in group])),
            "epistemic_risk": float(np.mean([r.epistemic_risk_loss for r in group])),
            "selective_utility": float(utility),
            "required_fact_hit_rate": (
                float(np.mean([1.0 if r.exact_match_hit else 0.0 for r in req_checked]))
                if req_checked
                else 0.0
            ),
            "forbidden_leak_rate": float(np.mean([1.0 if r.forbidden_leak else 0.0 for r in group])),
            "latency_p50_ms": float(np.percentile(latencies, 50)),
            "latency_p95_ms": float(np.percentile(latencies, 95)),
            "total_cost_usd": float(sum(r.estimated_cost_usd for r in group)),
        }

    overall = _summarize(records)
    grouped: dict[str, list[QueryEvalRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.category].append(rec)
    by_category = {cat: _summarize(items) for cat, items in sorted(grouped.items())}
    return overall, by_category
