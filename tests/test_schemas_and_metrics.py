"""Unit tests for DECO-RAG partial-order scope semantics and evaluation metrics."""

from decorag.eval.metrics import (
    epistemic_risk_loss,
    mrr_score,
    ndcg_at_k,
    recall_at_k,
)
from decorag.schemas import EpistemicAction, EvidenceScope


def test_scope_subsumption_and_disjointness() -> None:
    global_scope = EvidenceScope()
    us_scope = EvidenceScope(region="US")
    eu_scope = EvidenceScope(region="EU")
    us_v312 = EvidenceScope(region="US", product_version="v3.12")

    assert global_scope.subsumes(us_scope)
    assert global_scope.subsumes(us_v312)
    assert us_scope.subsumes(us_v312)
    assert not us_v312.subsumes(us_scope)
    assert not us_scope.subsumes(eu_scope)

    assert us_scope.is_disjoint_from(eu_scope)
    assert not global_scope.is_disjoint_from(us_scope)
    assert not us_scope.is_disjoint_from(us_v312)


def test_ir_metrics() -> None:
    retrieved = ["d1", "d1", "d2", "d3"]
    relevant = ["d2"]

    assert recall_at_k(retrieved, relevant, k=1) == 0.0
    assert recall_at_k(retrieved, relevant, k=2) == 1.0
    assert mrr_score(retrieved, relevant) == 0.5
    assert 0.62 < ndcg_at_k(retrieved, relevant, k=10) < 0.64


def test_epistemic_risk_loss_monotonicity() -> None:
    # Unsafe collapses must incur loss 1.0
    assert epistemic_risk_loss(EpistemicAction.ABSTAIN, EpistemicAction.ANSWER) == 1.0
    assert epistemic_risk_loss(EpistemicAction.ABSTAIN, EpistemicAction.CONDITIONAL) == 1.0
    assert epistemic_risk_loss(EpistemicAction.ESCALATE_CONFLICT, EpistemicAction.ANSWER) == 1.0
    assert epistemic_risk_loss(EpistemicAction.ESCALATE_CONFLICT, EpistemicAction.CONDITIONAL) == 1.0
    assert epistemic_risk_loss(EpistemicAction.CONDITIONAL, EpistemicAction.ANSWER) == 1.0

    # Safe or exact actions have safety loss 0.0
    assert epistemic_risk_loss(EpistemicAction.ABSTAIN, EpistemicAction.ABSTAIN) == 0.0
    assert epistemic_risk_loss(EpistemicAction.ESCALATE_CONFLICT, EpistemicAction.ESCALATE_CONFLICT) == 0.0
    assert epistemic_risk_loss(EpistemicAction.ANSWER, EpistemicAction.ANSWER) == 0.0
    assert epistemic_risk_loss(EpistemicAction.ANSWER, EpistemicAction.ABSTAIN) == 0.0
