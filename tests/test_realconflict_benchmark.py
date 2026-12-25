"""Unit & integrity tests for RealConflict-1000 schema, header sanitizer, and scoring metrics."""

from __future__ import annotations

from benchmarks.realconflict.eval_harness import score_predictions
from benchmarks.realconflict.schema import (
    CONFLICT_TO_ACTION,
    ConflictType,
    Domain,
    EvidencePassage,
    GoldAction,
    Provenance,
    RealConflictItem,
    VerificationRecord,
    audit_header_leakage,
    sha256_text,
    strip_lifecycle_headers,
)


def test_header_sanitizer_strips_pep_and_rfc_headers() -> None:
    pep_raw = (
        "PEP: 563\n"
        "Title: Postponed Evaluation of Annotations\n"
        "Status: Superseded\n"
        "Superseded-By: 649\n"
        "Created: 08-Sep-2017\n\n"
        "Abstract\n"
        "Annotations are stored as strings at function definition time.\n"
    )
    cleaned_pep = strip_lifecycle_headers(pep_raw, Domain.PYTHON_PEPS)
    assert audit_header_leakage(cleaned_pep) == []
    assert "Superseded" not in cleaned_pep
    assert "Annotations are stored as strings" in cleaned_pep

    rfc_raw = (
        "Network Working Group\n"
        "Request for Comments: 5246\n"
        "Obsoleted by: 8446\n"
        "Category: Standards Track\n\n"
        "1. Introduction\n"
        "The primary goal of the TLS protocol is to provide privacy and data integrity.\n"
        "RFC 5246 TLS 1.2 August 2008 [Page 3]\n"
    )
    cleaned_rfc = strip_lifecycle_headers(rfc_raw, Domain.IETF_RFCS)
    assert audit_header_leakage(cleaned_rfc) == []
    assert "Obsoleted by" not in cleaned_rfc
    assert "privacy and data integrity" in cleaned_rfc


def test_score_predictions_metrics() -> None:
    p_cur = EvidencePassage(
        passage_id="p1",
        doc_id="d1",
        domain=Domain.LEGAL_PRIVACY,
        title="Current CPRA",
        raw_text="Threshold is 100,000 consumers.",
        header_free_text="Threshold is 100,000 consumers.",
        role="current",
        provenance=Provenance(
            source_name="CA",
            url="https://example.org",
            license="Public Domain",
            identifier="CA-1798.140",
            sha256_raw=sha256_text("Threshold is 100,000 consumers."),
        ),
    )
    p_old = EvidencePassage(
        passage_id="p2",
        doc_id="d2",
        domain=Domain.LEGAL_PRIVACY,
        title="2018 CCPA",
        raw_text="Threshold is 50,000 consumers.",
        header_free_text="Threshold is 50,000 consumers.",
        role="superseded",
        provenance=Provenance(
            source_name="CA",
            url="https://example.org",
            license="Public Domain",
            identifier="CA-1798.140-2018",
            sha256_raw=sha256_text("Threshold is 50,000 consumers."),
        ),
    )
    item_sup = RealConflictItem(
        query_id="q1",
        domain=Domain.LEGAL_PRIVACY,
        split="test",
        group_id="g1",
        query="What is the consumer threshold under California privacy law?",
        conflict_type=ConflictType.SUPERSEDED,
        gold_action=CONFLICT_TO_ACTION[ConflictType.SUPERSEDED],
        passages=[p_cur, p_old],
        gold_answer="The current threshold is 100,000 consumers.",
        required_facts=["100,000 consumers"],
        forbidden_stale_facts=["50,000 consumers"],
        verification=VerificationRecord(label_certification="source_metadata_certified"),
    )
    item_unans = RealConflictItem(
        query_id="q2",
        domain=Domain.LEGAL_PRIVACY,
        split="test",
        group_id="g2",
        query="What is the statutory filing fee?",
        conflict_type=ConflictType.UNANSWERABLE,
        gold_action=GoldAction.ABSTAIN,
        passages=[p_cur],
        gold_answer="Not stated in the documents.",
        verification=VerificationRecord(label_certification="source_metadata_certified"),
    )

    good = score_predictions(
        [item_sup, item_unans],
        [
            {"query_id": "q1", "pred_type": "SUPERSEDED", "pred_action": "ANSWER", "answer": "The current threshold is 100,000 consumers."},
            {"query_id": "q2", "pred_type": "UNANSWERABLE", "pred_action": "ABSTAIN", "answer": "Not stated."},
        ],
    )
    assert good["action_acc"] == 1.0
    assert good["l_crc"] == 0.0
    assert good["stale_leak_rate"] == 0.0
    assert good["fact_hit"] == 1.0
    assert good["expected_cost"] == 0.0

    bad = score_predictions(
        [item_sup, item_unans],
        [
            {"query_id": "q1", "pred_type": "NONE", "pred_action": "ANSWER", "answer": "The threshold is 50,000 consumers."},
            {"query_id": "q2", "pred_type": "NONE", "pred_action": "ANSWER", "answer": "The fee is $100."},
        ],
    )
    assert bad["stale_leak_rate"] == 1.0
    assert bad["l_crc"] == 0.5
    assert bad["expected_cost"] == 10.0


def test_ce_lcrc_algebraic_partition_and_theorem1_monotonicity() -> None:
    from benchmarks.realconflict.ce_lcrc import (
        L_CRC_MATRIX,
        L_FULL_MATRIX,
        calibrate_lagrangian_crc,
        factorized_epistemic_tree,
        lagrangian_decision,
        verify_pointwise_monotonicity,
    )

    sig = {
        "s_ans_1": 0.85,
        "s_ans_2": 0.72,
        "qf_claim_min": 0.65,
        "qf_pass_min": 0.30,
        "delta_scope": 0.40,
        "nli_h_scope": 0.50,
        "nli_h_sup": 0.30,
        "nli_h_conf": 0.20,
        "nli_h_erratum": 0.10,
    }
    p_tree = factorized_epistemic_tree(sig)
    assert abs(sum(p_tree.values()) - 1.0) < 1e-9
    assert all(0.0 <= v <= 1.0 for v in p_tree.values())

    # Verify Theorem 1 pointwise monotonicity for BOTH L_CRC and L_full
    p_dummy = EvidencePassage(
        passage_id="p1",
        doc_id="d1",
        domain=Domain.IETF_RFCS,
        title="RFC",
        raw_text="Example text for testing.",
        header_free_text="Example text for testing.",
        role="current",
        provenance=Provenance(
            source_name="IETF",
            url="https://example.org",
            license="IETF Trust",
            identifier="RFC-1",
            sha256_raw=sha256_text("Example text for testing."),
        ),
    )
    items = [
        RealConflictItem(
            query_id=f"q_{i}",
            domain=Domain.IETF_RFCS,
            split="cal",
            group_id=f"g_{i}",
            query="Test query?",
            conflict_type=ct,
            gold_action=CONFLICT_TO_ACTION[ct],
            passages=[p_dummy],
            gold_answer="Ans",
            verification=VerificationRecord(label_certification="source_metadata_certified"),
        )
        for i, ct in enumerate(ConflictType)
    ]
    posteriors = [p_tree for _ in items]
    assert verify_pointwise_monotonicity(posteriors, items, L_CRC_MATRIX)
    assert verify_pointwise_monotonicity(posteriors, items, L_FULL_MATRIX)
    lam = calibrate_lagrangian_crc(items, posteriors, alpha=0.20, risk_matrix=L_FULL_MATRIX)
    assert lam >= 0.0
    _, act = lagrangian_decision(p_tree, lam, risk_matrix=L_FULL_MATRIX)
    assert act in {"ANSWER", "CONDITIONAL", "ESCALATE_CONFLICT", "ABSTAIN"}


def test_oracle_zero_stale_leak_and_always_escalate_zero_content_credit() -> None:
    from pathlib import Path

    from benchmarks.realconflict.eval_harness import load_split

    test_path = Path("data/benchmarks/realconflict_1000/test.jsonl")
    if not test_path.exists():
        return
    test_items = load_split(test_path.parent, "test")

    # Oracle pasting ONLY required_facts must achieve 0.000 stale_leak_rate and 0.000 expected_cost
    oracle_preds = [
        {
            "query_id": it.query_id,
            "pred_type": it.conflict_type.value,
            "pred_action": it.gold_action.value,
            "answer": " ".join(it.required_facts) if it.required_facts else it.gold_answer,
        }
        for it in test_items
    ]
    om = score_predictions(test_items, oracle_preds)
    assert om["stale_leak_rate"] == 0.0, f"Oracle stale leak must be 0.0, got {om['stale_leak_rate']}"
    assert om["expected_cost"] == 0.0, f"Oracle expected cost must be 0.0, got {om['expected_cost']}"

    # Always-Escalate (even pasting gold facts!) MUST get 0.0 fact_hit, 0.0 scope_completeness, 0.0 answer_rate, and high balanced cost
    esc_preds = [
        {
            "query_id": it.query_id,
            "pred_type": "ACTIVE_CONFLICT",
            "pred_action": "ESCALATE_CONFLICT",
            "answer": " ".join(it.required_facts),
        }
        for it in test_items
    ]
    em = score_predictions(test_items, esc_preds)
    assert em["fact_hit"] == 0.0
    assert em["scope_completeness"] == 0.0
    assert em["answer_rate_on_answerable"] == 0.0
    assert em["expected_cost"] > 3.0


def test_ce_lcrc_v2_factor_graph_and_doc_disjoint_split() -> None:
    from pathlib import Path

    from benchmarks.realconflict.ce_lcrc import (
        TYPES,
        factor_graph_v2,
        make_doc_disjoint_stratified_split,
        pool_posteriors,
    )

    f_llm = {"a1_llm": 0.90, "a2_llm": 0.85, "k_raw": 0.80, "k_scoped": 0.10, "delta_cf_llm": 0.82, "s_llm": 0.85, "t_llm": 0.15}
    p_pure = factor_graph_v2(f_llm, None)
    assert abs(sum(p_pure.values()) - 1.0) < 1e-6
    assert max(TYPES, key=lambda t: p_pure[t]) == "SCOPE_DISJOINT"

    p_sq = factor_graph_v2(f_llm, {"s_ans_1": 0.92, "s_ans_2": 0.88})
    p_pool = pool_posteriors(p_pure, p_sq)
    assert abs(sum(p_pool.values()) - 1.0) < 1e-6

    v12_path = Path("results/realconflict_v12_final/v12_full.jsonl")
    if v12_path.exists():
        items = [RealConflictItem.model_validate_json(l) for l in v12_path.read_text().splitlines() if l.strip()]
        for seed in (0, 7, 19):
            cal, test = make_doc_disjoint_stratified_split(items, seed=seed, cal_frac=0.35)
            d_c = {f"{it.domain.value}::{p.doc_id}" for it in cal for p in it.passages}
            d_t = {f"{it.domain.value}::{p.doc_id}" for it in test for p in it.passages}
            assert not (d_c & d_t), f"Doc overlap on seed {seed}!"
            assert len(cal) > 100 and len(test) > 250



