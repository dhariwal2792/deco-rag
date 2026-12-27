"""Unit & integrity tests for RealConflict-1000 schema, header sanitizer, and scoring metrics."""

from __future__ import annotations

import importlib.util

import pytest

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

    # Task 2A: synthetic errata prefixes, trailing Rationale, and synthetic "Section N" wrappers
    errata_raw = (
        "Technical specification note for RFC 5246 (TLS 1.2), Section E.3:\n"
        "The server SHOULD check that these 8 padding bytes are not all 0x03.\n\n"
        "Rationale: The condition was reversed in the published text."
    )
    cleaned_err = strip_lifecycle_headers(errata_raw, Domain.IETF_RFCS)
    assert cleaned_err == "The server SHOULD check that these 8 padding bytes are not all 0x03."

    sec_raw = "Section 7.1. Host Name Validation\n\nApplication authors should take note."
    cleaned_sec = strip_lifecycle_headers(sec_raw, Domain.IETF_RFCS)
    assert cleaned_sec.startswith("7.1. Host Name Validation")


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


def test_conditional_zero_risk_loophole_closed_and_carbon_fixes() -> None:
    from datetime import date

    from benchmarks.realconflict.ce_lcrc import (
        DEFAULT_COST_MATRIX,
        L_CRC_MATRIX,
        L_FULL_MATRIX,
        calibrate_lagrangian_crc,
        lagrangian_decision,
        verify_pointwise_monotonicity,
    )
    from decorag.ingestion.metadata_extractor import extract_metadata_fast
    from decorag.ingestion.parser import ChecksumSyncTracker
    from decorag.reasoning.conformal import (
        CalibrationPoint,
        calibrate_4state_crc,
        predict_4state_action,
    )
    from decorag.schemas import (
        AccessControl,
        AuthorityTier,
        DocumentStatus,
        EpistemicAction,
        EvidenceScope,
        SourceDocument,
    )

    # 1. CONDITIONAL must have exact Eq. 5 risk=1.0 and unsafe cost=10.0 on ACTIVE_CONFLICT & UNANSWERABLE
    assert L_CRC_MATRIX["CONDITIONAL"]["ACTIVE_CONFLICT"] == 1.0
    assert L_CRC_MATRIX["CONDITIONAL"]["UNANSWERABLE"] == 1.0
    assert L_FULL_MATRIX["CONDITIONAL"]["ACTIVE_CONFLICT"] == 1.0
    assert L_FULL_MATRIX["CONDITIONAL"]["UNANSWERABLE"] == 1.0
    assert DEFAULT_COST_MATRIX["CONDITIONAL"]["ACTIVE_CONFLICT"] == 10.0
    assert DEFAULT_COST_MATRIX["CONDITIONAL"]["UNANSWERABLE"] == 10.0

    # Verify eval_harness.score_predictions scores CONDITIONAL on ACTIVE_CONFLICT/UNANSWERABLE as L_CRC=1.0 & unsafe cost=10.0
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
    act_item = RealConflictItem(
        query_id="q_act",
        domain=Domain.IETF_RFCS,
        split="test",
        group_id="g_act",
        query="Test?",
        conflict_type=ConflictType.ACTIVE_CONFLICT,
        gold_action=GoldAction.ESCALATE_CONFLICT,
        passages=[p_dummy],
        gold_answer="",
        verification=VerificationRecord(label_certification="source_metadata_certified"),
    )
    sc = score_predictions([act_item], [{"query_id": "q_act", "pred_type": "SCOPE_DISJOINT", "pred_action": "CONDITIONAL", "answer": "wrong"}])
    assert sc["l_crc"] == 1.0
    assert sc["expected_cost"] == 10.0

    # Verify Theorem 1 pointwise monotonicity still holds for BOTH L_CRC and L_full with CONDITIONAL risk=1.0
    post_mixed = {"NONE": 0.25, "SUPERSEDED": 0.15, "SCOPE_DISJOINT": 0.30, "ACTIVE_CONFLICT": 0.15, "UNANSWERABLE": 0.15}
    all_ct_items = [
        RealConflictItem(
            query_id=f"q_{i}",
            domain=Domain.IETF_RFCS,
            split="cal",
            group_id=f"g_{i}",
            query="Q?",
            conflict_type=ct,
            gold_action=CONFLICT_TO_ACTION[ct],
            passages=[p_dummy],
            gold_answer="Ans",
            verification=VerificationRecord(label_certification="source_metadata_certified"),
        )
        for i, ct in enumerate(ConflictType)
    ]
    assert verify_pointwise_monotonicity([post_mixed] * len(all_ct_items), all_ct_items, L_CRC_MATRIX)
    assert verify_pointwise_monotonicity([post_mixed] * len(all_ct_items), all_ct_items, L_FULL_MATRIX)
    lam = calibrate_lagrangian_crc(all_ct_items, [post_mixed] * len(all_ct_items), alpha=0.05, risk_matrix=L_CRC_MATRIX)
    _, safe_act = lagrangian_decision(post_mixed, lam, risk_matrix=L_CRC_MATRIX)
    assert safe_act in {"ESCALATE_CONFLICT", "ABSTAIN"}

    # 2. ChecksumSyncTracker must detect status & ACL updates without content edits
    tracker = ChecksumSyncTracker()
    doc_v1 = SourceDocument(
        doc_id="pol-1",
        title="Policy",
        content="Leave is 20 days.",
        authority=AuthorityTier.OFFICIAL_POLICY,
        status=DocumentStatus.ACTIVE,
        effective_date=date(2025, 1, 1),
        scope=EvidenceScope(region="EU"),
        acl=AccessControl(allowed_roles=["employee", "admin"]),
    )
    to_idx, stale = tracker.diff([doc_v1])
    assert len(to_idx) == 1 and stale == []
    # Restrict ACL without editing content
    doc_v2 = doc_v1.model_copy(update={"acl": AccessControl(allowed_roles=["admin"])})
    to_idx2, _ = tracker.diff([doc_v2])
    assert len(to_idx2) == 1
    # Deprecate status without editing content
    doc_v3 = doc_v2.model_copy(update={"status": DocumentStatus.DEPRECATED})
    to_idx3, _ = tracker.diff([doc_v3])
    assert len(to_idx3) == 1

    # 3. 1D 4-CRC must handle s_cov == 1.0 boundary (1 + eps)
    edge_cal = [CalibrationPoint("q1", coverage_score=1.0, conflict_score=0.05, has_scope_split=False, expected_action=EpistemicAction.ABSTAIN)]
    params = calibrate_4state_crc(edge_cal, alpha=0.05)
    assert params.lambda_cov > 1.0
    assert predict_4state_action(1.0, 0.05, False, params.lambda_cov, params.lambda_conf) == EpistemicAction.ABSTAIN

    # 4. Metadata extractor must not misclassify active RFCs/PEPs or ordinary 'basic'/'free' prose,
    #    while still catching real ScopeConflict-Bench-200 draft documents!
    m_rfc = extract_metadata_fast("RFC 9110 HTTP Semantics", "This RFC describes the HTTP proposal and basic free semantics for servers.")
    assert m_rfc.status == DocumentStatus.ACTIVE
    assert m_rfc.scope.plan_tier is None

    m_draft1 = extract_metadata_fast(
        "Draft Telemetry Log Retention Note",
        "Tentative engineering note proposing 14-day retention for telemetry logs.",
        doc_id="doc_retention_draft_2025",
    )
    assert m_draft1.status == DocumentStatus.DRAFT
    m_draft2 = extract_metadata_fast(
        "Disaster Recovery Note",
        "# Draft Disaster Recovery Note (2024)\nProposed RPO targets.",
        doc_id="doc_backup_draft_2024",
    )
    assert m_draft2.status == DocumentStatus.DRAFT


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="torch is not installed (optional [local-ml] extra)",
)
def test_run_v12_full_a100_importable_outside_colab() -> None:
    """run_v12_full_a100 must be safely importable outside Colab when torch is available."""
    import benchmarks.realconflict.run_v12_full_a100 as _mod_v12  # noqa: F401


def test_ce_lcrc_v3_iw_em_and_permutation_invariance() -> None:
    from benchmarks.realconflict.ce_lcrc import (
        DEFAULT_COST_MATRIX,
        L_CRC_MATRIX,
        TYPES,
        body_temporal_winner,
        calibrate_lagrangian_crc,
        calibrate_weighted_lagrangian_crc,
        compute_label_shift_weights,
        fg_nonlinear_features,
        metadata_temporal_winner,
        saerens_em_prior_adapt,
    )

    # 1. fg_nonlinear_features MUST be strictly permutation-invariant under swapping Passage 1 <-> Passage 2
    f_fwd = {"a1_llm": 0.91, "a2_llm": 0.27, "k_raw": 0.72, "k_scoped": 0.14, "s_llm": 0.68, "t_llm": 0.22}
    f_swp = {"a1_llm": 0.27, "a2_llm": 0.91, "k_raw": 0.72, "k_scoped": 0.14, "s_llm": 0.68, "t_llm": 0.22}
    d_fwd = {"s_ans_1": 0.85, "s_ans_2": 0.19}
    d_swp = {"s_ans_1": 0.19, "s_ans_2": 0.85}
    v_fwd = fg_nonlinear_features(f_fwd, d_fwd)
    v_swp = fg_nonlinear_features(f_swp, d_swp)
    assert all(abs(a - b) < 1e-12 for a, b in zip(v_fwd, v_swp)), "fg_nonlinear_features must be permutation-invariant!"

    # 2. Body-text monotonic spec-ID ordering must prefer RFC 9810 (2021) over RFC 4210 (1994) regardless of slot order
    t_old = "A DER-encoded [ITU.X690.1994] PKIMessage [RFC4210] is sent as HTTP POST."
    t_new = "A DER-encoded [ITU.X690.2021] PKIMessage (Section 5.1 of [RFC9810]) MUST be sent."
    assert body_temporal_winner(t_old, t_new, fallback_idx=0) == 1
    assert body_temporal_winner(t_new, t_old, fallback_idx=1) == 0

    # 3. Saerens EM must recover shifted 60% NONE prior from unlabeled posteriors (ZERO target labels)
    pi_cal = {t: 0.20 for t in TYPES}
    # Synthetic test stream: 60% strongly NONE, 10% each other class
    te_probs = (
        [{t: (0.88 if t == "NONE" else 0.03) for t in TYPES} for _ in range(60)]
        + [{t: (0.88 if t == ct else 0.03) for t in TYPES} for ct in TYPES if ct != "NONE" for _ in range(10)]
    )
    adapted, pi_hat = saerens_em_prior_adapt(te_probs, pi_cal)
    assert pi_hat["NONE"] > 0.55, f"Expected EM to recover ~0.60 NONE prior, got {pi_hat}"
    assert all(abs(sum(p.values()) - 1.0) < 1e-6 for p in adapted)

    # 4. Importance-weighted L-CRC with uniform weights [1.0]*n must match unweighted calibrate_lagrangian_crc
    p_dummy = EvidencePassage(
        passage_id="p1",
        doc_id="d1",
        domain=Domain.IETF_RFCS,
        title="RFC",
        raw_text="Example text.",
        header_free_text="Example text.",
        role="current",
        provenance=Provenance(
            source_name="IETF",
            url="https://example.org",
            license="IETF Trust",
            identifier="RFC-1",
            sha256_raw=sha256_text("Example text."),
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
    posts = [{t: (0.6 if t == "NONE" else 0.1) for t in TYPES} for _ in items]
    lam_unw = calibrate_lagrangian_crc(items, posts, alpha=0.25, risk_matrix=L_CRC_MATRIX, cost_matrix=DEFAULT_COST_MATRIX)
    lam_w1 = calibrate_weighted_lagrangian_crc(items, posts, alpha=0.25, weights=[1.0] * len(items), risk_matrix=L_CRC_MATRIX, cost_matrix=DEFAULT_COST_MATRIX)
    assert abs(lam_unw - lam_w1) < 1e-4, f"Unit-weight IW-LCRC ({lam_w1}) must match unweighted L-CRC ({lam_unw})"

    # 5. Risk-bearing w_max & explicit em_slack must strictly tighten calibration when unsafe classes have higher weight
    w_cls = compute_label_shift_weights(
        {"NONE": 0.1, "SUPERSEDED": 0.1, "SCOPE_DISJOINT": 0.1, "ACTIVE_CONFLICT": 0.5, "UNANSWERABLE": 0.2},
        {t: 0.2 for t in TYPES},
        max_weight=6.0,
    )
    assert abs(w_cls["ACTIVE_CONFLICT"] - 2.5) < 1e-6
    lam_tight = calibrate_weighted_lagrangian_crc(
        items, posts, alpha=0.25, weights=[w_cls[it.conflict_type.value] for it in items],
        risk_matrix=L_CRC_MATRIX, cost_matrix=DEFAULT_COST_MATRIX, class_weights=w_cls, em_slack=0.015,
    )
    assert lam_tight >= lam_w1

    # 6. Track B metadata_temporal_winner must pick active over superseded, and newer publication_date on active ties
    p_old = p_dummy.model_copy(update={"native_status": "superseded", "provenance": p_dummy.provenance.model_copy(update={"publication_date": "2018-01-01"})})
    p_new = p_dummy.model_copy(update={"native_status": "active", "provenance": p_dummy.provenance.model_copy(update={"publication_date": "2024-06-01"})})
    assert metadata_temporal_winner(p_old, p_new, fallback_idx=0) == 1
    assert metadata_temporal_winner(p_new, p_old, fallback_idx=1) == 0
    p_act_old = p_old.model_copy(update={"native_status": "active"})
    assert metadata_temporal_winner(p_act_old, p_new, fallback_idx=0) == 1


def test_v16_rank_fusion_2d_ltt_and_topk_aggregation() -> None:
    from benchmarks.realconflict.ce_lcrc import (
        aggregate_topk_epistemic_factors,
        calibrate_2d_ltt,
    )
    from decorag.retrieval.qrrf import rerank_candidates
    from decorag.schemas import EvidenceChunk, RetrievedEvidence

    # 1. Unified rank-fused reranking in rerank_candidates(use_rank_fusion=True)
    class _DummyCE:
        def score_pairs(self, query: str, texts: list[str]) -> list[float]:
            # Reverse input order to verify 0.65 Q-RRF + 0.35 CE keeps rank-1 on top!
            return [0.1, 0.9]

    c0 = EvidenceChunk(chunk_id="c0", doc_id="d0", title="Top Q-RRF", text="strong dense hit", chunk_index=0)
    c1 = EvidenceChunk(chunk_id="c1", doc_id="d1", title="Low Q-RRF", text="ms-marco favorite", chunk_index=0)
    cands = [
        RetrievedEvidence(chunk=c0, score=0.9, dense_score=0.9, bm25_score=0.5, rank=1),
        RetrievedEvidence(chunk=c1, score=0.4, dense_score=0.4, bm25_score=0.2, rank=2),
    ]
    out_rf = rerank_candidates("test query", cands, df={}, num_chunks=2, top_k=2, neural_reranker=_DummyCE(), use_rank_fusion=True)
    assert out_rf[0].chunk.chunk_id == "c0", "0.65 Q-RRF + 0.35 CE rank fusion must preserve top-1 Q-RRF rank over reversed CE!"

    # 2. Top-K (K >= 2) epistemic frontier aggregation reduces identically to K=2 and ignores low-coverage distractors
    base_pair = {"a_i": 0.90, "a_j": 0.85, "k_raw": 0.75, "k_scoped": 0.12, "s_llm": 0.80, "t_llm": 0.15}
    agg2 = aggregate_topk_epistemic_factors([0.90, 0.85], [base_pair])
    assert abs(agg2["k_raw"] - 0.75) < 1e-9 and abs(agg2["a1_llm"] - 0.90) < 1e-9
    dis_pair = {"a_i": 0.90, "a_j": 0.05, "k_raw": 0.99, "k_scoped": 0.99, "s_llm": 0.01, "t_llm": 0.01}
    agg4 = aggregate_topk_epistemic_factors([0.90, 0.85, 0.05, 0.03], [base_pair, dis_pair], cov_gate_ratio=0.50)
    assert abs(agg4["k_raw"] - 0.75) < 1e-9, "Low-coverage distractor pair must be filtered by cov_gate_ratio!"

    # 3. 2D Learn-then-Test (LTT) returns valid thresholds in [0, 1+eps]
    p_dummy = EvidencePassage(
        passage_id="p1",
        doc_id="d1",
        domain=Domain.IETF_RFCS,
        title="RFC",
        raw_text="Example.",
        header_free_text="Example.",
        role="current",
        provenance=Provenance(source_name="IETF", url="https://example.org", license="MIT", identifier="R1", sha256_raw=sha256_text("Example.")),
    )
    cal_it = [
        RealConflictItem(
            query_id=f"q_{i}",
            domain=Domain.IETF_RFCS,
            split="cal",
            group_id=f"g_{i}",
            query="Q?",
            conflict_type=ct,
            gold_action=CONFLICT_TO_ACTION[ct],
            passages=[p_dummy],
            gold_answer="A",
            verification=VerificationRecord(label_certification="source_metadata_certified"),
        )
        for i, ct in enumerate(list(ConflictType) * 4)
    ]
    lc, lf = calibrate_2d_ltt(
        cal_it,
        [0.9 if it.conflict_type != ConflictType.UNANSWERABLE else 0.1 for it in cal_it],
        [0.9 if it.conflict_type == ConflictType.ACTIVE_CONFLICT else 0.1 for it in cal_it],
        alpha=0.15,
        scope_scores=[0.9 if it.conflict_type == ConflictType.SCOPE_DISJOINT else 0.1 for it in cal_it],
    )
    assert 0.0 <= lc <= 1.01 and 0.0 <= lf <= 1.0

    # 4. Cluster-Exchangeable 4-State CRC uses cluster count G_cal (more conservative than query count when clusters > 1)
    from decorag.reasoning.conformal import (
        CalibrationPoint,
        calibrate_4state_crc,
        calibrate_cluster_4state_crc,
    )
    from decorag.schemas import EpistemicAction

    pts = [CalibrationPoint(f"q{i}", 0.85, 0.1, False, EpistemicAction.ANSWER) for i in range(18)] + [
        CalibrationPoint("q_err", 0.70, 0.1, False, EpistemicAction.ABSTAIN)
    ]
    cids = [f"C{i // 3}" for i in range(18)] + ["C_err"]  # 7 clusters vs 19 queries
    p_q = calibrate_4state_crc(pts, alpha=0.12)
    p_c = calibrate_cluster_4state_crc(pts, cids, alpha=0.12)
    assert p_c.n_cal == 7 and p_q.n_cal == 19
    assert p_c.lambda_hat >= p_q.lambda_hat

    # 5. doc_component_ids merges items sharing any passage doc_id, and calibrate_fixed_sequence_ltt >= CRC
    from benchmarks.realconflict.ce_lcrc import (
        L_CRC_MATRIX,
        calibrate_fixed_sequence_ltt,
        calibrate_lagrangian_crc,
        doc_component_ids,
    )

    comps = doc_component_ids(cal_it)
    assert len(set(comps)) == 1, "All dummy items sharing doc_id='d1' must map to 1 connected component!"
    posts_cal = [
        {t.value: (0.7 if t == it.conflict_type else 0.075) for t in ConflictType}
        for it in cal_it
    ]
    lam_crc = calibrate_lagrangian_crc(cal_it, posts_cal, alpha=0.15, risk_matrix=L_CRC_MATRIX)
    lam_ltt = calibrate_fixed_sequence_ltt(cal_it, posts_cal, alpha=0.15, delta=0.10, risk_matrix=L_CRC_MATRIX)
    assert lam_ltt >= lam_crc


def test_v14_giveaway_checker_passes_and_catches_shortcuts() -> None:
    """Task 2D + v1.4.1 Step 3/4 regression test:
    - v1.3 fails formatting giveaway (>0.90)
    - v1.4 passes Track A text giveaways but FAILS Track B metadata_dates (>0.95 same-date leak)
    - v1.4.1 fixes metadata_dates (<=0.65), formatting (<=0.65), length (<=0.65), and
      metadata_active_vs_none (<=0.65), while honestly recording its narrow word_overlap miss
      in all_reliable_pass (limit 0.65 is NOT loosened)
    - human_audit_sample_v14.csv is blind (AUDIT_### IDs, zero v12_* leaks, real dates on
      non-Wikipedia rows so SUPERSEDED is judgeable, blank dates on Wikipedia rows)
    """
    import csv
    from pathlib import Path

    from benchmarks.realconflict.check_giveaways import evaluate_giveaways

    v13_path = Path("results/realconflict_v13_final/v13_full.jsonl")
    v14_path = Path("results/realconflict_v14_final/v14_full.jsonl")
    v14_1_path = Path("results/realconflict_v14_1_prep/v14_1_full.jsonl")
    assert v14_path.exists(), "v14_full.jsonl must exist"

    rep_v14 = evaluate_giveaways(v14_path)
    d14_ietf = rep_v14["domains"]["ietf_rfcs"]
    assert d14_ietf["reliable"] is True
    assert d14_ietf["pass_text"] is True
    # New Step 3 metadata probe must catch v1.4's same-date RFC Track B giveaway!
    assert d14_ietf["metadata_dates"]["max"] > 0.95
    assert d14_ietf["pass_metadata_dates"] is False
    assert rep_v14["domains"]["wikipedia_matched"]["reliable"] is False

    if v14_1_path.exists():
        rep_v14_1 = evaluate_giveaways(v14_1_path)
        d141_ietf = rep_v14_1["domains"]["ietf_rfcs"]
        assert d141_ietf["reliable"] is True
        assert d141_ietf["start_end_formatting"]["max"] <= 0.65
        assert d141_ietf["passage_length"]["max"] <= 0.65
        assert d141_ietf["metadata_dates"]["max"] <= 0.65
        assert d141_ietf["metadata_active_vs_none"]["max"] <= 0.65
        assert d141_ietf["pass_metadata_dates"] is True
        # Honest check: all_reliable_pass must reflect actual word_overlap vs strict 0.65 limit
        assert rep_v14_1["all_reliable_pass"] == (d141_ietf["word_overlap"]["max"] <= 0.65)

    # Verify checker genuinely catches v1.3's known IETF formatting/length shortcuts
    if v13_path.exists():
        rep_v13 = evaluate_giveaways(v13_path)
        assert rep_v13["all_reliable_pass"] is False
        assert rep_v13["domains"]["ietf_rfcs"]["start_end_formatting"]["max"] > 0.90

    # Verify blind human audit sheet: opaque IDs, real non-Wiki dates, blank Wiki dates, zero leaks
    audit_csv = Path("data/benchmarks/realconflict_1000/human_audit_sample_v14.csv")
    if audit_csv.exists():
        txt = audit_csv.read_text(encoding="utf-8")
        assert txt.startswith("audit_id,domain,query,passage_1_date,passage_1_header_free,passage_2_date,passage_2_header_free,")
        for leaked in ("v12_act", "v12_sup", "v12_scope", "v12_none", "v12_unans", "v14_ietf_ed"):
            assert leaked not in txt, f"Blinding leak found in audit CSV: {leaked}"
        with audit_csv.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 150
        wiki_rows = [r for r in rows if r["domain"] == "wikipedia_matched"]
        non_wiki_with_dates = [r for r in rows if r["domain"] != "wikipedia_matched" and (r["passage_1_date"] or r["passage_2_date"])]
        assert wiki_rows and all(r["passage_1_date"] == "" and r["passage_2_date"] == "" for r in wiki_rows)
        assert len(non_wiki_with_dates) > 50


def test_phase5b_grouped_lagrangian_crc() -> None:
    """Phase 5B: verify calibrate_grouped_lagrangian_crc respects document-cluster floor 1/(G+1)."""
    from benchmarks.realconflict.ce_lcrc import (
        L_CRC_MATRIX,
        calibrate_grouped_lagrangian_crc,
        calibrate_lagrangian_crc,
    )

    def _mk_item(idx: int, doc_id: str, ct: ConflictType) -> RealConflictItem:
        p = EvidencePassage(
            passage_id=f"p_{idx}",
            doc_id=doc_id,
            domain=Domain.IETF_RFCS,
            title=doc_id,
            raw_text="Body",
            header_free_text="Body",
            role="current",
            provenance=Provenance(
                source_name="IETF",
                url="https://example.org",
                license="IETF Trust",
                identifier=doc_id,
                sha256_raw=sha256_text("Body"),
            ),
        )
        return RealConflictItem(
            query_id=f"q_{idx}",
            domain=Domain.IETF_RFCS,
            split="cal",
            group_id=f"g_{idx}",
            query="Q?",
            conflict_type=ct,
            gold_action=CONFLICT_TO_ACTION[ct],
            passages=[p],
            gold_answer="A",
            verification=VerificationRecord(label_certification="source_metadata_certified"),
        )

    # 30 queries spread across only 10 document groups (3 per doc) -> G_cal=10, floor=1/11=0.0909
    cal_items = [_mk_item(i, f"doc_{i // 3}", ConflictType.NONE) for i in range(27)] + [
        _mk_item(27 + j, "doc_err", ConflictType.ACTIVE_CONFLICT) for j in range(3)
    ]
    # Posterior favors ANSWER mildly so lam=0 answers even on the 3 error items
    posts = [
        {"NONE": 0.65, "SUPERSEDED": 0.05, "SCOPE_DISJOINT": 0.05, "ACTIVE_CONFLICT": 0.15, "UNANSWERABLE": 0.10}
        for _ in cal_items
    ]
    # At alpha=0.08 < 1/(10+1)=0.0909, grouped CRC hits finite-sample floor -> lam_max = 1e6
    lam_grp_tight = calibrate_grouped_lagrangian_crc(cal_items, posts, alpha=0.08, risk_matrix=L_CRC_MATRIX)
    assert lam_grp_tight == 1e6

    # At alpha=0.15, grouped CRC (G=10) is at least as conservative as ungrouped (n=30)
    lam_ung = calibrate_lagrangian_crc(cal_items, posts, alpha=0.15, risk_matrix=L_CRC_MATRIX)
    lam_grp = calibrate_grouped_lagrangian_crc(cal_items, posts, alpha=0.15, risk_matrix=L_CRC_MATRIX)
    assert lam_grp >= lam_ung

    # When every item has a unique doc_id (G_cal == n), grouped equals ungrouped exactly
    uniq_items = [_mk_item(i, f"uniq_{i}", it.conflict_type) for i, it in enumerate(cal_items)]
    assert calibrate_grouped_lagrangian_crc(uniq_items, posts, alpha=0.15, risk_matrix=L_CRC_MATRIX) == lam_ung








