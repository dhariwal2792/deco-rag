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
