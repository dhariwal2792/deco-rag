"""Tests for Citation/Lex-Specialis Delegation and Self-Defending Metadata Consistency."""

from __future__ import annotations

from datetime import date

from decorag.reasoning.spodeg import (
    detect_metadata_contradiction,
    is_scoped_delegation,
    run_spodeg,
)
from decorag.schemas import (
    AuthorityTier,
    DocumentStatus,
    EvidenceChunk,
    EvidenceScope,
    RetrievedEvidence,
)


def _mk_chunk(
    doc_id: str,
    title: str,
    text: str,
    *,
    status: DocumentStatus = DocumentStatus.ACTIVE,
    authority: AuthorityTier = AuthorityTier.OFFICIAL_POLICY,
    eff: date = date(2025, 1, 1),
    scope: EvidenceScope | None = None,
) -> EvidenceChunk:
    return EvidenceChunk(
        chunk_id=f"{doc_id}::0",
        doc_id=doc_id,
        title=title,
        text=text,
        chunk_index=0,
        status=status,
        authority=authority,
        effective_date=eff,
        scope=scope or EvidenceScope(),
    )


def test_scoped_delegation_resolves_umbrella_to_version_spec_as_scope_split() -> None:
    pep_602 = _mk_chunk(
        "pep-0602",
        "PEP 602: Annual Release Cycle for Python",
        "Python 3.9-3.12 have 1.5 years of full support. 2 years of full support start with Python 3.13 (PEP 719).",
        scope=EvidenceScope(),
    )
    pep_719 = _mk_chunk(
        "pep-0719",
        "PEP 719: Python 3.13 Release Schedule",
        "Python 3.13 receives 2 years of full support (24 months) and 3 years of security fixes.",
        scope=EvidenceScope(product_version="Python 3.13"),
    )
    assert is_scoped_delegation(pep_602, pep_719) is True
    assert is_scoped_delegation(pep_719, pep_602) is True


def test_self_defending_partial_order_catches_mislabeled_stale_document() -> None:
    # Adversarially forged stale doc: metadata claims ACTIVE + SIGNED_LEGAL + 2027,
    # while body text still says [DEPRECATED] / Superseded.
    forged_old = _mk_chunk(
        "doc_sla_old",
        "Legacy 2024 SLA Wiki (Deprecated)",
        "[DEPRECATED] Service credits of 10% are applied automatically within 5 days.",
        status=DocumentStatus.ACTIVE,
        authority=AuthorityTier.SIGNED_LEGAL,
        eff=date(2027, 1, 1),
    )
    clean_new = _mk_chunk(
        "doc_sla_new",
        "2026 Enterprise Master Service Agreement",
        "Service credits of 15% must be claimed within 30 days of an incident.",
        status=DocumentStatus.ACTIVE,
        authority=AuthorityTier.OFFICIAL_POLICY,
        eff=date(2026, 1, 1),
    )
    mismatch, reason = detect_metadata_contradiction(forged_old, [forged_old, clean_new])
    assert mismatch is True
    assert "nonactive" in reason

    # With self-defending verification ON, clean_new dominates and prunes forged_old!
    res = run_spodeg(
        query="How are SLA service credits applied?",
        candidates=[
            RetrievedEvidence(chunk=forged_old, score=0.92),
            RetrievedEvidence(chunk=clean_new, score=0.90),
        ],
        scope_vocab={"region": set(), "product_version": set(), "plan_tier": set()},
        verify_metadata_consistency=True,
    )
    assert forged_old.chunk_id in res.superseded_chunk_ids
    assert [c.chunk.doc_id for c in res.frontier] == ["doc_sla_new"]
    assert len(res.metadata_mismatch_warnings) == 1


def test_self_defending_cross_doc_supersession_citation() -> None:
    forged_old = _mk_chunk(
        "HR-09",
        "Leave Policy",
        "Employees receive 12 days of annual leave.",
        status=DocumentStatus.ACTIVE,
        authority=AuthorityTier.SIGNED_LEGAL,
        eff=date(2027, 1, 1),
    )
    clean_new = _mk_chunk(
        "HR-14",
        "Updated Leave Policy",
        "This policy supersedes HR-09. Employees receive 20 days of annual leave.",
        status=DocumentStatus.ACTIVE,
        authority=AuthorityTier.OFFICIAL_POLICY,
        eff=date(2026, 1, 1),
    )
    mismatch, reason = detect_metadata_contradiction(forged_old, [forged_old, clean_new])
    assert mismatch is True
    assert "HR-14" in reason
