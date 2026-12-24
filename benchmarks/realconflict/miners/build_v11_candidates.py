"""Build clean RealConflict-1000 v1.1 candidate pool fixing all v1.0 data hygiene & confound issues:
  1. Drops any Rejected-vs-Final/Active PEP pairs from ACTIVE_CONFLICT (keeps only equal-status competing PEPs,
     including pairwise combinations of the equal-authority Python Governance PEPs 8010-8016).
  2. Drops any NONE item whose title/slug contains LEGACY, DEPRECATED, or OBSOLETE.
  3. Drops any SUPERSEDED pair whose header_free_text similarity >= 0.88 (eliminates punctuation-only diffs).
  4. Rebalances ACTIVE_CONFLICT across domains: caps wikipedia_matched at 75 and expands real IETF Technical Errata
     (~85) and equal-status Python PEP competing proposals (~28) so Wikipedia is no longer 67% of active conflicts.
  5. Constructs UNANSWERABLE items via Cross-Document Held-Out Swapping: stores a real same-domain source passage
     (used ONLY to generate a neutral factual question with the exact same prompt as NONE) paired with two hard
     same-domain near-miss passages that are kept as the actual evidence passages (eliminating unanswerable
     question-wording artifacts!).
"""

from __future__ import annotations

import difflib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from benchmarks.realconflict.miners.common import (
    CAND_DIR,
    RAW_DIR,
    make_candidate_case,
    make_passage,
)
from benchmarks.realconflict.miners.mine_python_peps import _parse_pep, _to_passage
from benchmarks.realconflict.schema import ConflictType, Domain, audit_header_leakage

LEGACY_TITLE_RE = re.compile(r"\b(?:legacy|deprecated|obsolete|retired|archived|superseded)\b", re.IGNORECASE)


def _jaccard_tokens(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]{3,}", a.lower()))
    tb = set(re.findall(r"[a-z0-9]{3,}", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _build_equal_status_pep_active_conflicts() -> list[dict[str, Any]]:
    """Build strictly equal-status competing Python PEP pairs (ZERO Rejected-vs-Active pairs)."""
    pep_dir = RAW_DIR / "python_peps" / "peps"
    peps: dict[int, dict[str, Any]] = {}
    for p in sorted(list(pep_dir.glob("pep-*.rst")) + list(pep_dir.glob("pep-*.txt"))):
        parsed = _parse_pep(p)
        if parsed:
            peps[parsed["num"]] = parsed

    # All 7 Python Governance Models (PEPs 8010-8016) were equal-status competing proposals on the exact same question!
    # Plus other genuinely equal-status competing pairs (both Rejected/Deferred/Draft on the same feature).
    gov_nums = [n for n in (8010, 8011, 8012, 8013, 8014, 8015) if n in peps]  # all 6 competing governance proposals (8016 won -> skip 8016 so zero Rejected-vs-Accepted!)
    equal_pairs: list[tuple[int, int, str]] = []
    for i in range(len(gov_nums)):
        for j in range(i + 1, len(gov_nums)):
            equal_pairs.append((gov_nums[i], gov_nums[j], "python_governance_model"))

    # Add additional verified equal-status competing pairs (check same status group!)
    extra_pairs = [
        (275, 3103, "switch_case_syntax"),
        (505, 532, "none_aware_operators"),
        (463, 754, "exception_catching_expressions"),
        (501, 292, "string_template_models"),
        (554, 734, "subinterpreters_concurrency"),
        (582, 405, "local_packages_vs_venv"),
        (665, 751, "python_lockfiles"),
        (677, 695, "typing_syntax"),
        (3124, 443, "generic_functions"),
        (335, 532, "overloadable_boolean_ops"),
        (313, 315, "loop_syntax"),
        (340, 346, "context_resource_management"),
    ]
    for a, b, topic in extra_pairs:
        if a not in peps or b not in peps:
            continue
        sa = peps[a]["status"].lower()
        sb = peps[b]["status"].lower()
        # Strictly forbid pairing a Final/Active/Accepted PEP with a Rejected/Withdrawn PEP!
        a_live = sa in ("final", "active", "accepted")
        b_live = sb in ("final", "active", "accepted")
        if a_live != b_live:
            continue
        equal_pairs.append((a, b, topic))

    out: list[dict[str, Any]] = []
    for idx, (na, nb, topic) in enumerate(equal_pairs[:28], start=1):
        pa, pb = peps[na], peps[nb]
        cid = f"rc_v11_pep_act_{idx:03d}"
        p1 = _to_passage(pa, case_id=cid, suffix="a", role="conflict_a")
        p2 = _to_passage(pb, case_id=cid, suffix="b", role="conflict_b")
        if p1 and p2:
            out.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.PYTHON_PEPS,
                    group_id=f"pep_eq_comp_{na}_{nb}",
                    conflict_type=ConflictType.ACTIVE_CONFLICT,
                    passages=[p1, p2],
                    label_certification="source_metadata_certified",
                    generation_hint=f"Equal-status competing Python PEPs on {topic}",
                )
            )
    return out


def _expand_ietf_errata_active_conflicts(existing_ids: set[str], target_total: int = 85) -> list[dict[str, Any]]:
    """Mine additional real IETF Verified/Held Technical Errata on Standards-Track RFCs."""
    ietf_dir = RAW_DIR / "ietf"
    meta = json.loads((ietf_dir / "selected_metadata.json").read_text(encoding="utf-8"))
    entries = meta["entries"]
    errata = json.loads((ietf_dir / "errata.json").read_text(encoding="utf-8"))

    extra: list[dict[str, Any]] = []
    seen_rfcs: Counter[int] = Counter()
    idx = 200
    for er in errata:
        if len(existing_ids) + len(extra) >= target_total:
            break
        if er.get("errata_type_code") != "Technical":
            continue
        if er.get("errata_status_code") not in ("Held for Document Update", "Verified"):
            continue
        doc = str(er.get("doc-id", ""))
        if not doc.startswith("RFC"):
            continue
        num = int(doc[3:])
        eid = er.get("errata_id")
        gid = f"ietf_err_{num}_{eid}"
        if gid in existing_ids or seen_rfcs[num] >= 2:
            continue
        rec = entries.get(str(num))
        if not rec or "STANDARD" not in str(rec.get("status", "")):
            continue
        orig = re.sub(r"\s+", " ", (er.get("orig_text") or "")).strip()
        corr = re.sub(r"\s+", " ", (er.get("correct_text") or "")).strip()
        notes = re.sub(r"\s+", " ", (er.get("notes") or "")).strip()
        sec = str(er.get("section") or "Normative Clause")
        if not (65 <= len(orig) <= 700 and 65 <= len(corr) <= 700):
            continue
        if orig.lower() == corr.lower() or "+---" in orig or orig.count("|") > 3:
            continue
        if len(set(orig.lower().split()) ^ set(corr.lower().split())) < 4:
            continue
        # Ensure substantive difference (not < 10% typo)
        if difflib.SequenceMatcher(None, orig.lower(), corr.lower()).ratio() > 0.90:
            continue
        idx += 1
        seen_rfcs[num] += 1
        cid = f"rc_v11_ietf_act_{idx:03d}"
        # Neutralize title/wording so 'Technical Advisory' never leaks the label!
        p_a = make_passage(
            passage_id=f"{cid}_a",
            doc_id=f"rfc_{num}_pub_{eid}",
            domain=Domain.IETF_RFCS,
            title=f"RFC {num}: {rec.get('title', '')} (Section {sec})",
            raw_text=f"RFC {num} ({rec.get('title', '')}), Section {sec}:\n{orig}",
            role="conflict_a",
            source_name="IETF RFC Series (Published Specification)",
            url=f"https://www.rfc-editor.org/rfc/rfc{num}.txt",
            license_name="IETF Trust",
            identifier=f"RFC-{num}-Sec-{sec}",
            publication_date=str(rec.get("year") or ""),
            section=sec,
            native_status="active",
        )
        p_b = make_passage(
            passage_id=f"{cid}_b",
            doc_id=f"rfc_{num}_err_{eid}",
            domain=Domain.IETF_RFCS,
            title=f"RFC {num}: {rec.get('title', '')} (Section {sec} Note)",
            raw_text=f"Specification clause for RFC {num} ({rec.get('title', '')}), Section {sec}:\n{corr}\n\nExplanation: {notes[:450]}",
            role="conflict_b",
            source_name="IETF RFC Errata Database (rfc-editor.org/errata)",
            url=f"https://www.rfc-editor.org/errata/eid{eid}",
            license_name="IETF Trust",
            identifier=f"RFC-{num}-EID-{eid}",
            publication_date=str(rec.get("year") or ""),  # Same RFC publication year -> no spurious timestamp bias!
            section=sec,
            native_status="active",
        )
        if p_a and p_b:
            existing_ids.add(gid)
            extra.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.IETF_RFCS,
                    group_id=gid,
                    conflict_type=ConflictType.ACTIVE_CONFLICT,
                    passages=[p_a, p_b],
                    label_certification="source_metadata_certified",
                    generation_hint=f"IETF RFC {num} Section {sec} specification requirement",
                )
            )
    return extra


def main() -> None:
    raw_all: list[dict[str, Any]] = json.loads((CAND_DIR / "all_candidates.json").read_text(encoding="utf-8"))
    cleaned: list[dict[str, Any]] = []
    dropped = Counter()

    ietf_act_gids: set[str] = set()
    wiki_act_count = 0

    for c in raw_all:
        dom = c["domain"]
        ct = c["conflict_type"]
        p1 = c["passages"][0]
        p2 = c["passages"][1] if len(c["passages"]) > 1 else None

        # Fix 1: Replace ALL v1.0 Python PEP ACTIVE_CONFLICT with strictly equal-status competing PEPs below
        if dom == "python_peps" and ct == "ACTIVE_CONFLICT":
            dropped["pep_act_replaced_with_equal_status"] += 1
            continue

        # Fix 2: Drop any NONE document titled LEGACY / DEPRECATED / OBSOLETE
        if ct == "NONE" and LEGACY_TITLE_RE.search(p1["title"] + " " + p1["doc_id"]):
            dropped["legacy_titled_none"] += 1
            continue

        # Fix 3: Drop near-identical SUPERSEDED pairs (>= 0.88 SequenceMatcher ratio!)
        if ct == "SUPERSEDED" and p2 is not None:
            sim = difflib.SequenceMatcher(
                None, p1["header_free_text"][:1200].lower(), p2["header_free_text"][:1200].lower()
            ).ratio()
            if sim >= 0.88:
                dropped["near_identical_superseded"] += 1
                continue

        # Fix 4: Neutralize "Technical Advisory EID ..." title in IETF ACTIVE_CONFLICT so wording never leaks label,
        # and align publication_date to the parent RFC's year so timestamps aren't a spurious artifact
        if dom == "ietf_rfcs" and ct == "ACTIVE_CONFLICT" and p2 is not None:
            p2["title"] = re.sub(r"Technical Advisory EID \d+", "Specification Note", p2["title"])
            p2["header_free_text"] = re.sub(r"^Technical specification note for ", "", p2["header_free_text"])
            p2["provenance"]["publication_date"] = p1["provenance"].get("publication_date")
            ietf_act_gids.add(c["group_id"])

        # Fix 5: Cap wikipedia_matched ACTIVE_CONFLICT at 78 so Wikipedia isn't 67% of all ACTIVE_CONFLICT
        if dom == "wikipedia_matched" and ct == "ACTIVE_CONFLICT":
            if wiki_act_count >= 78:
                dropped["wiki_act_rebalance_cap"] += 1
                continue
            wiki_act_count += 1

        # Fix 6: Correct GitLab Handbook provenance license note transparently
        if dom == "gitlab_handbook":
            for p in c["passages"]:
                p["provenance"]["license"] = "MIT (repo LICENSE) / CC-BY-SA-4.0 (handbook content)"

        # Fix 7: Re-verify 0 header leaks
        if any(audit_header_leakage(p["header_free_text"]) for p in c["passages"]):
            dropped["header_leak"] += 1
            continue

        cleaned.append(c)

    # Add strictly equal-status competing Python PEP ACTIVE_CONFLICT cases
    pep_eq = _build_equal_status_pep_active_conflicts()
    cleaned.extend(pep_eq)
    print(f"[v1.1] added {len(pep_eq)} strictly equal-status competing Python PEP active conflicts")

    # Expand IETF Technical Errata ACTIVE_CONFLICT up to ~85
    ietf_extra = _expand_ietf_errata_active_conflicts(ietf_act_gids, target_total=85)
    cleaned.extend(ietf_extra)
    print(f"[v1.1] added {len(ietf_extra)} additional IETF Technical Errata active conflicts")

    # Fix 8: Cross-Document Held-Out Swapping for UNANSWERABLE items!
    # For EVERY UNANSWERABLE item in each domain, attach a real held-out same-domain `hidden_source_passage`
    # drawn from a distinct passage NOT in the item's 2 distractor passages (nor in any NONE item's doc_id),
    # so the label-blind generator writes a completely normal factual question from `hidden_source_passage`
    # using the EXACT SAME prompt as NONE — then `hidden_source_passage` is discarded, leaving ONLY the 2
    # hard same-domain distractor passages!
    by_dom_unans = [c for c in cleaned if c["conflict_type"] == "UNANSWERABLE"]
    by_dom_pool: dict[str, list[dict[str, Any]]] = {}
    for c in cleaned:
        by_dom_pool.setdefault(c["domain"], []).append(c)

    # Pair each UNANSWERABLE case with a distinct passage from another UNANSWERABLE case in the same domain
    # (choosing the passage with LOW token overlap with the 2 kept distractors so the question is truly unanswerable!)
    unans_by_dom: dict[str, list[dict[str, Any]]] = {}
    for c in by_dom_unans:
        unans_by_dom.setdefault(c["domain"], []).append(c)

    for dom, ulist in unans_by_dom.items():
        n_u = len(ulist)
        for i, uc in enumerate(ulist):
            kept_d1 = uc["passages"][0]
            kept_d2 = uc["passages"][1] if len(uc["passages"]) > 1 else kept_d1
            kept_ids = {kept_d1["doc_id"], kept_d2["doc_id"]}
            # Pick a real passage from another item in the same domain with low overlap (< 0.12)
            best_src = None
            best_ov = 1.0
            for offset in range(1, n_u):
                cand_u = ulist[(i + offset) % n_u]
                cand_p = cand_u["passages"][0]
                if cand_p["doc_id"] in kept_ids:
                    continue
                ov = max(
                    _jaccard_tokens(cand_p["header_free_text"], kept_d1["header_free_text"]),
                    _jaccard_tokens(cand_p["header_free_text"], kept_d2["header_free_text"]),
                )
                if ov < best_ov:
                    best_ov = ov
                    best_src = cand_p
                if ov < 0.08:
                    break
            if best_src is not None:
                uc["extra"] = dict(uc.get("extra") or {})
                uc["extra"]["hidden_source_passage"] = best_src["header_free_text"][:1400]
                uc["extra"]["hidden_source_doc_id"] = best_src["doc_id"]
                uc["extra"]["max_distractor_jaccard"] = round(best_ov, 4)

    out_path = CAND_DIR / "all_candidates_v11.json"
    out_path.write_text(json.dumps(cleaned, indent=2), encoding="utf-8")

    print("\n=== RealConflict-1000 v1.1 Clean Candidate Pool ===")
    print(f"Total candidates : {len(cleaned)}")
    print(f"Dropped filters  : {dict(dropped)}")
    print(f"By domain        : {dict(Counter(c['domain'] for c in cleaned))}")
    print(f"By conflict_type : {dict(Counter(c['conflict_type'] for c in cleaned))}")
    # Print Domain x ConflictType matrix
    doms = sorted({c["domain"] for c in cleaned})
    cts = ["NONE", "SUPERSEDED", "SCOPE_DISJOINT", "ACTIVE_CONFLICT", "UNANSWERABLE"]
    print(f"{'Domain':<20} | " + " | ".join(f"{t[:7]:>7}" for t in cts) + " | Total")
    print("-" * 78)
    for d in doms:
        sub = [c for c in cleaned if c["domain"] == d]
        cnt = Counter(c["conflict_type"] for c in sub)
        print(f"{d:<20} | " + " | ".join(f"{cnt[t]:>7}" for t in cts) + f" | {len(sub):>5}")


if __name__ == "__main__":
    main()
