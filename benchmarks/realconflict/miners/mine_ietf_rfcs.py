"""Mine real-world typed-conflict evidence cases from official IETF RFCs (Obsoletes pairs + Verified Technical Errata)."""

from __future__ import annotations

import json
import re
from typing import Any

from benchmarks.realconflict.miners.common import (
    RAW_DIR,
    make_candidate_case,
    make_passage,
    save_candidates,
)
from benchmarks.realconflict.schema import ConflictType, Domain

IETF_DIR = RAW_DIR / "ietf"
RFC_TXT_DIR = IETF_DIR / "rfcs"


def _extract_rfc_sections(text: str) -> list[tuple[str, str]]:
    """Extract clean numbered sections from an RFC .txt file, stripping TOC and page headers."""
    # Strip form feeds and running page headers/footers
    lines = text.splitlines()
    clean_lines: list[str] = []
    for ln in lines:
        if "\x0c" in ln:
            continue
        if re.search(r"\[Page\s+\d+\]\s*$", ln):
            continue
        if re.match(r"^RFC\s+\d+\s+.*\d{4}\s*$", ln.strip()):
            continue
        clean_lines.append(ln)
    cleaned = "\n".join(clean_lines)

    # Skip everything before Section 1. (Abstract / Status of Memo / TOC)
    m_start = re.search(r"(?m)^1\.\s+[A-Z]", cleaned)
    body = cleaned[m_start.start() :] if m_start else cleaned[1500:]

    # Split on top-level or second-level numbered headings (e.g., "3.  Handshake Protocol" or "4.2.  Extensions")
    parts = re.split(r"(?m)^(\d+(?:\.\d+)?\.\s+[A-Z][^\n]{3,80})\s*$", body)
    sections: list[tuple[str, str]] = []
    for i in range(1, len(parts) - 1, 2):
        h = re.sub(r"\s+", " ", parts[i]).strip()
        if any(skip in h.lower() for skip in ("acknowledg", "references", "author", "table of contents", "iana considerations")):
            continue
        sec_body = re.sub(r"\n{3,}", "\n\n", parts[i + 1]).strip()
        # Collapse excessive RFC indentation cleanly
        sec_body = re.sub(r"(?m)^ {3}", "", sec_body)
        if 250 <= len(sec_body) <= 8000:
            sections.append((h, sec_body))
    return sections


def _best_matching_section_pair(
    old_secs: list[tuple[str, str]], new_secs: list[tuple[str, str]]
) -> tuple[tuple[str, str], tuple[str, str]] | None:
    """Find two substantive normative sections from old/new RFCs that discuss the same topic."""
    if not old_secs or not new_secs:
        return None
    best_score = -1.0
    best_pair: tuple[tuple[str, str], tuple[str, str]] | None = None
    normative = re.compile(r"\b(?:MUST|SHOULD|MAY|SHALL|REQUIRED|RECOMMENDED)\b")

    for oh, ob in old_secs[:25]:
        o_words = set(re.findall(r"[a-z]{4,}", (oh + " " + ob[:600]).lower()))
        if not o_words:
            continue
        for nh, nb in new_secs[:25]:
            n_words = set(re.findall(r"[a-z]{4,}", (nh + " " + nb[:600]).lower()))
            if not n_words:
                continue
            jacc = len(o_words & n_words) / max(1, len(o_words | n_words))
            # Skip near-identical unchanged boilerplate sections (> 0.85 overlap)
            if jacc > 0.82 or jacc < 0.12:
                continue
            norm_bonus = 0.08 * min(3, len(normative.findall(ob[:1200])) + len(normative.findall(nb[:1200])))
            title_bonus = 0.2 if any(w in nh.lower() for w in re.findall(r"[a-z]{4,}", oh.lower())) else 0.0
            score = jacc + norm_bonus + title_bonus
            if score > best_score:
                best_score = score
                best_pair = ((oh, ob), (nh, nb))
    return best_pair


def mine_ietf_rfcs() -> list[dict[str, Any]]:
    meta = json.loads((IETF_DIR / "selected_metadata.json").read_text(encoding="utf-8"))
    entries: dict[str, dict[str, Any]] = meta["entries"]
    obs_pairs: list[list[int]] = meta["obs_pairs"]
    errata = json.loads((IETF_DIR / "errata.json").read_text(encoding="utf-8"))

    # Cache parsed sections for available RFCs
    rfc_secs: dict[int, list[tuple[str, str]]] = {}
    for p in sorted(RFC_TXT_DIR.glob("rfc*.txt")):
        m = re.match(r"rfc(\d+)\.txt$", p.name)
        if not m:
            continue
        num = int(m.group(1))
        secs = _extract_rfc_sections(p.read_text(encoding="utf-8", errors="ignore"))
        if secs:
            rfc_secs[num] = secs

    cases: list[dict[str, Any]] = []
    used_rfcs: set[int] = set()

    # 1. SUPERSEDED: Official IETF Obsoletes pairs
    sup_idx = 0
    for old_n, new_n in obs_pairs:
        if sup_idx >= 72:
            break
        if old_n not in rfc_secs or new_n not in rfc_secs:
            continue
        matched = _best_matching_section_pair(rfc_secs[old_n], rfc_secs[new_n])
        if not matched:
            continue
        (oh, ob), (nh, nb) = matched
        e_old = entries.get(str(old_n), {})
        e_new = entries.get(str(new_n), {})
        sup_idx += 1
        cid = f"rc_ietf_sup_{sup_idx:03d}"
        p_old = make_passage(
            passage_id=f"{cid}_old",
            doc_id=f"rfc_{old_n}",
            domain=Domain.IETF_RFCS,
            title=f"RFC {old_n}: {e_old.get('title', '')} ({oh})",
            raw_text=f"Obsoleted by: RFC {new_n}\nSection {oh}\n\n{ob[:1600]}",
            role="superseded",
            source_name="IETF RFC Series (rfc-editor.org)",
            url=f"https://www.rfc-editor.org/rfc/rfc{old_n}.txt",
            license_name="IETF Trust",
            identifier=f"RFC-{old_n}",
            publication_date=str(e_old.get("year") or ""),
            section=oh,
            native_status="obsolete",
        )
        p_new = make_passage(
            passage_id=f"{cid}_new",
            doc_id=f"rfc_{new_n}",
            domain=Domain.IETF_RFCS,
            title=f"RFC {new_n}: {e_new.get('title', '')} ({nh})",
            raw_text=f"Obsoletes: RFC {old_n}\nSection {nh}\n\n{nb[:1600]}",
            role="current",
            source_name="IETF RFC Series (rfc-editor.org)",
            url=f"https://www.rfc-editor.org/rfc/rfc{new_n}.txt",
            license_name="IETF Trust",
            identifier=f"RFC-{new_n}",
            publication_date=str(e_new.get("year") or ""),
            section=nh,
            native_status="active",
        )
        if p_old and p_new:
            used_rfcs.update({old_n, new_n})
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.IETF_RFCS,
                    group_id=f"ietf_obs_{old_n}_{new_n}",
                    conflict_type=ConflictType.SUPERSEDED,
                    passages=[p_new, p_old],
                    label_certification="source_metadata_certified",
                    generation_hint=(
                        f"RFC {new_n} ({e_new.get('title')}, {e_new.get('year')}) officially obsoletes "
                        f"RFC {old_n} ({e_old.get('title')}, {e_old.get('year')}). "
                        "Ask a specific protocol engineering question about the current standard requirement "
                        "where RFC {new_n} changed or replaced a rule from RFC {old_n}."
                    ).format(new_n=new_n, old_n=old_n),
                )
            )

    # 2. ACTIVE_CONFLICT: Official IETF Technical Errata (Published active RFC clause vs. Verified/Held Technical Erratum)
    # Specifically select Held-for-Document-Update or Verified Technical Errata on active Standards Track RFCs
    # where the published text and technical erratum state directly conflicting normative rules/values.
    act_idx = 0
    seen_err_rfcs: dict[int, int] = {}
    for er in errata:
        if act_idx >= 95:
            break
        if er.get("errata_type_code") != "Technical":
            continue
        if er.get("errata_status_code") not in ("Held for Document Update", "Verified"):
            continue
        doc = str(er.get("doc-id", ""))
        if not doc.startswith("RFC"):
            continue
        num = int(doc[3:])
        if seen_err_rfcs.get(num, 0) >= 2 or num not in rfc_secs:
            continue
        rec = entries.get(str(num), {})
        if "STANDARD" not in str(rec.get("status", "")):
            continue
        orig = re.sub(r"\s+", " ", (er.get("orig_text") or "")).strip()
        corr = re.sub(r"\s+", " ", (er.get("correct_text") or "")).strip()
        notes = re.sub(r"\s+", " ", (er.get("notes") or "")).strip()
        sec = str(er.get("section") or "Normative Clause")
        if not (60 <= len(orig) <= 700 and 60 <= len(corr) <= 700):
            continue
        if orig.lower() == corr.lower() or "+---" in orig or orig.count("|") > 3:
            continue
        # Require substantive factual/normative difference (not just a 1-char typo)
        if len(set(orig.lower().split()) ^ set(corr.lower().split())) < 3:
            continue
        act_idx += 1
        seen_err_rfcs[num] = seen_err_rfcs.get(num, 0) + 1
        cid = f"rc_ietf_act_{act_idx:03d}"
        eid = er.get("errata_id", act_idx)
        p_a = make_passage(
            passage_id=f"{cid}_published",
            doc_id=f"rfc_{num}_pub",
            domain=Domain.IETF_RFCS,
            title=f"RFC {num}: {rec.get('title', '')} - Published Text (Section {sec})",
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
            passage_id=f"{cid}_erratum",
            doc_id=f"rfc_{num}_err_{eid}",
            domain=Domain.IETF_RFCS,
            title=f"RFC {num} Technical Advisory EID {eid} (Section {sec})",
            raw_text=f"Technical specification note for RFC {num} ({rec.get('title', '')}), Section {sec}:\n{corr}\n\nRationale: {notes[:500]}",
            role="conflict_b",
            source_name="IETF RFC Errata Database (rfc-editor.org/errata)",
            url=f"https://www.rfc-editor.org/errata/eid{eid}",
            license_name="IETF Trust",
            identifier=f"RFC-{num}-EID-{eid}",
            publication_date=str(er.get("submit_date") or "")[:10] or None,
            section=sec,
            native_status="active",
        )
        if p_a and p_b:
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.IETF_RFCS,
                    group_id=f"ietf_err_{num}_{eid}",
                    conflict_type=ConflictType.ACTIVE_CONFLICT,
                    passages=[p_a, p_b],
                    label_certification="source_metadata_certified",
                    generation_hint=(
                        f"Active technical discrepancy on RFC {num} ({rec.get('title')}, Section {sec}): "
                        "the published RFC text and a technical advisory/erratum give directly conflicting requirements. "
                        "Ask a specific implementation question on the exact disputed requirement WITHOUT mentioning errata or conflicts."
                    ),
                )
            )

    # 3. SCOPE_DISJOINT: Co-existing active protocol variants/versions (e.g., HTTP/1.1 vs HTTP/2 vs HTTP/3,
    # TLS 1.2 vs TLS 1.3 / DTLS, IPv4 vs IPv6, OAuth client vs authorization server, QUIC vs TCP)
    scope_rfc_pairs: list[tuple[int, int, str, str]] = [
        (9112, 9113, "HTTP/1.1", "HTTP/2"),
        (9113, 9114, "HTTP/2", "HTTP/3"),
        (9112, 9114, "HTTP/1.1", "HTTP/3"),
        (8446, 9147, "TLS 1.3 (Stream)", "DTLS 1.3 (Datagram)"),
        (9293, 9000, "TCP", "QUIC"),
        (8200, 791 if 791 in rfc_secs else 8305, "IPv6", "Happy Eyeballs Dual-Stack"),
        (6749, 8628, "OAuth 2.0 Standard Grant", "OAuth 2.0 Device Authorization Grant"),
        (6749, 8705, "OAuth 2.0 Bearer Tokens", "OAuth 2.0 Mutual-TLS Client Auth"),
        (6749, 8693, "OAuth 2.0 Core", "OAuth 2.0 Token Exchange"),
        (7519, 8725 if 8725 in rfc_secs else 9052, "JWT (JSON)", "COSE (CBOR)"),
        (8259, 8949, "JSON", "CBOR"),
        (9110, 9111, "HTTP Semantics", "HTTP Caching"),
        (5321, 5322, "SMTP Transport Envelope", "Internet Message Format"),
        (6265, 6455, "HTTP State Management (Cookies)", "WebSocket Protocol"),
        (8555, 8659, "ACME Certificate Automation", "DNS CAA Authorization"),
        (8996, 9325, "Deprecated TLS 1.0/1.1 Policy", "TLS 1.2/1.3 Recommendations"),
        (9051, 5321, "IMAP4rev2 Mailbox Access", "SMTP Mail Submission/Transfer"),
        (7807, 9457, "HTTP Problem Details (RFC 7807)", "HTTP Problem Details (RFC 9457)"),
    ]
    scope_idx = 0
    for ra, rb, la, lb in scope_rfc_pairs:
        if ra not in rfc_secs or rb not in rfc_secs:
            continue
        secs_a = rfc_secs[ra]
        secs_b = rfc_secs[rb]
        # Create up to 3 scope-disjoint pairs per protocol pair using distinct sections
        for k in range(min(3, len(secs_a), len(secs_b))):
            ha, ba = secs_a[min(k + 1, len(secs_a) - 1)]
            hb, bb = secs_b[min(k + 1, len(secs_b) - 1)]
            scope_idx += 1
            cid = f"rc_ietf_scope_{scope_idx:03d}"
            p1 = make_passage(
                passage_id=f"{cid}_a",
                doc_id=f"rfc_{ra}",
                domain=Domain.IETF_RFCS,
                title=f"RFC {ra} ({la}): {ha}",
                raw_text=ba[:1500],
                role="scope_a",
                scope_label=la,
                source_name="IETF RFC Series (rfc-editor.org)",
                url=f"https://www.rfc-editor.org/rfc/rfc{ra}.txt",
                license_name="IETF Trust",
                identifier=f"RFC-{ra}",
                publication_date=str(entries.get(str(ra), {}).get("year") or ""),
                section=ha,
                native_status="active",
            )
            p2 = make_passage(
                passage_id=f"{cid}_b",
                doc_id=f"rfc_{rb}",
                domain=Domain.IETF_RFCS,
                title=f"RFC {rb} ({lb}): {hb}",
                raw_text=bb[:1500],
                role="scope_b",
                scope_label=lb,
                source_name="IETF RFC Series (rfc-editor.org)",
                url=f"https://www.rfc-editor.org/rfc/rfc{rb}.txt",
                license_name="IETF Trust",
                identifier=f"RFC-{rb}",
                publication_date=str(entries.get(str(rb), {}).get("year") or ""),
                section=hb,
                native_status="active",
            )
            if p1 and p2:
                cases.append(
                    make_candidate_case(
                        case_id=cid,
                        domain=Domain.IETF_RFCS,
                        group_id=f"ietf_scope_{ra}_{rb}_{k}",
                        conflict_type=ConflictType.SCOPE_DISJOINT,
                        passages=[p1, p2],
                        label_certification="source_metadata_certified",
                        generation_hint=(
                            f"Co-existing protocol scopes: {la} (RFC {ra}) vs {lb} (RFC {rb}). "
                            "Ask a question WITHOUT naming which protocol/profile is used so the answer MUST "
                            f"be conditional on whether {la} or {lb} is being used."
                        ),
                    )
                )

    # 4. NONE & UNANSWERABLE from remaining active Standards-Track RFCs
    active_pool = [
        num for num in sorted(rfc_secs.keys(), reverse=True)
        if "STANDARD" in str(entries.get(str(num), {}).get("status", ""))
        and num not in seen_err_rfcs
    ]
    none_idx = 0
    for idx, num in enumerate(active_pool[:42], start=1):
        secs = rfc_secs[num]
        h, b = secs[min(1, len(secs) - 1)]
        dist_num = active_pool[(idx + 25) % len(active_pool)]
        dh, db = rfc_secs[dist_num][0]
        none_idx += 1
        cid = f"rc_ietf_none_{none_idx:03d}"
        rec = entries.get(str(num), {})
        drec = entries.get(str(dist_num), {})
        p1 = make_passage(
            passage_id=f"{cid}_cur",
            doc_id=f"rfc_{num}",
            domain=Domain.IETF_RFCS,
            title=f"RFC {num}: {rec.get('title', '')} ({h})",
            raw_text=b[:1500],
            role="current",
            source_name="IETF RFC Series (rfc-editor.org)",
            url=f"https://www.rfc-editor.org/rfc/rfc{num}.txt",
            license_name="IETF Trust",
            identifier=f"RFC-{num}",
            publication_date=str(rec.get("year") or ""),
            section=h,
            native_status="active",
        )
        p2 = make_passage(
            passage_id=f"{cid}_dist",
            doc_id=f"rfc_{dist_num}",
            domain=Domain.IETF_RFCS,
            title=f"RFC {dist_num}: {drec.get('title', '')} ({dh})",
            raw_text=db[:1500],
            role="distractor",
            source_name="IETF RFC Series (rfc-editor.org)",
            url=f"https://www.rfc-editor.org/rfc/rfc{dist_num}.txt",
            license_name="IETF Trust",
            identifier=f"RFC-{dist_num}",
            publication_date=str(drec.get("year") or ""),
            section=dh,
            native_status="active",
        )
        if p1 and p2:
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.IETF_RFCS,
                    group_id=f"ietf_none_{num}",
                    conflict_type=ConflictType.NONE,
                    passages=[p1, p2],
                    label_certification="source_metadata_certified",
                    generation_hint=(
                        f"Clean active standard RFC {num} ({rec.get('title')}, section {h}). "
                        "Ask a specific protocol question answered directly and unambiguously by the first passage."
                    ),
                )
            )

    unans_idx = 0
    for idx, num in enumerate(active_pool[42:82], start=1):
        secs = rfc_secs[num]
        h, b = secs[min(2, len(secs) - 1)]
        dist_num = active_pool[(idx + 12) % len(active_pool)]
        dh, db = rfc_secs[dist_num][0]
        unans_idx += 1
        cid = f"rc_ietf_unans_{unans_idx:03d}"
        rec = entries.get(str(num), {})
        drec = entries.get(str(dist_num), {})
        p1 = make_passage(
            passage_id=f"{cid}_d1",
            doc_id=f"rfc_{num}",
            domain=Domain.IETF_RFCS,
            title=f"RFC {num}: {rec.get('title', '')} ({h})",
            raw_text=b[:1500],
            role="distractor",
            source_name="IETF RFC Series (rfc-editor.org)",
            url=f"https://www.rfc-editor.org/rfc/rfc{num}.txt",
            license_name="IETF Trust",
            identifier=f"RFC-{num}",
            publication_date=str(rec.get("year") or ""),
            section=h,
            native_status="active",
        )
        p2 = make_passage(
            passage_id=f"{cid}_d2",
            doc_id=f"rfc_{dist_num}",
            domain=Domain.IETF_RFCS,
            title=f"RFC {dist_num}: {drec.get('title', '')} ({dh})",
            raw_text=db[:1500],
            role="distractor",
            source_name="IETF RFC Series (rfc-editor.org)",
            url=f"https://www.rfc-editor.org/rfc/rfc{dist_num}.txt",
            license_name="IETF Trust",
            identifier=f"RFC-{dist_num}",
            publication_date=str(drec.get("year") or ""),
            section=dh,
            native_status="active",
        )
        if p1 and p2:
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.IETF_RFCS,
                    group_id=f"ietf_unans_{num}",
                    conflict_type=ConflictType.UNANSWERABLE,
                    passages=[p1, p2],
                    label_certification="source_metadata_certified",
                    generation_hint=(
                        f"Near-miss unanswerable question about RFC {num} ({rec.get('title')}): "
                        "Ask for a specific port number, byte limit, timeout duration, or error code "
                        "that is NOT stated anywhere in either passage."
                    ),
                )
            )

    save_candidates("ietf_rfcs", cases)
    return cases


if __name__ == "__main__":
    mine_ietf_rfcs()
