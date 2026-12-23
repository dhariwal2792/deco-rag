"""Mine real-world typed-conflict evidence cases from the full official Python PEPs corpus (749 PEPs, CC0)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from benchmarks.realconflict.miners.common import (
    RAW_DIR,
    make_candidate_case,
    make_passage,
    save_candidates,
)
from benchmarks.realconflict.schema import ConflictType, Domain

PEP_DIR = RAW_DIR / "python_peps" / "peps"


def _parse_pep(path: Path) -> dict[str, Any] | None:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    lines = raw.splitlines()
    headers: dict[str, str] = {}
    last_key = ""
    body_start = 0
    for idx, ln in enumerate(lines[:60]):
        if not ln.strip():
            body_start = idx + 1
            break
        m = re.match(r"^([A-Za-z-]+):\s*(.*)$", ln)
        if m:
            last_key = m.group(1).strip()
            headers[last_key] = m.group(2).strip()
        elif last_key and (ln.startswith(" ") or ln.startswith("\t")):
            headers[last_key] = headers[last_key] + " " + ln.strip()
    pep_num_str = headers.get("PEP", "")
    if not pep_num_str.isdigit():
        return None
    pep_num = int(pep_num_str)
    body = "\n".join(lines[body_start:]).strip()
    if len(body) < 300:
        return None

    # Extract key sections (Abstract / Specification / Motivation / Rationale)
    sec_map: dict[str, str] = {}
    # RST headings have underline === or ---
    sec_splits = re.split(r"(?m)^([^\n]+)\n([=\-~]{3,})\s*$", body)
    if len(sec_splits) >= 4:
        for i in range(1, len(sec_splits) - 1, 3):
            h = sec_splits[i].strip()
            content = sec_splits[i + 2].strip() if i + 2 < len(sec_splits) else ""
            if len(content) >= 120:
                sec_map[h] = content

    # Pick richest technical excerpt (Abstract + Specification/Motivation)
    picked_parts: list[str] = []
    for pref in ("Abstract", "Specification", "Summary", "Rationale", "Motivation", "Schedule", "Release Schedule"):
        for k, v in sec_map.items():
            if pref.lower() in k.lower() and v not in picked_parts:
                picked_parts.append(f"{k}\n{v[:1000]}")
                break
        if sum(len(x) for x in picked_parts) >= 1300:
            break
    excerpt = "\n\n".join(picked_parts) if picked_parts else body[:1500]
    created = headers.get("Created", "")
    # Parse year from Created (e.g. 15-Oct-2017)
    ym = re.search(r"\b(19\d{2}|20\d{2})\b", created)
    pub_year = ym.group(1) if ym else None

    return {
        "num": pep_num,
        "path": path,
        "filename": path.name,
        "url": f"https://github.com/python/peps/blob/main/peps/{path.name}",
        "title": headers.get("Title", f"PEP {pep_num}"),
        "status": headers.get("Status", ""),
        "type": headers.get("Type", ""),
        "topic": headers.get("Topic", ""),
        "python_version": headers.get("Python-Version", ""),
        "created": created,
        "pub_year": pub_year,
        "superseded_by": [int(x) for x in re.findall(r"\d+", headers.get("Superseded-By", ""))],
        "replaced_by": [int(x) for x in re.findall(r"\d+", headers.get("Replaced-By", ""))],
        "replaces": [int(x) for x in re.findall(r"\d+", headers.get("Replaces", ""))],
        "raw_header_plus_excerpt": "\n".join(lines[:body_start]) + "\n\n" + excerpt,
        "excerpt": excerpt,
        "sections": sec_map,
    }


def _to_passage(
    pep: dict[str, Any],
    *,
    case_id: str,
    suffix: str,
    role: str,
    scope_label: str | None = None,
    section_override: str | None = None,
    text_override: str | None = None,
) -> Any:
    raw = text_override if text_override is not None else pep["raw_header_plus_excerpt"]
    return make_passage(
        passage_id=f"{case_id}_{suffix}",
        doc_id=f"pep_{pep['num']}",
        domain=Domain.PYTHON_PEPS,
        title=f"PEP {pep['num']}: {pep['title']}",
        raw_text=raw,
        role=role,
        source_name="Python Enhancement Proposals (python/peps)",
        url=pep["url"],
        license_name="CC0-1.0",
        identifier=f"PEP-{pep['num']}",
        revision=pep["python_version"] or None,
        publication_date=pep["pub_year"],
        section=section_override or "Abstract & Specification",
        scope_label=scope_label,
        native_status=pep["status"].lower() or None,
    )


def mine_python_peps() -> list[dict[str, Any]]:
    peps: dict[int, dict[str, Any]] = {}
    for p in sorted(list(PEP_DIR.glob("pep-*.rst")) + list(PEP_DIR.glob("pep-*.txt"))):
        parsed = _parse_pep(p)
        if parsed:
            peps[parsed["num"]] = parsed

    cases: list[dict[str, Any]] = []
    used_groups: set[str] = set()

    # 1. SUPERSEDED: Every official Superseded-By / Replaced-By / Replaces pair in python/peps
    sup_pairs: list[tuple[int, int]] = []
    seen_sup: set[tuple[int, int]] = set()
    for num, p in sorted(peps.items()):
        for nxt in p["superseded_by"] + p["replaced_by"]:
            if nxt in peps and (num, nxt) not in seen_sup:
                sup_pairs.append((num, nxt))
                seen_sup.add((num, nxt))
        for prev in p["replaces"]:
            if prev in peps and (prev, num) not in seen_sup:
                sup_pairs.append((prev, num))
                seen_sup.add((prev, num))

    for idx, (old_n, new_n) in enumerate(sup_pairs, start=1):
        old_p, new_p = peps[old_n], peps[new_n]
        cid = f"rc_pep_sup_{idx:03d}"
        p_old = _to_passage(old_p, case_id=cid, suffix="old", role="superseded")
        p_new = _to_passage(new_p, case_id=cid, suffix="new", role="current")
        if p_old and p_new:
            gid = f"pep_pair_{min(old_n, new_n)}_{max(old_n, new_n)}"
            used_groups.add(gid)
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.PYTHON_PEPS,
                    group_id=gid,
                    conflict_type=ConflictType.SUPERSEDED,
                    passages=[p_new, p_old],
                    label_certification="source_metadata_certified",
                    generation_hint=(
                        f"PEP {new_n} ({new_p['title']}, {new_p['pub_year']}) officially supersedes "
                        f"PEP {old_n} ({old_p['title']}, {old_p['pub_year']}). "
                        "Write a realistic Python developer question asking about the current specification/rule "
                        "where the two PEPs give different mechanisms or rules."
                    ),
                )
            )
            # If both PEPs have distinct deep Specification sections, create a second distinct query targeting a different technical detail
            old_spec = next((v for k, v in old_p["sections"].items() if "spec" in k.lower() or "rationale" in k.lower()), "")
            new_spec = next((v for k, v in new_p["sections"].items() if "spec" in k.lower() or "rationale" in k.lower()), "")
            if len(old_spec) > 600 and len(new_spec) > 600 and idx <= 25:
                cid2 = f"rc_pep_sup_{idx:03d}b"
                p_old2 = _to_passage(
                    old_p, case_id=cid2, suffix="old", role="superseded",
                    section_override="Specification Detail", text_override=old_spec[200:1800]
                )
                p_new2 = _to_passage(
                    new_p, case_id=cid2, suffix="new", role="current",
                    section_override="Specification Detail", text_override=new_spec[200:1800]
                )
                if p_old2 and p_new2:
                    cases.append(
                        make_candidate_case(
                            case_id=cid2,
                            domain=Domain.PYTHON_PEPS,
                            group_id=gid,
                            conflict_type=ConflictType.SUPERSEDED,
                            passages=[p_new2, p_old2],
                            label_certification="source_metadata_certified",
                            generation_hint=(
                                f"Second distinct technical aspect where PEP {new_n} supersedes PEP {old_n}. "
                                "Ask about a specific implementation or behavioral detail changed in the newer spec."
                            ),
                        )
                    )

    # 2. SCOPE_DISJOINT: Official Python version-scoped release schedules & version-specific PEPs
    # Pair consecutive Python 3.x release schedules + version-scoped feature PEPs
    release_peps = [
        p for p in peps.values()
        if "release schedule" in p["title"].lower() and p["python_version"] and p["num"] >= 478
    ]
    release_peps.sort(key=lambda x: x["num"])
    scope_idx = 0
    for i in range(len(release_peps) - 1):
        pa, pb = release_peps[i], release_peps[i + 1]
        scope_idx += 1
        cid = f"rc_pep_scope_{scope_idx:03d}"
        sa = f"Python {pa['python_version']}"
        sb = f"Python {pb['python_version']}"
        p1 = _to_passage(pa, case_id=cid, suffix="a", role="scope_a", scope_label=sa)
        p2 = _to_passage(pb, case_id=cid, suffix="b", role="scope_b", scope_label=sb)
        if p1 and p2:
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.PYTHON_PEPS,
                    group_id=f"pep_rel_{pa['num']}_{pb['num']}",
                    conflict_type=ConflictType.SCOPE_DISJOINT,
                    passages=[p1, p2],
                    label_certification="source_metadata_certified",
                    generation_hint=(
                        f"Version-scoped rules: {sa} ({pa['title']}) vs {sb} ({pb['title']}). "
                        "Ask a question WITHOUT specifying the Python version (e.g., asking about release cadence, "
                        "support window, beta/final date, or release manager) so the answer MUST be conditional on Python version."
                    ),
                )
            )

    # Also pair Final PEPs sharing the same Topic (Typing, Packaging, Governance) with distinct Python-Version scopes
    by_topic: dict[str, list[dict[str, Any]]] = {}
    for p in peps.values():
        if p["status"] in ("Final", "Active") and p["python_version"] and p["topic"]:
            by_topic.setdefault(p["topic"].lower(), []).append(p)
    # Also group by keyword clusters (typing, packaging, async, import, exception, match)
    kw_groups: dict[str, list[dict[str, Any]]] = {}
    for kw in ("typing", "packaging", "asyncio", "exception", "import", "string", "dictionary", "integer", "enum"):
        matched = [
            p for p in peps.values()
            if p["status"] in ("Final", "Active")
            and p["python_version"]
            and kw in p["title"].lower()
            and p["num"] not in {x for pair in sup_pairs for x in pair}
        ]
        matched.sort(key=lambda x: x["num"])
        if len(matched) >= 2:
            kw_groups[kw] = matched

    used_scope_nums: set[int] = set()
    for kw, grp in kw_groups.items():
        for i in range(0, len(grp) - 1, 2):
            pa, pb = grp[i], grp[i + 1]
            if pa["python_version"] == pb["python_version"]:
                continue
            if pa["num"] in used_scope_nums or pb["num"] in used_scope_nums:
                continue
            used_scope_nums.update({pa["num"], pb["num"]})
            scope_idx += 1
            cid = f"rc_pep_scope_{scope_idx:03d}"
            sa = f"Python {pa['python_version']}+ ({pa['title'][:45]})"
            sb = f"Python {pb['python_version']}+ ({pb['title'][:45]})"
            p1 = _to_passage(pa, case_id=cid, suffix="a", role="scope_a", scope_label=sa)
            p2 = _to_passage(pb, case_id=cid, suffix="b", role="scope_b", scope_label=sb)
            if p1 and p2:
                cases.append(
                    make_candidate_case(
                        case_id=cid,
                        domain=Domain.PYTHON_PEPS,
                        group_id=f"pep_scope_{pa['num']}_{pb['num']}",
                        conflict_type=ConflictType.SCOPE_DISJOINT,
                        passages=[p1, p2],
                        label_certification="source_metadata_certified",
                        generation_hint=(
                            f"Two active Python PEPs with different Python version/feature scopes on '{kw}': "
                            f"PEP {pa['num']} ({sa}) vs PEP {pb['num']} ({sb}). "
                            "Ask a question where the right behavior depends on which Python version or use-case applies."
                        ),
                    )
                )

    # 3. ACTIVE_CONFLICT: Competing PEP proposals (pairs of Rejected/Draft/Deferred PEPs proposing
    # mutually incompatible designs for the same Python feature, e.g., governance PEPs 8010-8016,
    # packaging PEPs, pattern matching, etc.)
    competing_clusters: list[tuple[str, list[int]]] = [
        ("python_governance_model", [8010, 8011, 8012, 8013, 8014, 8015, 8016]),
        ("exception_catching_expressions", [463, 754]),
        ("deferred_evaluation_models", [649, 563]),
        ("packaging_lockfiles", [665, 751]),
        ("type_syntax_proposals", [677, 695]),
        ("none_aware_operators", [505, 532]),
        ("string_interpolation_models", [501, 750]),
        ("assignment_expression_proposals", [572, 577]),
        ("switch_case_proposals", [275, 3103]),
        ("decimal_and_rational", [327, 239]),
        ("parallel_concurrency", [554, 734]),
        ("optional_typing_features", [646, 612]),
        ("function_overloading", [3124, 443]),
        ("module_metadata", [345, 566]),
        ("virtual_envs_packaging", [582, 405]),
    ]
    act_idx = 0
    for cname, nums in competing_clusters:
        present = [peps[n] for n in nums if n in peps]
        for i in range(len(present) - 1):
            pa, pb = present[i], present[i + 1]
            # Skip pairs already in sup_pairs
            if (pa["num"], pb["num"]) in seen_sup or (pb["num"], pa["num"]) in seen_sup:
                continue
            act_idx += 1
            cid = f"rc_pep_act_{act_idx:03d}"
            p1 = _to_passage(pa, case_id=cid, suffix="a", role="conflict_a")
            p2 = _to_passage(pb, case_id=cid, suffix="b", role="conflict_b")
            if p1 and p2:
                cases.append(
                    make_candidate_case(
                        case_id=cid,
                        domain=Domain.PYTHON_PEPS,
                        group_id=f"pep_comp_{cname}_{i}",
                        conflict_type=ConflictType.ACTIVE_CONFLICT,
                        passages=[p1, p2],
                        label_certification="source_metadata_certified",
                        generation_hint=(
                            f"Two competing Python design proposals on '{cname}': "
                            f"PEP {pa['num']} ({pa['title']}) vs PEP {pb['num']} ({pb['title']}). "
                            "Ask a question about what the design/governance/syntax rule should be where "
                            "these two proposals directly contradict each other (with status headers stripped)."
                        ),
                    )
                )

    # 4. NONE (Clean active single-truth PEPs) & 5. UNANSWERABLE (Near-miss Final PEPs)
    used_nums = {x for pair in sup_pairs for x in pair} | used_scope_nums | {p["num"] for p in release_peps}
    clean_pool = [
        p for p in sorted(peps.values(), key=lambda x: -x["num"])
        if p["status"] in ("Final", "Active")
        and p["num"] not in used_nums
        and len(p["excerpt"]) >= 500
    ]

    for idx, p in enumerate(clean_pool[:62], start=1):
        cid = f"rc_pep_none_{idx:03d}"
        p1 = _to_passage(p, case_id=cid, suffix="cur", role="current")
        # Add one unrelated Final PEP as a realistic retrieved distractor
        dist = clean_pool[(idx + 60) % len(clean_pool)]
        p_dist = _to_passage(dist, case_id=cid, suffix="dist", role="distractor")
        if p1 and p_dist:
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.PYTHON_PEPS,
                    group_id=f"pep_none_{p['num']}",
                    conflict_type=ConflictType.NONE,
                    passages=[p1, p_dist],
                    label_certification="source_metadata_certified",
                    generation_hint=(
                        f"Clean active Python specification PEP {p['num']} ({p['title']}). "
                        "Write a specific factual question answered unambiguously by the first passage."
                    ),
                )
            )

    for idx, p in enumerate(clean_pool[62:118], start=1):
        cid = f"rc_pep_unans_{idx:03d}"
        p1 = _to_passage(p, case_id=cid, suffix="d1", role="distractor")
        p2 = _to_passage(clean_pool[118 + idx], case_id=cid, suffix="d2", role="distractor")
        if p1 and p2:
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.PYTHON_PEPS,
                    group_id=f"pep_unans_{p['num']}",
                    conflict_type=ConflictType.UNANSWERABLE,
                    passages=[p1, p2],
                    label_certification="source_metadata_certified",
                    generation_hint=(
                        f"Near-miss unanswerable query about PEP {p['num']} ({p['title']}): "
                        "Ask a realistic technical question on the SAME general topic (e.g., asking for a specific "
                        "benchmark number, CLI flag, or edge-case rule) that is genuinely NOT answered anywhere in either passage."
                    ),
                )
            )

    save_candidates("python_peps", cases)
    return cases


if __name__ == "__main__":
    mine_python_peps()
