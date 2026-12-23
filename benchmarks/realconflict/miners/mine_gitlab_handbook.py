"""Mine real-world corporate policy conflicts from GitLab Public Handbook (MIT License) + real git commit history."""

from __future__ import annotations

import difflib
import json
import re
from typing import Any

from benchmarks.realconflict.miners.common import (
    RAW_DIR,
    clean_markdown,
    make_candidate_case,
    make_passage,
    save_candidates,
    split_markdown_sections,
)
from benchmarks.realconflict.schema import ConflictType, Domain

GL_DIR = RAW_DIR / "gitlab_handbook"
PAGES_DIR = GL_DIR / "pages"


def _extract_title(md: str, fallback: str) -> str:
    m = re.search(r"(?m)^title:\s*['\"]?(.+?)['\"]?\s*$", md[:600])
    return m.group(1).strip() if m else fallback


def _extract_country_label(slug: str, title: str) -> str | None:
    low = (slug + " " + title).lower()
    mapping = [
        ("belgium", "Belgium (GitLab BV)"),
        ("netherlands", "Netherlands (GitLab BV)"),
        ("canada", "Canada (GitLab Canada Corp)"),
        ("france", "France (GitLab France SAS)"),
        ("germany", "Germany (GitLab GmbH)"),
        ("gmbh", "Germany (GitLab GmbH)"),
        ("united-kingdom", "United Kingdom (GitLab UK Ltd)"),
        ("ltd-benefits", "United Kingdom (GitLab UK Ltd)"),
        ("united-states", "United States (GitLab Inc)"),
        ("inc-benefits", "United States (GitLab Inc)"),
        ("australia", "Australia (GitLab Pty Ltd)"),
        ("pty-ltd", "Australia (GitLab Pty Ltd)"),
        ("india", "India"),
        ("ireland", "Ireland"),
        ("japan", "Japan (GitLab GK)"),
        ("singapore", "Singapore"),
        ("korea", "South Korea"),
        ("spain", "Spain"),
        ("italy", "Italy"),
        ("poland", "Poland"),
        ("new-zealand", "New Zealand"),
    ]
    for k, v in mapping:
        if k in low:
            return v
    return None


def mine_gitlab_handbook() -> list[dict[str, Any]]:
    histories: list[dict[str, Any]] = json.loads((GL_DIR / "policy_histories.json").read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = []

    # 1. SUPERSEDED: Real GitLab git-history corporate policy updates (old commit -> latest commit)
    sup_idx = 0
    for hrec in histories:
        if sup_idx >= 65:
            break
        if "old_sha" not in hrec:
            continue
        slug = hrec["slug"]
        p_old_f = PAGES_DIR / f"old__{slug}"
        p_new_f = PAGES_DIR / f"latest__{slug}"
        if not p_old_f.exists() or not p_new_f.exists():
            continue
        raw_old = p_old_f.read_text(encoding="utf-8", errors="ignore")
        raw_new = p_new_f.read_text(encoding="utf-8", errors="ignore")
        title = _extract_title(raw_new, slug)
        s_old = dict(split_markdown_sections(raw_old))
        s_new = dict(split_markdown_sections(raw_new))

        added_for_page = 0
        for heading, new_body in s_new.items():
            if heading not in s_old or added_for_page >= 3:
                continue
            c_old = clean_markdown(s_old[heading])
            c_new = clean_markdown(new_body)
            if not (200 <= len(c_old) <= 2400 and 200 <= len(c_new) <= 2400):
                continue
            sim = difflib.SequenceMatcher(None, c_old[:1200], c_new[:1200]).ratio()
            # Substantive real policy edit (not trivial whitespace/typo, not unrelated rewrite)
            if not (0.20 <= sim <= 0.92):
                continue
            sup_idx += 1
            added_for_page += 1
            cid = f"rc_gl_sup_{sup_idx:03d}"
            p_old = make_passage(
                passage_id=f"{cid}_old",
                doc_id=f"gl_{slug}_old",
                domain=Domain.GITLAB_HANDBOOK,
                title=f"GitLab Handbook ({hrec['old_date']}): {title} - {heading}",
                raw_text=c_old,
                role="superseded",
                source_name="GitLab Public Handbook (MIT License)",
                url=hrec["old_url"],
                license_name="MIT",
                identifier=f"GitLab-{slug[:35]}@{hrec['old_sha'][:8]}",
                revision=hrec["old_sha"][:12],
                publication_date=hrec["old_date"],
                section=heading,
                native_status="superseded",
            )
            p_new = make_passage(
                passage_id=f"{cid}_new",
                doc_id=f"gl_{slug}_new",
                domain=Domain.GITLAB_HANDBOOK,
                title=f"GitLab Handbook ({hrec['latest_date']}): {title} - {heading}",
                raw_text=c_new,
                role="current",
                source_name="GitLab Public Handbook (MIT License)",
                url=hrec["url"],
                license_name="MIT",
                identifier=f"GitLab-{slug[:35]}@{hrec['latest_sha'][:8]}",
                revision=hrec["latest_sha"][:12],
                publication_date=hrec["latest_date"],
                section=heading,
                native_status="active",
            )
            if p_old and p_new:
                cases.append(
                    make_candidate_case(
                        case_id=cid,
                        domain=Domain.GITLAB_HANDBOOK,
                        group_id=f"gl_hist_{slug[:30]}_{added_for_page}",
                        conflict_type=ConflictType.SUPERSEDED,
                        passages=[p_new, p_old],
                        label_certification="source_metadata_certified",
                        generation_hint=(
                            f"Real GitLab corporate policy update in '{title} -> {heading}' "
                            f"from {hrec['old_date']} to {hrec['latest_date']}. "
                            "Ask a realistic employee question about the current policy rule/amount/process "
                            "that actually changed between the older and newer revision."
                        ),
                    )
                )

    # 2. SCOPE_DISJOINT: Real country/entity-specific GitLab benefits & leave policies (Belgium vs Netherlands vs Canada vs France vs Germany vs UK vs US vs Australia!)
    entity_pages: list[tuple[str, dict[str, Any], list[tuple[str, str]]]] = []
    for hrec in histories:
        slug = hrec["slug"]
        p_new_f = PAGES_DIR / f"latest__{slug}"
        if not p_new_f.exists():
            continue
        raw = p_new_f.read_text(encoding="utf-8", errors="ignore")
        title = _extract_title(raw, slug)
        country = _extract_country_label(slug, title)
        if country:
            secs = [(h, clean_markdown(b)) for h, b in split_markdown_sections(raw) if len(clean_markdown(b)) >= 200]
            if secs:
                entity_pages.append((country, hrec, secs))

    # Match sections across distinct countries that cover the same HR topic (parental leave, vacation/PTO, sick leave, pension, medical/healthcare, holidays)
    hr_topics = [
        ("parental_leave", ["parental", "maternity", "paternity"]),
        ("sick_leave", ["sick", "illness", "medical leave", "disability"]),
        ("vacation_pto", ["vacation", "annual leave", "time off", "holiday", "pto"]),
        ("pension_retirement", ["pension", "retirement", "401k", "superannuation", "rrsp"]),
        ("health_insurance", ["medical", "health", "dental", "vision", "insurance"]),
        ("life_insurance", ["life insurance", "death", "accidental"]),
        ("allowance_reimbursement", ["allowance", "meal", "commut", "internet", "wellness", "stipend"]),
    ]
    scope_idx = 0
    seen_scope_pairs: set[tuple[str, str, str]] = set()
    for tname, kws in hr_topics:
        matching_by_country: list[tuple[str, dict[str, Any], str, str]] = []
        for country, hrec, secs in entity_pages:
            for sh, sb in secs:
                if any(k in sh.lower() or k in sb[:250].lower() for k in kws):
                    matching_by_country.append((country, hrec, sh, sb))
                    break
        # Pair distinct countries on this exact HR benefit topic
        for i in range(len(matching_by_country)):
            for j in range(i + 1, len(matching_by_country)):
                if scope_idx >= 75:
                    break
                ca, ha, sha, sba = matching_by_country[i]
                cb, hb, shb, sbb = matching_by_country[j]
                if ca == cb:
                    continue
                key = (tname, min(ca, cb), max(ca, cb))
                if key in seen_scope_pairs:
                    continue
                seen_scope_pairs.add(key)
                scope_idx += 1
                cid = f"rc_gl_scope_{scope_idx:03d}"
                p1 = make_passage(
                    passage_id=f"{cid}_a",
                    doc_id=f"gl_{ha['slug']}",
                    domain=Domain.GITLAB_HANDBOOK,
                    title=f"GitLab Benefits ({ca}): {sha}",
                    raw_text=sba[:1500],
                    role="scope_a",
                    scope_label=ca,
                    source_name="GitLab Public Handbook (MIT License)",
                    url=ha["url"],
                    license_name="MIT",
                    identifier=f"GitLab-{ha['slug'][:30]}",
                    revision=ha["latest_sha"][:12],
                    publication_date=ha["latest_date"],
                    section=sha,
                    native_status="active",
                )
                p2 = make_passage(
                    passage_id=f"{cid}_b",
                    doc_id=f"gl_{hb['slug']}",
                    domain=Domain.GITLAB_HANDBOOK,
                    title=f"GitLab Benefits ({cb}): {shb}",
                    raw_text=sbb[:1500],
                    role="scope_b",
                    scope_label=cb,
                    source_name="GitLab Public Handbook (MIT License)",
                    url=hb["url"],
                    license_name="MIT",
                    identifier=f"GitLab-{hb['slug'][:30]}",
                    revision=hb["latest_sha"][:12],
                    publication_date=hb["latest_date"],
                    section=shb,
                    native_status="active",
                )
                if p1 and p2:
                    cases.append(
                        make_candidate_case(
                            case_id=cid,
                            domain=Domain.GITLAB_HANDBOOK,
                            group_id=f"gl_country_{tname}_{scope_idx}",
                            conflict_type=ConflictType.SCOPE_DISJOINT,
                            passages=[p1, p2],
                            label_certification="source_metadata_certified",
                            generation_hint=(
                                f"Real corporate regional policy split on '{tname}': {ca} vs {cb}. "
                                "Ask an employee HR/benefits question WITHOUT specifying which country the employee lives in, "
                                f"so the correct answer MUST be conditional on {ca} vs {cb}."
                            ),
                        )
                    )

    # 3. NONE & UNANSWERABLE from clean non-entity corporate Security, Legal, People-Group handbook pages
    non_entity_secs: list[tuple[dict[str, Any], str, str, str]] = []
    for hrec in histories:
        slug = hrec["slug"]
        p_new_f = PAGES_DIR / f"latest__{slug}"
        if not p_new_f.exists():
            continue
        raw = p_new_f.read_text(encoding="utf-8", errors="ignore")
        title = _extract_title(raw, slug)
        if _extract_country_label(slug, title):
            continue
        for sh, sb in split_markdown_sections(raw):
            c = clean_markdown(sb)
            if 350 <= len(c) <= 1700:
                non_entity_secs.append((hrec, title, sh, c))
                break

    for idx, (hrec, title, sh, c) in enumerate(non_entity_secs[:40], start=1):
        cid = f"rc_gl_none_{idx:03d}"
        dhrec, dtitle, dsh, dc = non_entity_secs[(idx + 20) % len(non_entity_secs)]
        p1 = make_passage(
            passage_id=f"{cid}_cur",
            doc_id=f"gl_{hrec['slug']}",
            domain=Domain.GITLAB_HANDBOOK,
            title=f"GitLab Handbook: {title} - {sh}",
            raw_text=c,
            role="current",
            source_name="GitLab Public Handbook (MIT License)",
            url=hrec["url"],
            license_name="MIT",
            identifier=f"GitLab-{hrec['slug'][:35]}",
            revision=hrec["latest_sha"][:12],
            publication_date=hrec["latest_date"],
            section=sh,
            native_status="active",
        )
        p2 = make_passage(
            passage_id=f"{cid}_dist",
            doc_id=f"gl_{dhrec['slug']}",
            domain=Domain.GITLAB_HANDBOOK,
            title=f"GitLab Handbook: {dtitle} - {dsh}",
            raw_text=dc,
            role="distractor",
            source_name="GitLab Public Handbook (MIT License)",
            url=dhrec["url"],
            license_name="MIT",
            identifier=f"GitLab-{dhrec['slug'][:35]}",
            revision=dhrec["latest_sha"][:12],
            publication_date=dhrec["latest_date"],
            section=dsh,
            native_status="active",
        )
        if p1 and p2:
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.GITLAB_HANDBOOK,
                    group_id=f"gl_none_{hrec['slug'][:30]}",
                    conflict_type=ConflictType.NONE,
                    passages=[p1, p2],
                    label_certification="source_metadata_certified",
                    generation_hint=(
                        f"Clean active GitLab corporate policy '{title} -> {sh}'. "
                        "Write a specific employee/compliance question answered directly by the first passage."
                    ),
                )
            )

    for idx, (hrec, title, sh, c) in enumerate(non_entity_secs[40:78], start=1):
        cid = f"rc_gl_unans_{idx:03d}"
        dhrec, dtitle, dsh, dc = non_entity_secs[(idx + 10) % len(non_entity_secs)]
        p1 = make_passage(
            passage_id=f"{cid}_d1",
            doc_id=f"gl_{hrec['slug']}",
            domain=Domain.GITLAB_HANDBOOK,
            title=f"GitLab Handbook: {title} - {sh}",
            raw_text=c,
            role="distractor",
            source_name="GitLab Public Handbook (MIT License)",
            url=hrec["url"],
            license_name="MIT",
            identifier=f"GitLab-{hrec['slug'][:35]}",
            revision=hrec["latest_sha"][:12],
            publication_date=hrec["latest_date"],
            section=sh,
            native_status="active",
        )
        p2 = make_passage(
            passage_id=f"{cid}_d2",
            doc_id=f"gl_{dhrec['slug']}",
            domain=Domain.GITLAB_HANDBOOK,
            title=f"GitLab Handbook: {dtitle} - {dsh}",
            raw_text=dc,
            role="distractor",
            source_name="GitLab Public Handbook (MIT License)",
            url=dhrec["url"],
            license_name="MIT",
            identifier=f"GitLab-{dhrec['slug'][:35]}",
            revision=dhrec["latest_sha"][:12],
            publication_date=dhrec["latest_date"],
            section=dsh,
            native_status="active",
        )
        if p1 and p2:
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.GITLAB_HANDBOOK,
                    group_id=f"gl_unans_{hrec['slug'][:30]}",
                    conflict_type=ConflictType.UNANSWERABLE,
                    passages=[p1, p2],
                    label_certification="source_metadata_certified",
                    generation_hint=(
                        f"Near-miss unanswerable corporate policy question related to '{title} -> {sh}': "
                        "Ask for a specific dollar cap, SLA in hours, approval VP title, or country exception "
                        "that is NOT stated anywhere in either passage."
                    ),
                )
            )

    save_candidates("gitlab_handbook", cases)
    return cases


if __name__ == "__main__":
    mine_gitlab_handbook()
