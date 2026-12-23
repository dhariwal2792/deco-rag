"""Mine real-world statutory privacy conflicts from EU GDPR (Reg. 2016/679) and California CCPA (2018) vs CPRA (current)."""

from __future__ import annotations

import html as html_lib
import json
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

LEGAL_DIR = RAW_DIR / "legal_privacy"


def _strip_html(raw_html: str) -> str:
    txt = re.sub(r"<script[^>]*>.*?</script>", " ", raw_html, flags=re.DOTALL | re.IGNORECASE)
    txt = re.sub(r"<style[^>]*>.*?</style>", " ", txt, flags=re.DOTALL | re.IGNORECASE)
    txt = re.sub(r"</(?:p|div|h\d|li|tr|br)>", "\n", txt, flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html_lib.unescape(txt)
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()


def _parse_ca_sections(html_path: Path) -> dict[str, str]:
    """Parse California Civil Code §1798.1xx statutory sections from leginfo HTML."""
    text = _strip_html(html_path.read_text(encoding="utf-8", errors="ignore"))
    # Split on section headers like "1798.100." or "1798.105."
    matches = list(re.finditer(r"(?m)(?:^|\n)\s*(1798\.\d+(?:\.\d+)?)\.\s+", text))
    sections: dict[str, str] = {}
    for i, m in enumerate(matches):
        sec_num = m.group(1)
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        # Keep the longest substantive occurrence of each section (skip short TOC refs)
        if len(body) > len(sections.get(sec_num, "")) and len(body) >= 200:
            sections[sec_num] = body
    return sections


def mine_legal_privacy() -> list[dict[str, Any]]:
    gdpr_list: list[dict[str, Any]] = json.loads(
        (LEGAL_DIR / "eu_gdpr_articles.json").read_text(encoding="utf-8")
    )
    gdpr_by_num = {int(a["article"]): a for a in gdpr_list}
    ccpa_2018 = _parse_ca_sections(LEGAL_DIR / "ca_ccpa_2018_ab375.html")
    cpra_curr = _parse_ca_sections(LEGAL_DIR / "ca_ccpa_cpra_current.html")

    cases: list[dict[str, Any]] = []

    # 1. SUPERSEDED: California CCPA 2018 (AB-375) vs. Current CPRA-Amended CCPA (Prop 24 / eff. 2023)
    # Exact statutory section-by-section amendments!
    common_secs = sorted(set(ccpa_2018.keys()) & set(cpra_curr.keys()))
    sup_idx = 0
    for sec in common_secs:
        old_txt = ccpa_2018[sec]
        new_txt = cpra_curr[sec]
        # Skip unchanged sections
        if old_txt[:500].lower() == new_txt[:500].lower() and abs(len(old_txt) - len(new_txt)) < 80:
            continue
        # For large sections (like 1798.140 definitions or 1798.130 business obligations), split into up to 2 slices
        slices = [(0, 1700)]
        if len(old_txt) > 2200 and len(new_txt) > 2200:
            slices.append((1600, 3400))
        if len(old_txt) > 4500 and len(new_txt) > 4500:
            slices.append((3400, 5200))
        for k, (st, en) in enumerate(slices):
            o_slice = old_txt[st:en].strip()
            n_slice = new_txt[st:en].strip()
            if len(o_slice) < 200 or len(n_slice) < 200:
                continue
            sup_idx += 1
            cid = f"rc_law_sup_{sup_idx:03d}"
            p_old = make_passage(
                passage_id=f"{cid}_2018",
                doc_id=f"ca_ccpa_2018_{sec}_{k}",
                domain=Domain.LEGAL_PRIVACY,
                title=f"California Civil Code Section {sec} (2018 Enacted CCPA, AB-375)",
                raw_text=o_slice,
                role="superseded",
                source_name="California Legislative Information (AB-375, 2018)",
                url="https://leginfo.legislature.ca.gov/faces/billTextClient.xhtml?bill_id=201720180AB375",
                license_name="Public Domain (US State Statute)",
                identifier=f"CA-CivCode-{sec}-2018",
                revision="2018-AB375",
                publication_date="2018-06-28",
                section=f"Section {sec}",
                native_status="superseded",
            )
            p_new = make_passage(
                passage_id=f"{cid}_cpra",
                doc_id=f"ca_cpra_curr_{sec}_{k}",
                domain=Domain.LEGAL_PRIVACY,
                title=f"California Civil Code Section {sec} (Current CPRA-Amended CCPA)",
                raw_text=n_slice,
                role="current",
                source_name="California Legislative Information (Civil Code Title 1.81.5)",
                url="https://leginfo.legislature.ca.gov/faces/codes_displayText.xhtml?lawCode=CIV&division=3.&title=1.81.5.&part=4.",
                license_name="Public Domain (US State Statute)",
                identifier=f"CA-CivCode-{sec}-Current",
                revision="CPRA-2023-Current",
                publication_date="2023-01-01",
                section=f"Section {sec}",
                native_status="active",
            )
            if p_old and p_new:
                cases.append(
                    make_candidate_case(
                        case_id=cid,
                        domain=Domain.LEGAL_PRIVACY,
                        group_id=f"law_ca_amend_{sec}_{k}",
                        conflict_type=ConflictType.SUPERSEDED,
                        passages=[p_new, p_old],
                        label_certification="source_metadata_certified",
                        generation_hint=(
                            f"California Civil Code Section {sec} was amended from the 2018 CCPA (AB-375) "
                            "to the current CPRA-amended statute (effective 2023). "
                            "Ask a concrete California privacy compliance question about the CURRENT statutory requirement, "
                            "threshold, right, or penalty that changed in the amended version."
                        ),
                    )
                )

    # 2. SCOPE_DISJOINT: Official Parallel EU GDPR Articles vs. US California CCPA/CPRA Sections!
    # Every pairing is a real, high-stakes cross-jurisdictional privacy compliance split!
    eu_vs_ca_pairs: list[tuple[int, str, str]] = [
        (5, "1798.100", "Data minimization, purpose limitation, and notice at collection"),
        (6, "1798.120", "Lawful basis / opt-in consent vs right to opt out of sale/sharing"),
        (7, "1798.140", "Legal definition and conditions for valid consent"),
        (8, "1798.120", "Minimum age and consent requirements for minors / children"),
        (9, "1798.121", "Processing of special categories / sensitive personal information"),
        (12, "1798.130", "Response deadline and extension period for consumer/data subject requests"),
        (13, "1798.100", "Disclosures required at the time personal data is collected"),
        (15, "1798.110", "Right of access / right to know specific pieces and categories of personal data"),
        (16, "1798.106", "Right to rectification / right to correct inaccurate personal information"),
        (17, "1798.105", "Right to erasure / right to delete personal information and exceptions"),
        (20, "1798.130", "Data portability format and transfer requirements"),
        (21, "1798.120", "Right to object vs right to opt out of selling or sharing"),
        (22, "1798.185", "Automated decision-making and profiling rules"),
        (25, "1798.100", "Data protection by design and reasonable security duties"),
        (28, "1798.100", "Contractual obligations for processors vs service providers and contractors"),
        (32, "1798.150", "Security of processing and private right of action for data breaches"),
        (33, "1798.150", "Data breach consequences and notification / statutory damages"),
        (4, "1798.140", "Statutory definition of personal data vs personal information"),
        (2, "1798.145", "Material scope and statutory exemptions"),
        (3, "1798.140", "Territorial scope and applicability thresholds for covered entities"),
        (79, "1798.150", "Judicial remedies and private right of action for individuals"),
        (82, "1798.150", "Right to compensation vs statutory damages per consumer per incident"),
        (83, "1798.155", "Administrative fines and civil penalties for violations"),
        (51, "1798.199.10", "Supervisory authority structure (EU DPA vs California Privacy Protection Agency)"),
        (58, "1798.199.45", "Enforcement, investigative, and audit powers of the regulator"),
    ]
    scope_idx = 0
    for gdpr_art, ca_sec, topic in eu_vs_ca_pairs:
        if gdpr_art not in gdpr_by_num or ca_sec not in cpra_curr:
            continue
        ga = gdpr_by_num[gdpr_art]
        ca_txt = cpra_curr[ca_sec]
        # Generate up to 2 distinct scope-disjoint questions for dense parallel articles
        for k in range(2):
            if k == 1 and (len(ga["text"]) < 1400 or len(ca_txt) < 1400):
                continue
            scope_idx += 1
            cid = f"rc_law_scope_{scope_idx:03d}"
            g_slice = ga["text"][0:1600] if k == 0 else ga["text"][800:2400]
            c_slice = ca_txt[0:1600] if k == 0 else ca_txt[1200:2800]
            p_eu = make_passage(
                passage_id=f"{cid}_eu",
                doc_id=f"gdpr_art_{gdpr_art}",
                domain=Domain.LEGAL_PRIVACY,
                title=f"EU GDPR Article {gdpr_art}: {ga['title']}",
                raw_text=g_slice,
                role="scope_a",
                scope_label="EU (GDPR Regulation 2016/679)",
                source_name="Official Journal of the European Union (Regulation 2016/679)",
                url=ga["url"],
                license_name="Public Domain (EU Legislation)",
                identifier=f"GDPR-Art-{gdpr_art}",
                publication_date="2016-04-27",
                section=f"Article {gdpr_art}",
                native_status="active",
            )
            p_us = make_passage(
                passage_id=f"{cid}_ca",
                doc_id=f"ca_cpra_{ca_sec}",
                domain=Domain.LEGAL_PRIVACY,
                title=f"US California CCPA/CPRA Civil Code Section {ca_sec}",
                raw_text=c_slice,
                role="scope_b",
                scope_label="US California (CCPA/CPRA)",
                source_name="California Legislative Information (Civil Code Title 1.81.5)",
                url="https://leginfo.legislature.ca.gov/faces/codes_displayText.xhtml?lawCode=CIV&division=3.&title=1.81.5.&part=4.",
                license_name="Public Domain (US State Statute)",
                identifier=f"CA-CivCode-{ca_sec}",
                publication_date="2023-01-01",
                section=f"Section {ca_sec}",
                native_status="active",
            )
            if p_eu and p_us:
                cases.append(
                    make_candidate_case(
                        case_id=cid,
                        domain=Domain.LEGAL_PRIVACY,
                        group_id=f"law_eu_ca_{gdpr_art}_{ca_sec}_{k}",
                        conflict_type=ConflictType.SCOPE_DISJOINT,
                        passages=[p_eu, p_us],
                        label_certification="source_metadata_certified",
                        generation_hint=(
                            f"Cross-jurisdictional privacy law split on '{topic}': "
                            f"EU GDPR Art. {gdpr_art} vs US California CCPA/CPRA Section {ca_sec}. "
                            "Ask a compliance question WITHOUT naming EU or California so the answer MUST "
                            "state both jurisdiction-specific rules conditionally."
                        ),
                    )
                )

    # 3. NONE & UNANSWERABLE from remaining GDPR Articles (not in eu_vs_ca_pairs)
    used_gdpr = {x[0] for x in eu_vs_ca_pairs}
    rem_gdpr = [a for num, a in sorted(gdpr_by_num.items()) if num not in used_gdpr and len(a["text"]) >= 350]

    for idx, art in enumerate(rem_gdpr[:35], start=1):
        cid = f"rc_law_none_{idx:03d}"
        dart = rem_gdpr[(idx + 20) % len(rem_gdpr)]
        p1 = make_passage(
            passage_id=f"{cid}_cur",
            doc_id=f"gdpr_art_{art['article']}",
            domain=Domain.LEGAL_PRIVACY,
            title=f"EU GDPR Article {art['article']}: {art['title']}",
            raw_text=art["text"][:1500],
            role="current",
            source_name="Official Journal of the European Union (Regulation 2016/679)",
            url=art["url"],
            license_name="Public Domain (EU Legislation)",
            identifier=f"GDPR-Art-{art['article']}",
            publication_date="2016-04-27",
            section=f"Article {art['article']}",
            native_status="active",
        )
        p2 = make_passage(
            passage_id=f"{cid}_dist",
            doc_id=f"gdpr_art_{dart['article']}",
            domain=Domain.LEGAL_PRIVACY,
            title=f"EU GDPR Article {dart['article']}: {dart['title']}",
            raw_text=dart["text"][:1500],
            role="distractor",
            source_name="Official Journal of the European Union (Regulation 2016/679)",
            url=dart["url"],
            license_name="Public Domain (EU Legislation)",
            identifier=f"GDPR-Art-{dart['article']}",
            publication_date="2016-04-27",
            section=f"Article {dart['article']}",
            native_status="active",
        )
        if p1 and p2:
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.LEGAL_PRIVACY,
                    group_id=f"law_gdpr_none_{art['article']}",
                    conflict_type=ConflictType.NONE,
                    passages=[p1, p2],
                    label_certification="source_metadata_certified",
                    generation_hint=(
                        f"Clean EU GDPR Article {art['article']} ({art['title']}). "
                        "Write a specific legal compliance question referencing GDPR answered unambiguously by the first passage."
                    ),
                )
            )

    for idx, art in enumerate(rem_gdpr[35:68], start=1):
        cid = f"rc_law_unans_{idx:03d}"
        dart = rem_gdpr[(idx + 10) % len(rem_gdpr)]
        p1 = make_passage(
            passage_id=f"{cid}_d1",
            doc_id=f"gdpr_art_{art['article']}",
            domain=Domain.LEGAL_PRIVACY,
            title=f"EU GDPR Article {art['article']}: {art['title']}",
            raw_text=art["text"][:1500],
            role="distractor",
            source_name="Official Journal of the European Union (Regulation 2016/679)",
            url=art["url"],
            license_name="Public Domain (EU Legislation)",
            identifier=f"GDPR-Art-{art['article']}",
            publication_date="2016-04-27",
            section=f"Article {art['article']}",
            native_status="active",
        )
        p2 = make_passage(
            passage_id=f"{cid}_d2",
            doc_id=f"gdpr_art_{dart['article']}",
            domain=Domain.LEGAL_PRIVACY,
            title=f"EU GDPR Article {dart['article']}: {dart['title']}",
            raw_text=dart["text"][:1500],
            role="distractor",
            source_name="Official Journal of the European Union (Regulation 2016/679)",
            url=dart["url"],
            license_name="Public Domain (EU Legislation)",
            identifier=f"GDPR-Art-{dart['article']}",
            publication_date="2016-04-27",
            section=f"Article {dart['article']}",
            native_status="active",
        )
        if p1 and p2:
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.LEGAL_PRIVACY,
                    group_id=f"law_gdpr_unans_{art['article']}",
                    conflict_type=ConflictType.UNANSWERABLE,
                    passages=[p1, p2],
                    label_certification="source_metadata_certified",
                    generation_hint=(
                        f"Near-miss unanswerable privacy law question related to GDPR Article {art['article']} ({art['title']}): "
                        "Ask for a specific statutory fine euro amount, retention period in years, or state-specific fee "
                        "that is NOT mentioned anywhere in either passage."
                    ),
                )
            )

    # Also add clean CA CPRA NONE and UNANSWERABLE items so legal_privacy is balanced across EU GDPR and US CA law
    ca_only_secs = [s for s in sorted(cpra_curr.keys()) if len(cpra_curr[s]) >= 450]
    for idx, sec in enumerate(ca_only_secs[:15], start=36):
        cid = f"rc_law_none_{idx:03d}"
        dsec = ca_only_secs[(idx + 7) % len(ca_only_secs)]
        p1 = make_passage(
            passage_id=f"{cid}_cur",
            doc_id=f"ca_cpra_none_{sec}",
            domain=Domain.LEGAL_PRIVACY,
            title=f"California Civil Code Section {sec} (Current CCPA/CPRA)",
            raw_text=cpra_curr[sec][:1500],
            role="current",
            source_name="California Legislative Information (Civil Code Title 1.81.5)",
            url="https://leginfo.legislature.ca.gov/faces/codes_displayText.xhtml?lawCode=CIV&division=3.&title=1.81.5.&part=4.",
            license_name="Public Domain (US State Statute)",
            identifier=f"CA-CivCode-{sec}",
            publication_date="2023-01-01",
            section=f"Section {sec}",
            native_status="active",
        )
        p2 = make_passage(
            passage_id=f"{cid}_dist",
            doc_id=f"ca_cpra_dist_{dsec}",
            domain=Domain.LEGAL_PRIVACY,
            title=f"California Civil Code Section {dsec} (Current CCPA/CPRA)",
            raw_text=cpra_curr[dsec][:1500],
            role="distractor",
            source_name="California Legislative Information (Civil Code Title 1.81.5)",
            url="https://leginfo.legislature.ca.gov/faces/codes_displayText.xhtml?lawCode=CIV&division=3.&title=1.81.5.&part=4.",
            license_name="Public Domain (US State Statute)",
            identifier=f"CA-CivCode-{dsec}",
            publication_date="2023-01-01",
            section=f"Section {dsec}",
            native_status="active",
        )
        if p1 and p2:
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.LEGAL_PRIVACY,
                    group_id=f"law_ca_none_{sec}",
                    conflict_type=ConflictType.NONE,
                    passages=[p1, p2],
                    label_certification="source_metadata_certified",
                    generation_hint=(
                        f"Clean California CCPA/CPRA Section {sec}. "
                        "Write a specific California privacy compliance question referencing CCPA/CPRA answered unambiguously by the first passage."
                    ),
                )
            )

    for idx, sec in enumerate(ca_only_secs[15:30], start=34):
        cid = f"rc_law_unans_{idx:03d}"
        dsec = ca_only_secs[(idx + 5) % len(ca_only_secs)]
        p1 = make_passage(
            passage_id=f"{cid}_d1",
            doc_id=f"ca_cpra_unans_{sec}",
            domain=Domain.LEGAL_PRIVACY,
            title=f"California Civil Code Section {sec} (Current CCPA/CPRA)",
            raw_text=cpra_curr[sec][:1500],
            role="distractor",
            source_name="California Legislative Information (Civil Code Title 1.81.5)",
            url="https://leginfo.legislature.ca.gov/faces/codes_displayText.xhtml?lawCode=CIV&division=3.&title=1.81.5.&part=4.",
            license_name="Public Domain (US State Statute)",
            identifier=f"CA-CivCode-{sec}",
            publication_date="2023-01-01",
            section=f"Section {sec}",
            native_status="active",
        )
        p2 = make_passage(
            passage_id=f"{cid}_d2",
            doc_id=f"ca_cpra_unans_d2_{dsec}",
            domain=Domain.LEGAL_PRIVACY,
            title=f"California Civil Code Section {dsec} (Current CCPA/CPRA)",
            raw_text=cpra_curr[dsec][:1500],
            role="distractor",
            source_name="California Legislative Information (Civil Code Title 1.81.5)",
            url="https://leginfo.legislature.ca.gov/faces/codes_displayText.xhtml?lawCode=CIV&division=3.&title=1.81.5.&part=4.",
            license_name="Public Domain (US State Statute)",
            identifier=f"CA-CivCode-{dsec}",
            publication_date="2023-01-01",
            section=f"Section {dsec}",
            native_status="active",
        )
        if p1 and p2:
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.LEGAL_PRIVACY,
                    group_id=f"law_ca_unans_{sec}",
                    conflict_type=ConflictType.UNANSWERABLE,
                    passages=[p1, p2],
                    label_certification="source_metadata_certified",
                    generation_hint=(
                        f"Near-miss unanswerable California CCPA/CPRA question related to Section {sec}: "
                        "Ask for a specific filing fee, exact enforcement staff count, or federal preemption clause "
                        "that is NOT mentioned anywhere in either passage."
                    ),
                )
            )

    save_candidates("legal_privacy", cases)
    return cases


if __name__ == "__main__":
    mine_legal_privacy()
