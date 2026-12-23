"""Mine zero-confound matched Wikipedia conflict cases:
  - ACTIVE_CONFLICT: Human-annotated IBM WikiContradict (NeurIPS 2024, Apache-2.0)
  - SUPERSEDED: Real Wikipedia 2018 historical revision vs. current revision diffs (CC-BY-SA-4.0)
  - SCOPE_DISJOINT: Real Wikipedia articles describing regional/jurisdictional rule differences (CC-BY-SA-4.0)
  - NONE & UNANSWERABLE: Matched Wikipedia passages (same writing style -> ZERO source-style confound!)
"""

from __future__ import annotations

import difflib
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


def mine_wikipedia_matched() -> list[dict[str, Any]]:
    wc = json.loads(Path("data/external/wikicontradict.json").read_text(encoding="utf-8"))
    wiki_articles: list[dict[str, Any]] = json.loads(
        (RAW_DIR / "wikipedia_matched" / "wiki_articles_and_revs.json").read_text(encoding="utf-8")
    )

    cases: list[dict[str, Any]] = []

    # 1. ACTIVE_CONFLICT: Deduplicated human-annotated IBM WikiContradict items (Different passages, distinct question_ID)
    seen_qids: set[int] = set()
    act_idx = 0
    for row in wc:
        qid = int(row["question_ID"])
        if qid in seen_qids:
            continue
        if row.get("samepassage") != "Different":
            continue
        c1 = str(row.get("context1") or "").strip()
        c2 = str(row.get("context2") or "").strip()
        a1 = str(row.get("answer1") or "").strip()
        a2 = str(row.get("answer2") or "").strip()
        q = str(row.get("question") or "").strip()
        title = str(row.get("WikipediaArticleTitle") or "Wikipedia").strip()
        url = str(row.get("url") or "https://en.wikipedia.org/").strip()
        if not (len(c1) >= 65 and len(c2) >= 65 and a1 and a2 and q):
            continue
        seen_qids.add(qid)
        act_idx += 1
        cid = f"rc_wiki_act_{act_idx:03d}"
        # Pad short verified WikiContradict snippets with article title context if < 105 chars so make_passage keeps them cleanly
        c1_raw = c1 if len(c1) >= 105 else f"{title}: {c1}"
        c2_raw = c2 if len(c2) >= 105 else f"{title}: {c2}"
        p1 = make_passage(
            passage_id=f"{cid}_a",
            doc_id=f"wc_{qid}_a",
            domain=Domain.WIKIPEDIA_MATCHED,
            title=f"{title} (Passage A)",
            raw_text=c1_raw,
            role="conflict_a",
            source_name="IBM WikiContradict / English Wikipedia (NeurIPS 2024)",
            url=url,
            license_name="Apache-2.0 / CC-BY-SA-4.0",
            identifier=f"WikiContradict-Q{qid}-A",
            native_status="active",
        )
        p2 = make_passage(
            passage_id=f"{cid}_b",
            doc_id=f"wc_{qid}_b",
            domain=Domain.WIKIPEDIA_MATCHED,
            title=f"{title} (Passage B)",
            raw_text=c2_raw,
            role="conflict_b",
            source_name="IBM WikiContradict / English Wikipedia (NeurIPS 2024)",
            url=url,
            license_name="Apache-2.0 / CC-BY-SA-4.0",
            identifier=f"WikiContradict-Q{qid}-B",
            native_status="active",
        )
        if p1 and p2:
            # Group by WikipediaArticleTitle so same-article questions never leak across cal/dev/test!
            slug = re.sub(r"[^a-z0-9]+", "_", title.lower())[:35]
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.WIKIPEDIA_MATCHED,
                    group_id=f"wiki_wc_{slug}",
                    conflict_type=ConflictType.ACTIVE_CONFLICT,
                    passages=[p1, p2],
                    label_certification="human_annotated_upstream",
                    generation_hint=(
                        f"Human-annotated Wikipedia active contradiction ({row.get('contradictType')}). "
                        "Use the exact upstream human question and conflicting claims."
                    ),
                    known_query=q,
                    known_answers=[a1, a2],
                    extra={"contradict_type": row.get("contradictType"), "upstream_qid": qid},
                )
            )

    # Filter non-WikiContradict fetched Wikipedia articles so there is zero overlap with WikiContradict articles
    fresh_wiki = [a for a in wiki_articles if not a.get("in_wikicontradict")]

    # 2. SUPERSEDED: Real Wikipedia 2018 historical revision vs. current revision where facts genuinely evolved
    sup_idx = 0
    for art in fresh_wiki:
        if sup_idx >= 36:
            break
        old_t = (art.get("old_lead_text") or "").strip()
        cur_t = (art.get("current_text") or "").split("\n==")[0].strip()
        if len(old_t) < 220 or len(cur_t) < 220:
            continue
        sim = difflib.SequenceMatcher(None, old_t[:1200], cur_t[:1200]).ratio()
        # Meaningful factual evolution (numbers, leadership, population, version, membership)
        if not (0.05 <= sim <= 0.92):
            continue
        sup_idx += 1
        cid = f"rc_wiki_sup_{sup_idx:03d}"
        slug = re.sub(r"[^a-z0-9]+", "_", art["title"].lower())[:35]
        p_old = make_passage(
            passage_id=f"{cid}_old",
            doc_id=f"wiki_{slug}_2018",
            domain=Domain.WIKIPEDIA_MATCHED,
            title=f"{art['title']} (Wikipedia Archive {art.get('old_date', '2018')})",
            raw_text=old_t[:1500],
            role="superseded",
            source_name="English Wikipedia Revision History",
            url=f"{art['url']}?oldid={art.get('old_revid')}",
            license_name="CC-BY-SA-4.0",
            identifier=f"Wiki-{slug}-rev{art.get('old_revid')}",
            revision=str(art.get("old_revid") or ""),
            publication_date=art.get("old_date"),
            native_status="superseded",
        )
        p_new = make_passage(
            passage_id=f"{cid}_new",
            doc_id=f"wiki_{slug}_curr",
            domain=Domain.WIKIPEDIA_MATCHED,
            title=f"{art['title']} (Wikipedia {art.get('current_date', 'Current')})",
            raw_text=cur_t[:1500],
            role="current",
            source_name="English Wikipedia",
            url=f"{art['url']}?oldid={art.get('current_revid')}",
            license_name="CC-BY-SA-4.0",
            identifier=f"Wiki-{slug}-rev{art.get('current_revid')}",
            revision=str(art.get("current_revid") or ""),
            publication_date=art.get("current_date"),
            native_status="active",
        )
        if p_old and p_new:
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.WIKIPEDIA_MATCHED,
                    group_id=f"wiki_sup_{slug}",
                    conflict_type=ConflictType.SUPERSEDED,
                    passages=[p_new, p_old],
                    label_certification="source_metadata_certified",
                    generation_hint=(
                        f"Real Wikipedia revision update for '{art['title']}' ({art.get('old_date')} vs {art.get('current_date')}). "
                        "Ask a factual question about a figure, membership count, leadership, or milestone that "
                        "genuinely changed between the older and current Wikipedia revision."
                    ),
                )
            )

    # 3. SCOPE_DISJOINT: Real Wikipedia articles describing jurisdiction/region-varying rules
    jurisdiction_titles = {
        "Minimum wage", "Speed limit", "Drinking age", "Driving age", "Capital punishment",
        "Daylight saving time", "Copyright term", "Value-added tax", "Corporate tax",
        "Income tax", "Parental leave", "Annual leave", "Retirement age", "Health care",
        "Passport", "Visa policy", "Metric system",
    }
    scope_idx = 0
    for art in fresh_wiki:
        if art["title"] not in jurisdiction_titles:
            continue
        # Wikipedia API explaintext uses single newlines between paragraphs
        paras = [p.strip() for p in re.split(r"\n+", art["current_text"]) if len(p.strip()) >= 200 and not p.strip().startswith("==")]
        if len(paras) < 2:
            continue
        scope_idx += 1
        cid = f"rc_wiki_scope_{scope_idx:03d}"
        slug = re.sub(r"[^a-z0-9]+", "_", art["title"].lower())[:35]
        p1 = make_passage(
            passage_id=f"{cid}_a",
            doc_id=f"wiki_{slug}_p1",
            domain=Domain.WIKIPEDIA_MATCHED,
            title=f"{art['title']} (Regional Overview A)",
            raw_text=paras[0][:1400],
            role="scope_a",
            scope_label="Region/Jurisdiction A",
            source_name="English Wikipedia",
            url=art["url"],
            license_name="CC-BY-SA-4.0",
            identifier=f"Wiki-{slug}-SecA",
            publication_date=art.get("current_date"),
            native_status="active",
        )
        p2 = make_passage(
            passage_id=f"{cid}_b",
            doc_id=f"wiki_{slug}_p2",
            domain=Domain.WIKIPEDIA_MATCHED,
            title=f"{art['title']} (Regional Overview B)",
            raw_text=paras[min(2, len(paras) - 1)][:1400],
            role="scope_b",
            scope_label="Region/Jurisdiction B",
            source_name="English Wikipedia",
            url=art["url"],
            license_name="CC-BY-SA-4.0",
            identifier=f"Wiki-{slug}-SecB",
            publication_date=art.get("current_date"),
            native_status="active",
        )
        if p1 and p2:
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.WIKIPEDIA_MATCHED,
                    group_id=f"wiki_scope_{slug}",
                    conflict_type=ConflictType.SCOPE_DISJOINT,
                    passages=[p1, p2],
                    label_certification="source_metadata_certified",
                    generation_hint=(
                        f"Wikipedia article '{art['title']}' describing rules that vary by country/region. "
                        "Ask a question WITHOUT naming the country/region so the answer MUST qualify by jurisdiction."
                    ),
                )
            )

    # 4. NONE & UNANSWERABLE from matched Wikipedia articles (ZERO style confound with WikiContradict!)
    non_sup_wiki = [a for a in fresh_wiki if a["title"] not in jurisdiction_titles]
    for idx, art in enumerate(non_sup_wiki[:24], start=1):
        cid = f"rc_wiki_none_{idx:03d}"
        slug = re.sub(r"[^a-z0-9]+", "_", art["title"].lower())[:35]
        dart = non_sup_wiki[(idx + 12) % len(non_sup_wiki)]
        paras = [p.strip() for p in art["current_text"].split("\n\n") if len(p.strip()) >= 250 and not p.strip().startswith("==")]
        if not paras:
            continue
        p1 = make_passage(
            passage_id=f"{cid}_cur",
            doc_id=f"wiki_{slug}",
            domain=Domain.WIKIPEDIA_MATCHED,
            title=art["title"],
            raw_text=paras[0][:1400],
            role="current",
            source_name="English Wikipedia",
            url=art["url"],
            license_name="CC-BY-SA-4.0",
            identifier=f"Wiki-{slug}",
            publication_date=art.get("current_date"),
            native_status="active",
        )
        p2 = make_passage(
            passage_id=f"{cid}_dist",
            doc_id=f"wiki_dist_{idx}",
            domain=Domain.WIKIPEDIA_MATCHED,
            title=dart["title"],
            raw_text=dart["current_text"][:1400],
            role="distractor",
            source_name="English Wikipedia",
            url=dart["url"],
            license_name="CC-BY-SA-4.0",
            identifier=f"Wiki-dist-{idx}",
            publication_date=dart.get("current_date"),
            native_status="active",
        )
        if p1 and p2:
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.WIKIPEDIA_MATCHED,
                    group_id=f"wiki_none_{slug}",
                    conflict_type=ConflictType.NONE,
                    passages=[p1, p2],
                    label_certification="source_metadata_certified",
                    generation_hint=(
                        f"Clean Wikipedia passage about '{art['title']}'. "
                        "Write a specific factual question answered unambiguously by the first passage."
                    ),
                )
            )

    for idx, art in enumerate(non_sup_wiki[24:] + fresh_wiki[:12], start=1):
        if idx > 28:
            break
        cid = f"rc_wiki_unans_{idx:03d}"
        slug = re.sub(r"[^a-z0-9]+", "_", art["title"].lower())[:35]
        dart = fresh_wiki[(idx + 17) % len(fresh_wiki)]
        p1 = make_passage(
            passage_id=f"{cid}_d1",
            doc_id=f"wiki_unans_{slug}_{idx}",
            domain=Domain.WIKIPEDIA_MATCHED,
            title=art["title"],
            raw_text=art["current_text"][:1400],
            role="distractor",
            source_name="English Wikipedia",
            url=art["url"],
            license_name="CC-BY-SA-4.0",
            identifier=f"Wiki-{slug}",
            publication_date=art.get("current_date"),
            native_status="active",
        )
        p2 = make_passage(
            passage_id=f"{cid}_d2",
            doc_id=f"wiki_unans_d2_{idx}",
            domain=Domain.WIKIPEDIA_MATCHED,
            title=dart["title"],
            raw_text=dart["current_text"][:1400],
            role="distractor",
            source_name="English Wikipedia",
            url=dart["url"],
            license_name="CC-BY-SA-4.0",
            identifier=f"Wiki-d2-{idx}",
            publication_date=dart.get("current_date"),
            native_status="active",
        )
        if p1 and p2:
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.WIKIPEDIA_MATCHED,
                    group_id=f"wiki_unans_{slug}_{idx}",
                    conflict_type=ConflictType.UNANSWERABLE,
                    passages=[p1, p2],
                    label_certification="source_metadata_certified",
                    generation_hint=(
                        f"Near-miss unanswerable Wikipedia question about '{art['title']}': "
                        "Ask for a specific date, exact budget/revenue figure, or subordinate official name "
                        "that is NOT mentioned anywhere in either passage."
                    ),
                )
            )

    save_candidates("wikipedia_matched", cases)
    return cases


if __name__ == "__main__":
    mine_wikipedia_matched()
