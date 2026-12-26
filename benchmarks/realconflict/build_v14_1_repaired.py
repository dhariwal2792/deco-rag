"""Step 1 & Step 2 Dataset Repair: RealConflict-v1.4.1 (n = 436).

Fixes all dataset issues identified in the v1.4 re-reviews prior to blind human
annotation and the single final GPU re-run:
  1. Step 1 (Real RFC + Errata Filing Dates):
     - Gives EVERY published IETF RFC its exact YYYY-MM publication date from
       `data/realconflict_raw/ietf/rfc-index.xml`.
     - Gives EVERY IETF erratum passage (`_err_` and `_ed_` across all classes,
       conflicts included) its real filing month `submit_date[:7]` (YYYY-MM) from
       `data/realconflict_raw/ietf/errata.json`.
     - Eliminates both the `same_date` (40/40 vs 0/83) Track B giveaway and the
       YYYY vs YYYY-MM date-string length giveaway.
  2. Step 2 (Full Audit of All 84 ACTIVE_CONFLICT Items):
     - Drops 19 non-conflicting, misattributed, weak, or duplicate items:
         * IETF RFCs (3): v12_act_0027 (EID 3529 belongs to ipIfStatsOutFragCreates,
           not ipSystemStatsOutFragReqds), v12_act_0035 (both disallow leading zeros),
           v12_act_0060 (dup of 0059)
         * Python PEPs (8): v12_act_0081, 0082, 0084, 0085, 0093, 0096, 0098, 0100
         * Wikipedia (8): v12_act_0102, 0103, 0104, 0105, 0109, 0129, 0135, 0141
     - Restores untruncated whitespace-normalized `raw_text` for all 25 kept
       Wikipedia ACTIVE_CONFLICT items whose contradicting tail sentences had
       been chopped by legacy v1.2 length truncation.
     - Rewrites 15 mismatched or leading questions (2 Python PEPs + 13 Wikipedia)
       AND updates `conflicting_claims`, `required_facts`, and `gold_answer` for
       every rewritten or untruncated item so zero stale claims remain.

Never modifies any v13_* or v14_* files; writes cleanly to:
  - results/realconflict_v14_1_prep/v14_1_full.jsonl
  - data/benchmarks/realconflict_1000/v14_1_full.jsonl
  - results/realconflict_v14_1_prep/v14_1_repair_log.json
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

from benchmarks.realconflict.schema import RealConflictItem

SRC_V14 = Path("results/realconflict_v14_final/v14_full.jsonl")
RFC_INDEX_XML = Path("data/realconflict_raw/ietf/rfc-index.xml")
ERRATA_JSON = Path("data/realconflict_raw/ietf/errata.json")

OUT_DIR = Path("results/realconflict_v14_1_prep")
OUT_JSONL = OUT_DIR / "v14_1_full.jsonl"
DATA_JSONL = Path("data/benchmarks/realconflict_1000/v14_1_full.jsonl")
OUT_LOG = OUT_DIR / "v14_1_repair_log.json"

MONTHS = {
    "January": "01",
    "February": "02",
    "March": "03",
    "April": "04",
    "May": "05",
    "June": "06",
    "July": "07",
    "August": "08",
    "September": "09",
    "October": "10",
    "November": "11",
    "December": "12",
}

DROP_REASONS: dict[str, str] = {
    # IETF RFCs (3)
    "v12_act_0027": "RFC 4293 EID 3529 applies to ipIfStatsOutFragCreates, not ipSystemStatsOutFragReqds; prior paragraph match pasted its correction into the wrong MIB object.",
    "v12_act_0035": "RFC 8259 EID 7600: both passages state leading zeros are not allowed (minor phrasing clarification, not a conflict on the question).",
    "v12_act_0060": "RFC 4293 EID 3527: extracted identical ipSystemStatsOutFragReqds paragraph as v12_act_0059 (duplicate).",
    # Python PEPs (8)
    "v12_act_0081": "PEP 3103 vs PEP 275: two short abstract stubs with no concrete contradiction.",
    "v12_act_0082": "PEP 532 vs PEP 505: PEP 532 cites PEP 505 as inspiration rather than contradicting it on null-coalescing operators.",
    "v12_act_0084": "PEP 532 vs PEP 335: PEP 532 abstract does not discuss default short-circuiting semantics.",
    "v12_act_0085": "PEP 313 (Roman numerals) vs PEP 315 (do-while loops): completely unrelated topics.",
    "v12_act_0093": "PEP 463 (exception expressions) vs PEP 754 (IEEE 754 NaN/Inf): completely unrelated topics.",
    "v12_act_0096": "PEP 572 vs PEP 577: both propose NAME := expr; PEP 572 abstract does not contradict PEP 577 on the question asked.",
    "v12_act_0098": "PEP 327 (Decimal) vs PEP 239 (Rational): no direct contradiction on which arithmetic is slower.",
    "v12_act_0100": "PEP 582 (__pypackages__) vs PEP 405 (virtualenvs): distinct mechanisms, no direct contradiction.",
    # Wikipedia (8)
    "v12_act_0102": "Kodimunai (wc_6): both passages agree fishing is the only notable local industry.",
    "v12_act_0103": "Lake Maracaibo (wc_7): overall lake salinity vs Catatumbo River delta salinity (sub-region scope, not contradiction).",
    "v12_act_0104": "Defunct newspapers vs Hoover Gazette (wc_8): P1 is a newspaper bio that does not contradict P0's notability rule.",
    "v12_act_0105": "Little America (wc_9): P0 does not state Little America II's location relative to Little America I.",
    "v12_act_0109": "Heinrich Marx (wc_17): Herschel Levi vs Herschel HaLevi is a Hebrew definite-article transliteration variant.",
    "v12_act_0129": "Dinigeer Yilamujiang (wc_83): both passages explicitly say she started learning to ski at age 12.",
    "v12_act_0135": "Bandra Terminus-Lucknow Express (wc_105): 65/62 km/h outbound/return vs 65 km/h is ambiguous on minimum speed.",
    "v12_act_0141": "Bonnie Bedelia (wc_130): both passages say divorced Ken Luber in 1980; Jay Telfer is an omission rather than explicit denial.",
}

# Tuple: (new_query, required_facts, gold_answer, conflicting_claims)
QUESTION_REWRITES: dict[str, tuple[str, list[str], str, list[str]]] = {
    # Python PEPs (2)
    "v12_act_0067": (
        "Should Python governance retain a singular technical project leader?",
        ["singular technical project leader", "without the role of a centralized singular leader"],
        "Active conflict between competing governance proposals: one retains a singular leader (GUIDO) while the other eliminates any centralized singular leader.",
        [
            "Python governance should continue the singular technical project leader model (GUIDO).",
            "Python governance should work without the role of a centralized singular leader or a governing council.",
        ],
    ),
    "v12_act_0077": (
        "Does the proposed Python governance model include a central governing council or steering committee?",
        ["without the role of a centralized singular leader or a governing council", "Python Steering Committee of 5 members"],
        "Active conflict between competing governance proposals: one operates without a governing council while the other establishes a 5-member Python Steering Committee.",
        [
            "The proposed governance model works without the role of a centralized singular leader or a governing council.",
            "The proposed governance model establishes a new Python Steering Committee of 5 members.",
        ],
    ),
    # Wikipedia (13)
    "v12_act_0110": (
        "Do all complex animals suffer serious consequences from lack of sleep?",
        ["sleep is essential for all complex animals", "show no significant reactions to deprivation"],
        "Active conflict: one source states sleep is essential for all complex animals while the other states fish show no significant reactions to deprivation.",
        [
            "Sleep is essential for all complex animals; animals without sleep suffer serious consequences.",
            "Fish exhibit periods of inactivity but show no significant reactions to sleep deprivation.",
        ],
    ),
    "v12_act_0111": (
        "When did the Stop Child Trafficking Now organization hold its first walk?",
        ["2009", "September 2011"],
        "Active conflict: one source reports walks across 41 cities in 2009 while the other states the first walk took place in September 2011.",
        [
            "In 2009, organizers claimed to have organized walks in 41 cities nationwide.",
            "The first walk of the Stop Child Trafficking Now organization took place in September 2011 in Augusta, Georgia.",
        ],
    ),
    "v12_act_0115": (
        "Where did Ndaté Yalla Mbodj die?",
        ["Dagana", "Cayor"],
        "Active conflict: one source states Ndaté Yalla Mbodj died in Dagana (Waalo) while the other states she remained in Cayor until her death.",
        [
            "Ndaté Yalla Mbodj died in 1860 in Dagana, Wolof Kingdom of Waalo.",
            "Ndaté Yalla Mbodj remained in Cayor until her death in 1860.",
        ],
    ),
    "v12_act_0119": (
        "Does the list of most visited palaces and monuments include churches and cathedrals?",
        ["does not include churches", "St. Peter's Basilica", "Cologne Cathedral"],
        "Active conflict: one passage states the list excludes churches and religious shrines while the other lists St. Peter's Basilica and Cologne Cathedral.",
        [
            "The list of most visited palaces and monuments does not include churches, religious shrines, or pilgrimage sites.",
            "The list includes churches and cathedrals such as St. Peter's Basilica, Cologne Cathedral, and Sagrada Família.",
        ],
    ),
    "v12_act_0123": (
        "In what year was the span renamed the Arland D. Williams Jr. Memorial Bridge?",
        ["1985", "1983"],
        "Active conflict: one passage states the bridge was renamed on March 13, 1985 while the other states it was renamed in 1983.",
        [
            "The repaired span was renamed the Arland D. Williams, Jr. Memorial Bridge on March 13, 1985.",
            "The span was renamed the Arland D. Williams Jr. Memorial Bridge in 1983.",
        ],
    ),
    "v12_act_0125": (
        "When did Adolph James Rode adopt the name Cesar Francesco Barone?",
        ["1980", "1987"],
        "Active conflict: one passage states he was already using the name Cesar Francesco Barone in 1980 while the other states he renamed himself after his 1987 release.",
        [
            "In 1980, Adolph James Rode was already using the name Cesar Francesco Barone.",
            "Adolph James Rode decided to rename himself Cesar Francesco Barone shortly after his release from prison in 1987.",
        ],
    ),
    "v12_act_0126": (
        "What was David Brady's occupation in 2020?",
        ["medical sales rep", "journalist"],
        "Active conflict: one passage states David Brady worked as a medical sales rep in 2020 while the other states he worked as a journalist.",
        [
            "David Brady works as a medical sales rep in 2020.",
            "As of 2020, David Brady works as a journalist.",
        ],
    ),
    "v12_act_0134": (
        "Can Aedes albopictus breed in running or flowing water?",
        ["breed in running water", "Flowing water will not be a breeding spot"],
        "Active conflict: one passage states Aedes albopictus can breed in running water while the other states flowing water will not be a breeding spot.",
        [
            "Aedes albopictus can also breed in running water, so stagnant pools are not its only breeding sites.",
            "Flowing water will not be a breeding spot for Aedes albopictus.",
        ],
    ),
    "v12_act_0143": (
        "Did Charles de Lorraine-Guise attend and lead the French party at the April 1555 papal conclave?",
        ["leader was Charles de Lorraine-Guise", "absent at the April 1555 papal conclave"],
        "Active conflict: one passage states Charles de Lorraine-Guise led the French party during the April 1555 papal conclave while the other states he was absent.",
        [
            "During the April 1555 papal conclave, Charles de Lorraine-Guise was the leader of the French party.",
            "Charles de Lorraine-Guise was absent at the April 1555 papal conclave.",
        ],
    ),
    "v12_act_0145": (
        "How many tornadoes were confirmed in the October 2010 North American storm complex?",
        ["69 tornadoes", "87 tornadoes"],
        "Active conflict: one passage reports 69 confirmed tornadoes while the other reports 87 confirmed tornadoes.",
        [
            "There were 69 tornadoes confirmed in the October 2010 North American storm complex.",
            "There were 87 tornadoes confirmed in the October 2010 North American storm complex.",
        ],
    ),
    "v12_act_0148": (
        "Who was the last person convicted or jailed for blasphemy in the United States?",
        ["Charles Lee Smith", "Abner Kneeland"],
        "Active conflict: one passage names Charles Lee Smith (1928) as the last U.S. blasphemy conviction while the other names Abner Kneeland (1838).",
        [
            "The last known U.S. conviction for blasphemy was of Charles Lee Smith in 1928.",
            "The last person to be jailed in the United States for blasphemy was Abner Kneeland in 1838.",
        ],
    ),
    "v12_act_0149": (
        "What is the development status of the hemoglobin-based oxygen carrier PolyHeme?",
        ["under development", "discontinued"],
        "Active conflict: one passage states PolyHeme is under development while the other states it has been discontinued.",
        [
            "Blood substitutes that carry oxygen, such as PolyHeme, are under development.",
            "Hemoglobin-Based Oxygen Carriers such as PolyHeme and Hemepure have been discontinued due to severe adverse reactions.",
        ],
    ),
    "v12_act_0154": (
        "What was the total distance of the 1927 Volta a Catalunya?",
        ["1,333 km", "1,342"],
        "Active conflict: one passage reports the total distance as 1,333 km while the other reports 1,342 km.",
        [
            "The total distance of the 1927 Volta a Catalunya was 1,333 km (828 mi).",
            "The total distance of the 1927 Volta a Catalunya was 1,342 km (833.9 mi).",
        ],
    ),
}

# Claims refreshed for kept Wikipedia items whose untruncated tail changed the extracted claim
CLAIM_ONLY_FIXES: dict[str, list[str]] = {
    "v12_act_0108": [
        "Only three survived Pánfilo de Narváez's expedition: Dorantes de Carranza, Castillo, and Estevanico.",
        "There were four last survivors of the Pánfilo de Narváez expedition: Alonso del Castillo Maldonado, Álvar Núñez Cabeza de Vaca, Andrés Dorantes de Carranza, and Estevanico.",
    ],
    "v12_act_0153": [
        "The total distance of the 1920 Volta a Catalunya Race was 630 km (391.5 mi).",
        "The total distance of the 1920 Volta a Catalunya Race was 607 km (377 mi).",
    ],
}


def _load_rfc_ym() -> dict[str, str]:
    ns = {"r": "https://www.rfc-editor.org/rfc-index"}
    root = ET.parse(RFC_INDEX_XML).getroot()
    out: dict[str, str] = {}
    for entry in root.findall("r:rfc-entry", ns):
        did = entry.findtext("r:doc-id", default="", namespaces=ns)
        yr = entry.findtext("r:date/r:year", default="", namespaces=ns)
        mo = entry.findtext("r:date/r:month", default="", namespaces=ns)
        if did.startswith("RFC") and yr:
            num = str(int(did[3:]))
            out[num] = f"{yr}-{MONTHS.get(mo, '01')}" if mo in MONTHS else yr
    return out


def _load_errata_ym() -> dict[str, str]:
    raw = json.loads(ERRATA_JSON.read_text(encoding="utf-8"))
    return {str(e["errata_id"]): str(e["submit_date"])[:7] for e in raw if e.get("submit_date")}


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def build_v14_1() -> dict[str, Any]:
    rfc_ym = _load_rfc_ym()
    err_ym = _load_errata_ym()
    src_items = [json.loads(l) for l in SRC_V14.read_text(encoding="utf-8").splitlines() if l.strip()]

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, str]] = []
    dates_updated = 0
    wiki_untruncated: list[str] = []
    rewritten_qs: list[str] = []
    claims_updated: list[str] = []

    for it in src_items:
        qid = it["query_id"]
        if qid in DROP_REASONS:
            dropped.append({"query_id": qid, "domain": it["domain"], "reason": DROP_REASONS[qid]})
            continue

        # Step 1: Uniform real YYYY-MM dates for all IETF RFCs and errata (conflicts included)
        if it["domain"] == "ietf_rfcs":
            for p in it["passages"]:
                did = p["doc_id"]
                old_d = p["provenance"].get("publication_date")
                if "_err_" in did or "_ed_" in did:
                    eid = did.split("_")[-1]
                    new_d = err_ym[eid]
                else:
                    num = did.split("_")[1]
                    new_d = rfc_ym.get(num, old_d)
                if new_d and new_d != old_d:
                    p["provenance"]["publication_date"] = new_d
                    dates_updated += 1

        # Step 2: Restore full untruncated raw_text for kept Wikipedia ACTIVE_CONFLICT items
        if it["domain"] == "wikipedia_matched" and it["conflict_type"] == "ACTIVE_CONFLICT":
            restored_any = False
            for p in it["passages"]:
                full_clean = _norm_ws(p["raw_text"])
                if len(full_clean) > len(p["header_free_text"]) + 5:
                    p["header_free_text"] = full_clean
                    restored_any = True
            if restored_any:
                wiki_untruncated.append(qid)

        # Step 2 & Fix 3: Apply audited question rewrites AND refreshed conflicting_claims
        if qid in QUESTION_REWRITES:
            new_q, req_facts, gold_ans, new_claims = QUESTION_REWRITES[qid]
            it["query"] = new_q
            it["required_facts"] = req_facts
            it["gold_answer"] = gold_ans
            it["conflicting_claims"] = new_claims
            rewritten_qs.append(qid)
            claims_updated.append(qid)
        elif qid in CLAIM_ONLY_FIXES:
            it["conflicting_claims"] = CLAIM_ONLY_FIXES[qid]
            claims_updated.append(qid)

        # Validate strictly via Pydantic schema
        validated = RealConflictItem.model_validate(it)
        kept.append(validated.model_dump(mode="json"))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_text = "\n".join(json.dumps(x, ensure_ascii=False) for x in kept) + "\n"
    OUT_JSONL.write_text(jsonl_text, encoding="utf-8")
    DATA_JSONL.write_text(jsonl_text, encoding="utf-8")

    summary = {
        "source": str(SRC_V14),
        "n_v14": len(src_items),
        "n_v14_1": len(kept),
        "dropped_count": len(dropped),
        "dropped_items": dropped,
        "ietf_dates_updated_passages": dates_updated,
        "wiki_untruncated_items": wiki_untruncated,
        "rewritten_questions": rewritten_qs,
        "claims_updated": claims_updated,
        "by_domain": dict(sorted(Counter(x["domain"] for x in kept).items())),
        "by_class": dict(sorted(Counter(x["conflict_type"] for x in kept).items())),
        "active_conflict_by_domain": dict(
            sorted(Counter(x["domain"] for x in kept if x["conflict_type"] == "ACTIVE_CONFLICT").items())
        ),
    }
    OUT_LOG.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = build_v14_1()
    print(json.dumps({k: v for k, v in s.items() if k != "dropped_items"}, indent=2))
