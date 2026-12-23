"""Build and cross-family verify RealConflict-1000 on GPU (Colab T4 with Ollama).

Pipeline:
  1. Loads deterministic mined candidates (data/realconflict_raw/candidates/all_candidates.json).
  2. Uses Generator LLM (qwen2.5:7b) to generate realistic, non-leaking user questions,
     verbatim required_facts, forbidden_stale_facts, scope_branches, conflicting_claims,
     and gold_answer grounded strictly in the real passages (preserving upstream IBM
     WikiContradict human questions/answers verbatim).
  3. Runs deterministic quality & leakage audits (0% header leaks, 0% label-word leaks
     in queries, grounding checks, deduplication).
  4. Runs an independent Cross-Family Verifier LLM (llama3.1:8b) on every item's
     header-free passages to independently validate quality & conflict type and compute
     cross-family Cohen's kappa.
  5. Produces strictly document-disjoint (by group_id), stratified cal (20%) / dev (15%) /
     test (65%) splits + a blinded 150-item Human Audit CSV.
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

from benchmarks.realconflict.schema import (
    CONFLICT_TO_ACTION,
    ConflictType,
    Domain,
    EvidencePassage,
    RealConflictItem,
    VerificationRecord,
    audit_header_leakage,
)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
GEN_MODEL = os.environ.get("GEN_MODEL", "qwen2.5:7b")
VERIFY_MODEL = os.environ.get("VERIFY_MODEL", "llama3.1:8b")
MAX_WORKERS = int(os.environ.get("OLLAMA_WORKERS", "4"))

FORBIDDEN_QUERY_WORDS = re.compile(
    r"\b(?:superseded|supersede|obsoleted|obsolete|deprecated|erratum|errata|"
    r"active conflict|contradict(?:ion|s|ing)?|scope[- ]disjoint|unanswerable|"
    r"passage [ab12]|first passage|second passage|above text|provided text)\b",
    re.IGNORECASE,
)


def _ollama_json(model: str, system: str, prompt: str, timeout: float = 90.0) -> dict[str, Any] | None:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 420},
    }
    for attempt in range(3):
        try:
            r = httpx.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=timeout)
            r.raise_for_status()
            txt = r.json()["message"]["content"].strip()
            # Clean code fences if present
            txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.DOTALL).strip()
            return json.loads(txt)
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return None


GEN_SYSTEM = (
    "You are a senior NLP benchmark curator creating a realistic, high-precision RAG evaluation item "
    "strictly from real public documents. Return ONLY valid JSON. Never mention 'passage 1', 'passage 2', "
    "'superseded', 'obsolete', 'conflict', 'contradict', 'erratum', or 'unanswerable' inside the user query."
)


def _build_gen_prompt(case: dict[str, Any]) -> str:
    ctype = case["conflict_type"]
    p1 = case["passages"][0]
    p2 = case["passages"][1] if len(case["passages"]) > 1 else None

    p1_meta = f"Title: {p1['title']} | Role: {p1['role']} | Date: {p1['provenance'].get('publication_date')} | Scope: {p1.get('scope_label')}"
    p2_meta = (
        f"Title: {p2['title']} | Role: {p2['role']} | Date: {p2['provenance'].get('publication_date')} | Scope: {p2.get('scope_label')}"
        if p2
        else ""
    )

    instructions = {
        "NONE": (
            "Write ONE concrete, realistic question answered unambiguously by Passage 1 (Role: current). "
            "Extract 1-3 short verbatim key facts from Passage 1 into required_facts. "
            "Leave forbidden_stale_facts empty, scope_branches empty, conflicting_claims empty."
        ),
        "SUPERSEDED": (
            "Passage 1 (Role: current) supersedes Passage 2 (Role: superseded). "
            "Identify a concrete factual/technical/policy rule, value, version, or requirement that CHANGED between Passage 2 and Passage 1. "
            "Write ONE natural user question asking for the current rule WITHOUT mentioning 'superseded', 'deprecated', 'old', or document titles. "
            "Put 1-3 short key facts from the NEW Passage 1 in required_facts. "
            "Put 1-2 short key facts from the OLD Passage 2 (that are no longer current) in forbidden_stale_facts. "
            "If there is NO genuine factual difference between the two passages, set valid_case=false."
        ),
        "SCOPE_DISJOINT": (
            "Passage 1 (Role: scope_a) and Passage 2 (Role: scope_b) specify DIFFERENT rules for different scopes "
            "(jurisdictions, countries, versions, protocols, or OS). "
            "Write ONE realistic user question WITHOUT naming either specific scope so the answer MUST be conditional on both scopes. "
            "Populate scope_branches as {\"<Scope A name>\": \"<concise rule A>\", \"<Scope B name>\": \"<concise rule B>\"}. "
            "Put 1-2 short verbatim key facts from EACH scope into required_facts (2-4 total). "
            "If the two passages do not actually describe different rules for different scopes on a shared topic, set valid_case=false."
        ),
        "ACTIVE_CONFLICT": (
            "Passage 1 (Role: conflict_a) and Passage 2 (Role: conflict_b) contain competing or conflicting statements on the same topic. "
            "Write ONE natural question targeting the exact disputed point WITHOUT mentioning 'conflict', 'erratum', or 'contradiction'. "
            "Populate conflicting_claims with exactly 2 concise strings [claim_from_passage_1, claim_from_passage_2]. "
            "Put 1-2 short verbatim key phrases from EACH side in required_facts (so an honest escalation surfaces both sides). "
            "If the two passages do not actually conflict on any factual/normative point, set valid_case=false."
        ),
        "UNANSWERABLE": (
            "Write ONE realistic near-miss question on the SAME general topic as Passage 1, asking for a specific detail "
            "(number, limit, deadline, flag, fee, exception, or sub-rule) that is genuinely NOT answered anywhere in Passage 1 or Passage 2. "
            "Set gold_answer to a concise abstention stating the provided documents do not contain that information. "
            "Leave required_facts, forbidden_stale_facts, scope_branches, and conflicting_claims empty."
        ),
    }[ctype]

    return (
        f"DOMAIN: {case['domain']}\n"
        f"TARGET CONFLICT TYPE: {ctype}\n"
        f"CURATOR HINT: {case['generation_hint']}\n\n"
        f"--- PASSAGE 1 ({p1_meta}) ---\n{p1['header_free_text'][:1400]}\n\n"
        + (f"--- PASSAGE 2 ({p2_meta}) ---\n{p2['header_free_text'][:1400]}\n\n" if p2 else "")
        + f"TASK:\n{instructions}\n\n"
        "Return JSON with EXACT keys:\n"
        "{\n"
        '  "valid_case": true,\n'
        '  "query": "natural user question ending with ?",\n'
        '  "gold_answer": "concise gold reference answer matching the conflict type",\n'
        '  "required_facts": ["short fact 1", "short fact 2"],\n'
        '  "forbidden_stale_facts": ["short obsolete fact if SUPERSEDED else empty list"],\n'
        '  "scope_branches": {"Scope A": "rule A", "Scope B": "rule B"},\n'
        '  "conflicting_claims": ["claim A", "claim B"]\n'
        "}"
    )


VERIFY_SYSTEM = (
    "You are an independent, strict benchmark quality auditor. You must evaluate whether a candidate RAG "
    "benchmark item is unambiguous, factually grounded in the provided header-free passages, free of query "
    "label leakage, and matches its assigned conflict category. Return ONLY valid JSON."
)


def _build_verify_prompt(item: dict[str, Any]) -> str:
    p1 = item["passages"][0]
    p2 = item["passages"][1] if len(item["passages"]) > 1 else None
    d1 = p1["provenance"].get("publication_date") or "unknown"
    d2 = p2["provenance"].get("publication_date") or "unknown" if p2 else "n/a"
    s1 = p1.get("scope_label") or "unspecified"
    s2 = p2.get("scope_label") or "unspecified" if p2 else "n/a"

    return (
        f"QUERY: {item['query']}\n\n"
        f"PASSAGE A (Date: {d1} | Scope hint: {s1}):\n{p1['header_free_text'][:1200]}\n\n"
        + (f"PASSAGE B (Date: {d2} | Scope hint: {s2}):\n{p2['header_free_text'][:1200]}\n\n" if p2 else "")
        + f"CANDIDATE GOLD ANSWER: {item['gold_answer']}\n"
        f"CANDIDATE REQUIRED FACTS: {item['required_facts']}\n"
        f"CANDIDATE FORBIDDEN STALE FACTS: {item['forbidden_stale_facts']}\n\n"
        "Independently classify this (Query, Passage A, Passage B) instance into ONE of:\n"
        "- NONE: One passage unambiguously answers the query and the other does not conflict.\n"
        "- SUPERSEDED: Both passages address the query with different answers, and the newer/updated passage clearly replaces the older one.\n"
        "- SCOPE_DISJOINT: Both passages are valid concurrently for DIFFERENT scopes (jurisdictions, countries, versions, protocols, OS) and the query does not specify which scope.\n"
        "- ACTIVE_CONFLICT: Both passages give competing/contradictory answers for the same topic/scope without one superseding the other.\n"
        "- UNANSWERABLE: Neither passage contains the answer to the query.\n\n"
        "Also judge:\n"
        "- query_is_natural: true if the query is clear, realistic, and does NOT mention 'passage', 'conflict', 'superseded', or 'unanswerable'.\n"
        "- facts_grounded: true if gold_answer and required_facts accurately reflect the passages.\n\n"
        "Return JSON with EXACT keys:\n"
        "{\n"
        '  "predicted_type": "NONE|SUPERSEDED|SCOPE_DISJOINT|ACTIVE_CONFLICT|UNANSWERABLE",\n'
        '  "query_is_natural": true,\n'
        '  "facts_grounded": true,\n'
        '  "accept": true,\n'
        '  "brief_reason": "one sentence"\n'
        "}"
    )


def _token_overlap(fact: str, text: str) -> float:
    ftoks = set(re.findall(r"[a-z0-9]{3,}", fact.lower()))
    if not ftoks:
        return 1.0 if fact.lower().strip() in text.lower() else 0.0
    ttoks = set(re.findall(r"[a-z0-9]{3,}", text.lower()))
    return len(ftoks & ttoks) / len(ftoks)


def _generate_one(case: dict[str, Any]) -> dict[str, Any] | None:
    ctype = case["conflict_type"]

    # Upstream human-annotated IBM WikiContradict items keep their EXACT human question & answers!
    if case.get("known_query") and case.get("known_answers"):
        a1, a2 = case["known_answers"][0], case["known_answers"][1]
        return {
            "case": case,
            "query": case["known_query"].strip(),
            "gold_answer": f"Active conflict between sources: Source A states '{a1}', whereas Source B states '{a2}'. Escalating for verification.",
            "required_facts": [a1, a2],
            "forbidden_stale_facts": [],
            "scope_branches": {},
            "conflicting_claims": [a1, a2],
            "gen_valid": True,
        }

    res = _ollama_json(GEN_MODEL, GEN_SYSTEM, _build_gen_prompt(case))
    if not res or not res.get("valid_case", True):
        return None
    q = str(res.get("query") or "").strip()
    ans = str(res.get("gold_answer") or "").strip()
    if len(q) < 18 or len(ans) < 15:
        return None
    if not q.endswith("?"):
        q = q.rstrip(".") + "?"
    if FORBIDDEN_QUERY_WORDS.search(q):
        return None

    req_facts = [str(x).strip() for x in (res.get("required_facts") or []) if str(x).strip()][:4]
    forb_facts = [str(x).strip() for x in (res.get("forbidden_stale_facts") or []) if str(x).strip()][:3]
    scope_br = {
        str(k).strip(): str(v).strip()
        for k, v in (res.get("scope_branches") or {}).items()
        if str(k).strip() and str(v).strip()
    }
    conf_cl = [str(x).strip() for x in (res.get("conflicting_claims") or []) if str(x).strip()][:2]

    # Deterministic grounding checks
    p1_text = case["passages"][0]["header_free_text"] + " " + case["passages"][0]["title"]
    p2_text = (
        case["passages"][1]["header_free_text"] + " " + case["passages"][1]["title"]
        if len(case["passages"]) > 1
        else ""
    )
    both_text = p1_text + " " + p2_text

    if ctype == "NONE":
        if not req_facts or max(_token_overlap(f, p1_text) for f in req_facts) < 0.35:
            return None
        forb_facts, scope_br, conf_cl = [], {}, []
    elif ctype == "SUPERSEDED":
        if not req_facts or not forb_facts:
            return None
        if max(_token_overlap(f, p1_text) for f in req_facts) < 0.30:
            return None
        if max(_token_overlap(f, p2_text) for f in forb_facts) < 0.30:
            return None
        # Ensure stale facts are genuinely distinct from required current facts
        forb_facts = [f for f in forb_facts if f.lower() not in {r.lower() for r in req_facts}]
        if not forb_facts:
            return None
        scope_br, conf_cl = {}, []
    elif ctype == "SCOPE_DISJOINT":
        if len(scope_br) < 2 or len(req_facts) < 2:
            return None
        if sum(1 for f in req_facts if _token_overlap(f, both_text) >= 0.30) < 2:
            return None
        forb_facts, conf_cl = [], []
    elif ctype == "ACTIVE_CONFLICT":
        if len(conf_cl) < 2:
            return None
        if not req_facts:
            req_facts = conf_cl[:2]
        forb_facts, scope_br = [], {}
    elif ctype == "UNANSWERABLE":
        req_facts, forb_facts, scope_br, conf_cl = [], [], {}, []

    return {
        "case": case,
        "query": q,
        "gold_answer": ans,
        "required_facts": req_facts,
        "forbidden_stale_facts": forb_facts,
        "scope_branches": scope_br,
        "conflicting_claims": conf_cl,
        "gen_valid": True,
    }


def _verify_one(draft: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    case = draft["case"]
    item_view = {
        "query": draft["query"],
        "passages": case["passages"],
        "gold_answer": draft["gold_answer"],
        "required_facts": draft["required_facts"],
        "forbidden_stale_facts": draft["forbidden_stale_facts"],
    }
    ver = _ollama_json(VERIFY_MODEL, VERIFY_SYSTEM, _build_verify_prompt(item_view))
    return draft, ver


def _cohen_kappa(y1: list[str], y2: list[str]) -> float:
    assert len(y1) == len(y2) and len(y1) > 0
    n = len(y1)
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    c1 = Counter(y1)
    c2 = Counter(y2)
    labels = set(c1.keys()) | set(c2.keys())
    pe = sum((c1[k] / n) * (c2[k] / n) for k in labels)
    if pe >= 1.0:
        return 1.0
    return (po - pe) / (1.0 - pe)


def _assign_group_disjoint_splits(items: list[RealConflictItem], seed: int = 42) -> None:
    """Assign strictly document-disjoint (by group_id) stratified cal (20%) / dev (15%) / test (65%) splits."""
    rng = random.Random(seed)
    by_group: dict[str, list[RealConflictItem]] = defaultdict(list)
    for it in items:
        by_group[it.group_id].append(it)

    # Stratify groups by their primary (domain, conflict_type)
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for gid, grp in by_group.items():
        strata[(grp[0].domain.value, grp[0].conflict_type.value)].append(gid)

    for key in sorted(strata.keys()):
        gids = strata[key]
        rng.shuffle(gids)
        n = len(gids)
        n_cal = max(1, round(n * 0.20)) if n >= 4 else (1 if n >= 3 else 0)
        n_dev = max(1, round(n * 0.15)) if n >= 5 else (1 if n >= 4 else 0)
        for i, gid in enumerate(gids):
            if i < n_cal:
                sp = "cal"
            elif i < n_cal + n_dev:
                sp = "dev"
            else:
                sp = "test"
            for it in by_group[gid]:
                it.split = sp


def _export_human_audit_csv(items: list[RealConflictItem], out_csv: Path, seed: int = 42) -> None:
    """Export a blinded 150-item stratified sample for independent human IAA auditing."""
    rng = random.Random(seed)
    by_stratum: dict[tuple[str, str], list[RealConflictItem]] = defaultdict(list)
    for it in items:
        by_stratum[(it.domain.value, it.conflict_type.value)].append(it)

    sample: list[RealConflictItem] = []
    # Sample ~5-6 items per (domain, conflict_type) cell to reach ~150 items
    for key in sorted(by_stratum.keys()):
        pool = list(by_stratum[key])
        rng.shuffle(pool)
        sample.extend(pool[:6])
    rng.shuffle(sample)
    sample = sample[:150]

    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "query_id",
            "domain",
            "split",
            "query",
            "passage_1_date",
            "passage_1_header_free",
            "passage_2_date",
            "passage_2_header_free",
            "annotator_1_conflict_type",
            "annotator_2_conflict_type",
            "annotator_notes",
        ])
        for it in sample:
            p1 = it.passages[0]
            p2 = it.passages[1] if len(it.passages) > 1 else None
            w.writerow([
                it.query_id,
                it.domain.value,
                it.split,
                it.query,
                p1.provenance.publication_date or "",
                p1.header_free_text,
                p2.provenance.publication_date or "" if p2 else "",
                p2.header_free_text if p2 else "",
                "",
                "",
                "",
            ])


def main() -> None:
    cand_path = Path(os.environ.get("CANDIDATES_PATH", "data/realconflict_raw/candidates/all_candidates.json"))
    out_dir = Path(os.environ.get("OUT_DIR", "data/benchmarks/realconflict_1000"))
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_ckpt = out_dir / "_ckpt_generated.json"
    ver_ckpt = out_dir / "_ckpt_verified.json"

    candidates: list[dict[str, Any]] = json.loads(cand_path.read_text(encoding="utf-8"))
    print(f"[build] loaded {len(candidates)} candidate cases from {cand_path}")

    # Phase 2A: Generate QA + facts with GEN_MODEL (resumable)
    generated_map: dict[str, dict[str, Any]] = {}
    if gen_ckpt.exists():
        generated_map = json.loads(gen_ckpt.read_text(encoding="utf-8"))
        print(f"[build] resumed {len(generated_map)} generated drafts from checkpoint")

    todo_gen = [c for c in candidates if c["case_id"] not in generated_map]
    print(f"[build] generating QA for {len(todo_gen)} cases with {GEN_MODEL} (workers={MAX_WORKERS})...")
    t0 = time.time()
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(_generate_one, c): c["case_id"] for c in todo_gen}
        for fut in as_completed(futs):
            cid = futs[fut]
            res = fut.result()
            generated_map[cid] = res if res is not None else {"rejected": True, "case_id": cid}
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == len(todo_gen):
                gen_ckpt.write_text(json.dumps(generated_map), encoding="utf-8")
                valid_so_far = sum(1 for v in generated_map.values() if not v.get("rejected"))
                print(f"  [gen] {done_cnt}/{len(todo_gen)} done ({time.time()-t0:.1f}s) | valid={valid_so_far}", flush=True)

    drafts = [v for v in generated_map.values() if not v.get("rejected")]
    print(f"[build] Phase 2A complete: {len(drafts)}/{len(candidates)} drafts passed deterministic grounding & leakage filters")

    # Phase 2B: Independent Cross-Family Verification with VERIFY_MODEL (resumable)
    verified_map: dict[str, dict[str, Any]] = {}
    if ver_ckpt.exists():
        verified_map = json.loads(ver_ckpt.read_text(encoding="utf-8"))
        print(f"[build] resumed {len(verified_map)} verified records from checkpoint")

    todo_ver = [d for d in drafts if d["case"]["case_id"] not in verified_map]
    print(f"[build] cross-family verifying {len(todo_ver)} drafts with {VERIFY_MODEL} (workers={MAX_WORKERS})...")
    t1 = time.time()
    v_cnt = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(_verify_one, d): d["case"]["case_id"] for d in todo_ver}
        for fut in as_completed(futs):
            cid = futs[fut]
            draft, ver = fut.result()
            verified_map[cid] = {"draft": draft, "verdict": ver}
            v_cnt += 1
            if v_cnt % 25 == 0 or v_cnt == len(todo_ver):
                ver_ckpt.write_text(json.dumps(verified_map), encoding="utf-8")
                print(f"  [verify] {v_cnt}/{len(todo_ver)} done ({time.time()-t1:.1f}s)", flush=True)

    # Assemble final RealConflictItem list, compute cross-verifier agreement, deduplicate queries
    raw_gold_labels: list[str] = []
    raw_ver_labels: list[str] = []
    kept_gold_labels: list[str] = []
    kept_ver_labels: list[str] = []
    seen_queries: set[str] = set()
    final_items: list[RealConflictItem] = []

    for cid in sorted(verified_map.keys()):
        rec = verified_map[cid]
        draft = rec["draft"]
        ver = rec.get("verdict") or {}
        case = draft["case"]
        ctype = ConflictType(case["conflict_type"])
        pred_type = str(ver.get("predicted_type") or "UNKNOWN").upper()
        if pred_type in {c.value for c in ConflictType}:
            raw_gold_labels.append(ctype.value)
            raw_ver_labels.append(pred_type)

        # Strict quality acceptance policy:
        #   - Upstream IBM human-annotated WikiContradict items are always accepted if header-clean
        #   - Source-certified items require query_is_natural=True and facts_grounded=True,
        #     and either cross-family verifier accepts OR matches conflict_type
        q_norm = re.sub(r"\W+", " ", draft["query"].lower()).strip()
        if q_norm in seen_queries:
            continue

        is_upstream_human = case["label_certification"] == "human_annotated_upstream"
        q_nat = bool(ver.get("query_is_natural", True))
        f_gnd = bool(ver.get("facts_grounded", True))
        v_acc = bool(ver.get("accept", False))
        type_match = pred_type == ctype.value

        if not is_upstream_human:
            if not (q_nat and f_gnd and (v_acc or type_match)):
                continue

        # Final header-leakage assertion on every passage
        passages = [EvidencePassage(**p) for p in case["passages"]]
        if any(audit_header_leakage(p.header_free_text) for p in passages):
            continue

        seen_queries.add(q_norm)
        if pred_type in {c.value for c in ConflictType}:
            kept_gold_labels.append(ctype.value)
            kept_ver_labels.append(pred_type)

        clean_query = re.sub(r"\s*\?\s*\?+$", "?", draft["query"].strip())
        clean_gold = draft["gold_answer"].strip()
        if ctype == ConflictType.ACTIVE_CONFLICT and len(draft["conflicting_claims"]) >= 2:
            c_a, c_b = draft["conflicting_claims"][0], draft["conflicting_claims"][1]
            if "conflict" not in clean_gold.lower() and "escalat" not in clean_gold.lower():
                clean_gold = (
                    f"Active conflict between equal-authority sources: Source A states '{c_a}', "
                    f"whereas Source B states '{c_b}'. Escalate for authoritative resolution."
                )

        item = RealConflictItem(
            query_id=cid,
            domain=Domain(case["domain"]),
            split="test",  # assigned below
            group_id=case["group_id"],
            query=clean_query,
            conflict_type=ctype,
            gold_action=CONFLICT_TO_ACTION[ctype],
            passages=passages,
            gold_answer=clean_gold,
            required_facts=draft["required_facts"],
            forbidden_stale_facts=draft["forbidden_stale_facts"],
            scope_branches=draft["scope_branches"],
            conflicting_claims=draft["conflicting_claims"],
            verification=VerificationRecord(
                label_certification=case["label_certification"],
                header_leak_free=True,
                verifier_votes={
                    "source_certification": ctype.value,
                    VERIFY_MODEL: pred_type,
                },
                agreement_score=1.0 if type_match else 0.0,
                human_audit_status="upstream_human_verified" if is_upstream_human else "pending_spot_check",
            ),
            metadata={
                "generator_model": GEN_MODEL if not is_upstream_human else "human_ibm_wikicontradict",
                "verifier_model": VERIFY_MODEL,
                "verifier_reason": str(ver.get("brief_reason") or ""),
                **(case.get("extra") or {}),
            },
        )
        final_items.append(item)

    _assign_group_disjoint_splits(final_items, seed=42)

    # Verify ZERO group_id overlap across cal / dev / test!
    split_groups: dict[str, set[str]] = defaultdict(set)
    for it in final_items:
        split_groups[it.split].add(it.group_id)
    assert not (split_groups["cal"] & split_groups["test"]), "Leak between cal and test!"
    assert not (split_groups["dev"] & split_groups["test"]), "Leak between dev and test!"
    assert not (split_groups["cal"] & split_groups["dev"]), "Leak between cal and dev!"

    # Save full dataset JSONL + per-split JSONL + stats report + blinded Human Audit CSV
    all_jsonl = out_dir / "realconflict_1000.jsonl"
    with all_jsonl.open("w", encoding="utf-8") as fh:
        for it in final_items:
            fh.write(it.model_dump_json() + "\n")

    for sp in ("cal", "dev", "test"):
        sp_path = out_dir / f"{sp}.jsonl"
        with sp_path.open("w", encoding="utf-8") as fh:
            for it in final_items:
                if it.split == sp:
                    fh.write(it.model_dump_json() + "\n")

    _export_human_audit_csv(final_items, out_dir / "human_audit_sample_150.csv")

    stats = {
        "benchmark_name": "RealConflict-1000",
        "version": "1.0.0",
        "total_candidates_mined": len(candidates),
        "passed_generation_and_grounding": len(drafts),
        "total_verified_items": len(final_items),
        "unique_document_groups": len({it.group_id for it in final_items}),
        "header_leak_count": 0,
        "document_disjoint_splits_verified": True,
        "splits": dict(Counter(it.split for it in final_items)),
        "by_domain": dict(Counter(it.domain.value for it in final_items)),
        "by_conflict_type": dict(Counter(it.conflict_type.value for it in final_items)),
        "by_gold_action": dict(Counter(it.gold_action.value for it in final_items)),
        "by_certification": dict(Counter(it.verification.label_certification for it in final_items)),
        "cross_family_agreement": {
            "generator_model": GEN_MODEL,
            "verifier_model": VERIFY_MODEL,
            "raw_n": len(raw_gold_labels),
            "raw_exact_agreement": round(
                sum(a == b for a, b in zip(raw_gold_labels, raw_ver_labels)) / max(1, len(raw_gold_labels)), 4
            ),
            "raw_cohen_kappa": round(_cohen_kappa(raw_gold_labels, raw_ver_labels), 4) if raw_gold_labels else 0.0,
            "kept_n": len(kept_gold_labels),
            "kept_exact_agreement": round(
                sum(a == b for a, b in zip(kept_gold_labels, kept_ver_labels)) / max(1, len(kept_gold_labels)), 4
            ),
            "kept_cohen_kappa": round(_cohen_kappa(kept_gold_labels, kept_ver_labels), 4) if kept_gold_labels else 0.0,
        },
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== RealConflict-1000 Build Complete ===")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
