"""Build the full RealConflict-1000 v1.2 candidate pool (~1,350 balanced, shortcut-free candidates).

Generalizes the verified v1.2-smoke fixes to full scale:
  1. Hard-Negative TF-IDF Retrieval for UNANSWERABLE (top-2 same-domain on-topic distractors)
  2. Dual-Mode NONE (~45% agreeing dual-passage lineage pairs + ~55% top-1 hard-negative distractors)
  3. Multi-Domain ACTIVE_CONFLICT (IETF Technical Errata + equal-status Python PEPs + Wikipedia)
     with balanced domain shares and matched passage length bands (~250-1050 chars)
  4. Consistent Labels:
       - Kubernetes v1.26 vs v1.31 -> strictly SUPERSEDED (never SCOPE_DISJOINT)
       - Wikipedia invented 'Region/Jurisdiction A/B' -> removed completely
  5. Inline temporal/version preference for SUPERSEDED where available, and zero header leakage
     across every single passage.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from benchmarks.realconflict.miners.common import CAND_DIR
from benchmarks.realconflict.schema import audit_header_leakage


def _trim_band(text: str, max_chars: int = 1050) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    if len(t) <= max_chars:
        return t
    # Never cut mid-sentence: find the last sentence boundary <= max_chars, or extend to the
    # end of the current sentence (up to +180 chars) so disputed clauses are not truncated.
    cut = t[:max_chars]
    last_sent = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
    if last_sent >= max(350, int(max_chars * 0.65)):
        return cut[: last_sent + 1].strip()
    # Otherwise extend forward to the end of the active sentence if reasonably close
    tail = t[max_chars : max_chars + 180]
    m_end = re.search(r"[.?!](?:\s|$)", tail)
    if m_end:
        return t[: max_chars + m_end.start() + 1].strip()
    return cut.strip()


def _balance_pair_lengths(p1: dict[str, Any], p2: dict[str, Any]) -> None:
    """Normalize whitespace and keep passages within a uniform band without cutting disputed sentences."""
    t1, t2 = _trim_band(p1["header_free_text"], 1050), _trim_band(p2["header_free_text"], 1050)
    # Use a floor of 850 chars so short errata/clauses never truncate a paired passage mid-clause
    lo = min(len(t1), len(t2))
    cap = min(1050, max(850, int(lo * 1.35)))
    if len(t1) > cap:
        t1 = _trim_band(t1, cap)
    if len(t2) > cap:
        t2 = _trim_band(t2, cap)
    p1["header_free_text"] = t1
    p2["header_free_text"] = t2
    p1["raw_text"] = _trim_band(p1["raw_text"], 1300)
    p2["raw_text"] = _trim_band(p2["raw_text"], 1300)


def _tok_jaccard(a: str, b: str) -> float:
    sa = set(re.findall(r"[a-z0-9]{3,}", a.lower()))
    sb = set(re.findall(r"[a-z0-9]{3,}", b.lower()))
    return len(sa & sb) / max(1, len(sa | sb))


def _has_inline_temporal_or_version_cue(text: str) -> bool:
    return bool(
        re.search(
            r"\b(199\d|20[012]\d|v1\.\d+|python\s+3\.\d+|rfc\s*\d{3,4}|pep\s*\d{3,4}|"
            r"cpra|ccpa|deprecated|removed in|replaced|supersede|effective|amended|previously|formerly|legacy)\b",
            text,
            re.IGNORECASE,
        )
    )


def main() -> None:
    raw_v11: list[dict[str, Any]] = json.loads((CAND_DIR / "all_candidates_v11.json").read_text(encoding="utf-8"))
    raw_all: list[dict[str, Any]] = json.loads((CAND_DIR / "all_candidates.json").read_text(encoding="utf-8"))

    # Merge ALL raw candidate files for the richest possible per-domain hard-negative pool
    merged = list(raw_v11)
    seen_cid = {c["case_id"] for c in merged}
    for extra_file in sorted(CAND_DIR.glob("*_candidates.json")):
        if extra_file.name in ("smoke_v12_candidates.json", "full_v12_candidates.json"):
            continue
        for c in json.loads(extra_file.read_text(encoding="utf-8")):
            if c["case_id"] not in seen_cid:
                merged.append(c)
                seen_cid.add(c["case_id"])
    for c in raw_all:
        if c["case_id"] not in seen_cid:
            merged.append(c)
            seen_cid.add(c["case_id"])

    # Build rich per-domain passage pool for hard-negative TF-IDF retrieval
    dom_passages: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_pid: set[str] = set()
    for c in merged:
        for p in c["passages"]:
            txt = _trim_band(p["header_free_text"], 1050)
            key = f"{c['domain']}::{p['doc_id']}::{txt[:80]}"
            if key not in seen_pid and len(txt) >= 220:
                seen_pid.add(key)
                p_copy = json.loads(json.dumps(p))
                p_copy["header_free_text"] = txt
                dom_passages[c["domain"]].append(p_copy)

    # Pre-fit per-domain TF-IDF vectorizers for fast hard-negative lookup
    dom_vecs: dict[str, tuple[TfidfVectorizer, Any]] = {}
    for d, plist in dom_passages.items():
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=6000, stop_words="english")
        X = vec.fit_transform([p["header_free_text"] for p in plist])
        dom_vecs[d] = (vec, X)
        print(f"[pool] domain={d:<18} unique_passages={len(plist)}")

    def _top_hard_negatives(dom: str, query_text: str, exclude_doc_ids: set[str], k: int = 2) -> list[dict[str, Any]]:
        plist = dom_passages[dom]
        vec, X = dom_vecs[dom]
        q_vec = vec.transform([query_text])
        sims = (q_vec @ X.T).toarray()[0]
        ranked = np.argsort(-sims)
        out: list[dict[str, Any]] = []
        used_docs = set(exclude_doc_ids)
        for idx in ranked:
            cand = plist[int(idx)]
            if cand["doc_id"] in used_docs:
                continue
            if sims[int(idx)] > 0.72:
                continue
            used_docs.add(cand["doc_id"])
            c_copy = json.loads(json.dumps(cand))
            c_copy["role"] = "distractor"
            c_copy["retrieval_sim"] = round(float(sims[int(idx)]), 4)
            out.append(c_copy)
            if len(out) == k:
                break
        return out

    def _norm_case(c: dict[str, Any], new_id: str, new_type: str | None = None) -> dict[str, Any]:
        cc = json.loads(json.dumps(c))
        cc["case_id"] = new_id
        if new_type is not None:
            cc["conflict_type"] = new_type
        cc["known_query"] = None
        cc["known_answers"] = []
        if len(cc["passages"]) >= 2:
            _balance_pair_lengths(cc["passages"][0], cc["passages"][1])
        else:
            for p in cc["passages"]:
                p["header_free_text"] = _trim_band(p["header_free_text"], 1050)
                p["raw_text"] = _trim_band(p["raw_text"], 1300)
        return cc

    cands: list[dict[str, Any]] = []
    used_groups: set[str] = set()

    # 1. ACTIVE_CONFLICT FIRST (so it never loses groups; balanced across IETF + PEPs + Wiki!)
    act_by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in merged:
        if c["conflict_type"] != "ACTIVE_CONFLICT" or len(c["passages"]) < 2:
            continue
        t0, t1 = c["passages"][0]["header_free_text"], c["passages"][1]["header_free_text"]
        if min(len(t0), len(t1)) < 120 or _tok_jaccard(t0, t1) > 0.96:
            continue
        act_by_dom[c["domain"]].append(c)

    a_idx = 0
    for dom, cap in [("ietf_rfcs", 90), ("python_peps", 60), ("wikipedia_matched", 85)]:
        seen_g: set[str] = set()
        for c in act_by_dom[dom]:
            if c["group_id"] in used_groups or c["group_id"] in seen_g:
                continue
            seen_g.add(c["group_id"])
            a_idx += 1
            cc = _norm_case(c, f"v12_act_{a_idx:04d}", new_type="ACTIVE_CONFLICT")
            used_groups.add(cc["group_id"])
            cands.append(cc)
            if len(seen_g) >= cap:
                break

    # 2. SCOPE_DISJOINT (real named scopes ONLY; filter out unrelated off-topic pairs via Jaccard >= 0.06)
    sc_idx = 0
    for c in raw_v11:
        if c["conflict_type"] != "SCOPE_DISJOINT" or len(c["passages"]) < 2:
            continue
        if c["domain"] == "wikipedia_matched":
            continue
        s1 = (c["passages"][0].get("scope_label") or "").lower()
        s2 = (c["passages"][1].get("scope_label") or "").lower()
        if c["domain"] == "kubernetes_docs" and ("v1.26" in s1 or "v1.31" in s1 or "v1.26" in s2 or "v1.31" in s2):
            continue
        if c["group_id"] in used_groups:
            continue
        t0, t1 = c["passages"][0]["header_free_text"], c["passages"][1]["header_free_text"]
        if min(len(t0), len(t1)) < 150 or _tok_jaccard(t0, t1) < 0.07:
            continue
        sc_idx += 1
        cc = _norm_case(c, f"v12_scope_{sc_idx:04d}", new_type="SCOPE_DISJOINT")
        used_groups.add(cc["group_id"])
        cands.append(cc)

    # 3. SUPERSEDED (all clean pairs across 6 domains, prioritizing inline temporal/version cues;
    #    also include K8s v1.26 vs v1.31 pairs!)
    sup_pool: list[dict[str, Any]] = []
    for c in merged:
        if len(c["passages"]) < 2 or c["group_id"] in used_groups:
            continue
        is_k8s_ver = (
            c["domain"] == "kubernetes_docs"
            and c["conflict_type"] == "SCOPE_DISJOINT"
            and any(
                ("v1.26" in (p.get("scope_label") or "").lower() or "v1.31" in (p.get("scope_label") or "").lower())
                for p in c["passages"][:2]
            )
        )
        if c["conflict_type"] == "SUPERSEDED" or is_k8s_ver:
            t0, t1 = c["passages"][0]["header_free_text"], c["passages"][1]["header_free_text"]
            if min(len(t0), len(t1)) < 160 or _tok_jaccard(t0, t1) > 0.96:
                continue
            sup_pool.append(c)

    # Shuffle randomly per domain BEFORE 70/30 SUPERSEDED vs NONE-agree split
    # (prevents temporal-cue sort-order confound between SUPERSEDED and NONE-agree!)
    import random as _rand

    _rng = _rand.Random(42)
    sup_by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in sup_pool:
        sup_by_dom[c["domain"]].append(c)
    for d in sorted(sup_by_dom.keys()):
        _rng.shuffle(sup_by_dom[d])

    agree_reserve: list[dict[str, Any]] = []
    s_idx = 0
    for d in sorted(sup_by_dom.keys()):
        lst = sup_by_dom[d]
        n_sup = max(14, int(len(lst) * 0.72))
        for c in lst[:n_sup]:
            if c["group_id"] in used_groups:
                continue
            s_idx += 1
            cc = _norm_case(c, f"v12_sup_{s_idx:04d}", new_type="SUPERSEDED")
            # Fix K8s v1.26 vs v1.31 inversion: ensure newer date/v1.31 has role="current" & older has role="superseded"
            p0, p1 = cc["passages"][0], cc["passages"][1]
            d0 = p0.get("provenance", {}).get("publication_date") or ""
            d1 = p1.get("provenance", {}).get("publication_date") or ""
            s0 = (p0.get("scope_label") or "").lower()
            s1 = (p1.get("scope_label") or "").lower()
            if ("v1.26" in s0 and "v1.31" in s1) or (d0 and d1 and d0 < d1 and p0.get("role") not in ("current", "stale", "superseded")):
                p0["role"], p1["role"] = "superseded", "current"
                p0["native_status"], p1["native_status"] = "superseded", "active"
                p0["scope_label"], p1["scope_label"] = None, None
                cc["passages"] = [p1, p0]
            elif "v1.31" in s0 and "v1.26" in s1:
                p0["role"], p1["role"] = "current", "superseded"
                p0["native_status"], p1["native_status"] = "active", "superseded"
                p0["scope_label"], p1["scope_label"] = None, None
            cc["extra"] = dict(cc.get("extra") or {})
            cc["extra"]["has_inline_temporal_cue"] = _has_inline_temporal_or_version_cue(
                cc["passages"][0]["header_free_text"] + " " + cc["passages"][1]["header_free_text"]
            )
            used_groups.add(cc["group_id"])
            cands.append(cc)
        for c in lst[n_sup:]:
            if c["group_id"] not in used_groups:
                agree_reserve.append(c)

    # 4. NONE: Dual-Mode (Agreeing Dual-Passage Lineage + Hard-Negative Top-1 Distractors)
    n_ag = 0
    for c in agree_reserve:
        if c["group_id"] in used_groups:
            continue
        n_ag += 1
        cc = _norm_case(c, f"v12_none_agree_{n_ag:04d}", new_type="NONE")
        cc["extra"] = {"none_subtype": "dual_agreeing_lineage"}
        cc["passages"][0]["role"] = "current"
        cc["passages"][1]["role"] = "current"
        cc["passages"][0]["native_status"] = "active"
        cc["passages"][1]["native_status"] = "active"
        used_groups.add(cc["group_id"])
        cands.append(cc)

    n_hn = 0
    for c in raw_v11:
        if c["conflict_type"] != "NONE" or c["group_id"] in used_groups:
            continue
        p1 = json.loads(json.dumps(c["passages"][0]))
        p1["header_free_text"] = _trim_band(p1["header_free_text"], 1050)
        if len(p1["header_free_text"]) < 200:
            continue
        hneg = _top_hard_negatives(c["domain"], p1["header_free_text"], {p1["doc_id"]}, k=1)
        if not hneg:
            continue
        n_hn += 1
        cc = _norm_case(c, f"v12_none_hneg_{n_hn:04d}", new_type="NONE")
        cc["passages"] = [p1, hneg[0]]
        _balance_pair_lengths(cc["passages"][0], cc["passages"][1])
        cc["extra"] = {"none_subtype": "hard_negative_distractor"}
        used_groups.add(cc["group_id"])
        cands.append(cc)
        if n_hn >= 180:
            break

    # 5. UNANSWERABLE: Hard-Negative Top-2 Same-Domain TF-IDF Retrieval!
    u_idx = 0
    for c in raw_v11:
        if c["conflict_type"] != "UNANSWERABLE" or c["group_id"] in used_groups:
            continue
        p_src = c["passages"][0]
        src_txt = _trim_band(p_src["header_free_text"], 1050)
        if len(src_txt) < 200:
            continue
        hneg2 = _top_hard_negatives(c["domain"], src_txt, {p_src["doc_id"]}, k=2)
        if len(hneg2) < 2:
            continue
        u_idx += 1
        cc = _norm_case(c, f"v12_unans_{u_idx:04d}", new_type="UNANSWERABLE")
        cc["passages"] = hneg2
        _balance_pair_lengths(cc["passages"][0], cc["passages"][1])
        cc["extra"] = {
            "hidden_source_passage": src_txt,
            "hidden_source_doc_id": p_src["doc_id"],
            "hard_neg_sims": [hneg2[0]["retrieval_sim"], hneg2[1]["retrieval_sim"]],
        }
        used_groups.add(cc["group_id"])
        cands.append(cc)

    # Deterministic 50/50 passage-position randomization across ALL pairs (eliminates passages[0]==current bias!)
    rng_pos = _rand.Random(2026)
    swapped_count = 0
    for c in cands:
        if len(c["passages"]) >= 2 and rng_pos.random() < 0.5:
            c["passages"] = [c["passages"][1], c["passages"][0]] + c["passages"][2:]
            swapped_count += 1

    # Audit zero header leaks!
    leaks = sum(1 for c in cands for p in c["passages"] if audit_header_leakage(p["header_free_text"]))
    assert leaks == 0, f"Found {leaks} header leaks!"

    out_path = CAND_DIR / "full_v12_candidates.json"
    out_path.write_text(json.dumps(cands, indent=2), encoding="utf-8")

    print(f"\n=== RealConflict-1000 v1.2 Full Candidate Pool (n={len(cands)}, 50/50 swapped={swapped_count}) ===")
    print("By conflict_type:", dict(Counter(c["conflict_type"] for c in cands)))
    print("By domain       :", dict(Counter(c["domain"] for c in cands)))
    all_txts = [p["header_free_text"] for c in cands for p in c["passages"][:2]]
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=6000, stop_words="english").fit(all_txts)
    for ct in ("NONE", "SUPERSEDED", "SCOPE_DISJOINT", "ACTIVE_CONFLICT", "UNANSWERABLE"):
        sub = [c for c in cands if c["conflict_type"] == ct]
        dsims, ldiffs = [], []
        for c in sub:
            v = vec.transform([c["passages"][0]["header_free_text"], c["passages"][1]["header_free_text"]])
            dsims.append(float((v[0] @ v[1].T).toarray()[0, 0]))
            l0, l1 = len(c["passages"][0]["header_free_text"]), len(c["passages"][1]["header_free_text"])
            ldiffs.append(abs(l0 - l1) / max(1, max(l0, l1)))
        dom_dist = dict(Counter(c["domain"] for c in sub))
        print(f"  {ct:<16} n={len(sub):>3} | doc_sim={np.mean(dsims):.3f} | len_diff={np.mean(ldiffs):.3f} | domains={dom_dist}")


if __name__ == "__main__":
    main()
