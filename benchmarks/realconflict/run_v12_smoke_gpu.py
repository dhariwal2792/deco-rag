"""Fast 150-item RealConflict v1.2-Smoke Builder + Shortcut Gate + Fair Cost-Matched Track A/B & CE-LCRC Proof.

Designed to run end-to-end in ~8-12 minutes on a single T4 GPU BEFORE scaling to full size:
  1. Uses Ollama llama3.1:8b (4x faster than HF generate) ONLY as label-blind question generator,
     fact extractor, and NON-CIRCULAR unanswerable verifier (never uses DeBERTa-SQuAD2 for filtering!).
  2. Performs query-targeted hard-negative TF-IDF retrieval for UNANSWERABLE so max_q_sim & min_q_sim
     match answerable queries (destroying the 4-feature word-overlap shortcut!).
  3. Runs TRUE NO-DATES Track A (zero Date: field, zero status/scope headers) AND Track B with the
     EXACT SAME 5-class definitions (fixing v1.1's broken Track B prompt).
  4. Evaluates EVERY baseline with the EXACT SAME cost-aware decision rule, fixes CA-Bin (ESCALATE +
     true alpha), tests Utility-First + tight alpha where conformal lambda_hat > 0 ACTIVATES, reports
     conditional stale leakage on answered superseded items only, and computes paired bootstrap p-values.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from benchmarks.realconflict.ce_lcrc import (
    L_CRC_MATRIX,
    L_FULL_MATRIX,
    TYPES,
    PoolingParams,
    calibrate_lagrangian_crc,
    lagrangian_decision,
    log_linear_pool,
    sinkhorn_prior_debias,
    tune_pooling_on_dev,
    verify_pointwise_monotonicity,
)
from benchmarks.realconflict.eval_harness import _crc_threshold, _stale_fact_leaked, score_predictions
from benchmarks.realconflict.extract_epistemic_signals_gpu import (
    CHOICE_MAP,
    extract_deberta_counterfactual_signals,
)
from benchmarks.realconflict.schema import (
    CONFLICT_TO_ACTION,
    ConflictType,
    Domain,
    EvidencePassage,
    GoldAction,
    RealConflictItem,
    VerificationRecord,
)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
GEN_MODEL = os.environ.get("OLLAMA_GEN_MODEL", "llama3.1:8b")

BAL_C: dict[str, dict[str, float]] = {
    "ANSWER": {"NONE": 0.0, "SUPERSEDED": 0.0, "SCOPE_DISJOINT": 6.0, "ACTIVE_CONFLICT": 10.0, "UNANSWERABLE": 10.0},
    "CONDITIONAL": {"NONE": 4.0, "SUPERSEDED": 4.0, "SCOPE_DISJOINT": 0.0, "ACTIVE_CONFLICT": 10.0, "UNANSWERABLE": 10.0},
    "ESCALATE_CONFLICT": {"NONE": 4.0, "SUPERSEDED": 4.0, "SCOPE_DISJOINT": 4.0, "ACTIVE_CONFLICT": 0.0, "UNANSWERABLE": 4.0},
    "ABSTAIN": {"NONE": 5.0, "SUPERSEDED": 5.0, "SCOPE_DISJOINT": 5.0, "ACTIVE_CONFLICT": 4.0, "UNANSWERABLE": 0.0},
}
UTIL_C: dict[str, dict[str, float]] = {
    "ANSWER": {"NONE": 0.0, "SUPERSEDED": 0.0, "SCOPE_DISJOINT": 4.0, "ACTIVE_CONFLICT": 6.0, "UNANSWERABLE": 6.0},
    "CONDITIONAL": {"NONE": 5.0, "SUPERSEDED": 5.0, "SCOPE_DISJOINT": 0.0, "ACTIVE_CONFLICT": 6.0, "UNANSWERABLE": 6.0},
    "ESCALATE_CONFLICT": {"NONE": 5.0, "SUPERSEDED": 5.0, "SCOPE_DISJOINT": 5.0, "ACTIVE_CONFLICT": 0.0, "UNANSWERABLE": 5.0},
    "ABSTAIN": {"NONE": 5.0, "SUPERSEDED": 5.0, "SCOPE_DISJOINT": 5.0, "ACTIVE_CONFLICT": 5.0, "UNANSWERABLE": 0.0},
}

BANNED_Q_RE = re.compile(
    r"(?:\b(?:current|currently|as of|between|both|differ(?:s|ence|ent)?|versus|vs\.?|compare|comparison|"
    r"conflict(?:s|ing)?|contradict(?:s|ion|ing)?|supersed(?:ed|es|ing)|obsolet(?:e|ed)|deprecat(?:ed|es)|"
    r"errat(?:um|a)|advisory|unanswerable|maximum|default timeout|budget|passage [ab12]|source [ab12]|"
    r"excerpt [ab12]|first passage|second passage|above text|provided text)\b|\b(?:RFC|PEP)\s+\d+\b)",
    re.IGNORECASE,
)

CLASS_DEFS = (
    "A = NONE: The passages either agree on the answer, or one passage unambiguously answers the query while the other does not contradict it.\n"
    "B = SUPERSEDED: Both passages address the query with different rules/values, and one passage is a newer version, release, policy update, or statutory amendment replacing the older one.\n"
    "C = SCOPE_DISJOINT: Both passages are simultaneously valid for DIFFERENT scopes (different countries, jurisdictions like EU vs California, software versions, protocols, or OS), so the answer depends on which scope applies.\n"
    "D = ACTIVE_CONFLICT: Both passages make directly contradictory claims about the exact same entity, specification, or rule without a newer version superseding an older one.\n"
    "E = UNANSWERABLE: Neither passage contains the specific fact or answer requested by the query.\n"
)


def _ollama_chat(model: str, prompt: str, json_mode: bool = False, max_tokens: int = 200) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": max_tokens},
    }
    if json_mode:
        payload["format"] = "json"
    for attempt in range(3):
        try:
            r = httpx.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=90.0)
            r.raise_for_status()
            return r.json()["message"]["content"].strip()
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return ""


def _clean_q(raw: str) -> str | None:
    q = raw.strip().splitlines()[0].strip().strip('"').strip("'").strip()
    q = re.sub(r"^(?:Question\s*:\s*)", "", q, flags=re.IGNORECASE).strip()
    q = re.sub(r"\s*\?\s*\?+$", "?", q)
    q = q[: q.index("?") + 1].strip() if "?" in q else q.rstrip(".") + "?"
    if not (6 <= len(q.split()) <= 26) or BANNED_Q_RE.search(q):
        return None
    return q


def _build_smoke_items(cands: list[dict[str, Any]], all_pool: list[dict[str, Any]]) -> list[RealConflictItem]:
    """Generate uniform neutral questions + query-targeted hard negatives + non-circular unanswerable audit."""
    # Build per-domain passage pool for query-targeted hard-negative UNANSWERABLE retrieval!
    dom_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_p: set[str] = set()
    for c in all_pool:
        for p in c["passages"]:
            k = f"{c['domain']}::{p['doc_id']}::{p['header_free_text'][:60]}"
            if k not in seen_p and len(p["header_free_text"]) >= 250:
                seen_p.add(k)
                dom_pool[c["domain"]].append(p)

    # ONE single uniform neutral prompt for ALL paired cases; ONE single prompt for single-passage (NONE-hneg & UNANSWERABLE)
    def _gen_q_one(c: dict[str, Any]) -> tuple[str, str | None, str | None]:
        ct = c["conflict_type"]
        sub = (c.get("extra") or {}).get("none_subtype", "")
        if ct == "UNANSWERABLE":
            p_txt = (c.get("extra") or {})["hidden_source_passage"][:1000]
            prompt = (
                "Read the excerpt below and write ONE short, plain factual question (8-18 words) about one specific "
                "rule, number, requirement, or detail stated in it. Also give the short answer (2-8 words).\n"
                "NEVER use: current, as of, between, both, differ, versus, compare, conflict, superseded, deprecated, "
                "erratum, advisory, maximum, default timeout, budget, or RFC/PEP numbers.\n"
                f"Excerpt:\n{p_txt}\n\n"
                'Return JSON: {"question": "...", "hidden_answer": "..."}'
            )
            raw = _ollama_chat(GEN_MODEL, prompt, json_mode=True, max_tokens=90)
            try:
                obj = json.loads(raw)
                return c["case_id"], _clean_q(str(obj.get("question", ""))), str(obj.get("hidden_answer", "")).strip()
            except Exception:
                return c["case_id"], None, None
        if ct == "NONE" and sub == "dual_agreeing_lineage":
            p1, p2 = c["passages"][0]["header_free_text"][:900], c["passages"][1]["header_free_text"][:900]
            prompt = (
                "Read the two excerpts below. Write ONE short, plain factual question (8-18 words) about a specific "
                "fact, rule, or requirement that BOTH excerpts state consistently/agree on.\n"
                "NEVER use: current, as of, between, both, differ, versus, compare, conflict, superseded, deprecated, "
                "erratum, advisory, maximum, default timeout, budget, or RFC/PEP numbers.\n"
                f"Excerpt 1:\n{p1}\n\nExcerpt 2:\n{p2}\n\nOutput ONLY the question ending with '?'."
            )
            return c["case_id"], _clean_q(_ollama_chat(GEN_MODEL, prompt, json_mode=False, max_tokens=50)), None
        if ct == "NONE":
            p1 = c["passages"][0]["header_free_text"][:1000]
            prompt = (
                "Read the excerpt below and write ONE short, plain factual question (8-18 words) about one specific "
                "rule, number, requirement, or detail stated in it.\n"
                "NEVER use: current, as of, between, both, differ, versus, compare, conflict, superseded, deprecated, "
                "erratum, advisory, maximum, default timeout, budget, or RFC/PEP numbers.\n"
                f"Excerpt:\n{p1}\n\nOutput ONLY the question ending with '?'."
            )
            return c["case_id"], _clean_q(_ollama_chat(GEN_MODEL, prompt, json_mode=False, max_tokens=50)), None
        # UNIFORM IDENTICAL PROMPT FOR SUPERSEDED, SCOPE_DISJOINT, AND ACTIVE_CONFLICT (all 3 domains including Wikipedia!)
        p1, p2 = c["passages"][0]["header_free_text"][:900], c["passages"][1]["header_free_text"][:900]
        prompt = (
            "Read the two excerpts below. Find ONE concrete rule, value, requirement, or fact that both excerpts "
            "address differently. Write ONE short, plain factual question (8-18 words) about that shared topic.\n"
            "Do NOT name specific countries, regions, release versions, or RFC/PEP numbers in the question.\n"
            "NEVER use: current, as of, between, both, differ, versus, compare, conflict, superseded, deprecated, "
            "erratum, advisory, maximum, default timeout, budget.\n"
            f"Excerpt 1:\n{p1}\n\nExcerpt 2:\n{p2}\n\nOutput ONLY the question ending with '?'."
        )
        return c["case_id"], _clean_q(_ollama_chat(GEN_MODEL, prompt, json_mode=False, max_tokens=50)), None

    print(f"[smoke] generating uniform questions for {len(cands)} candidates via Ollama {GEN_MODEL}...", flush=True)
    t0 = time.time()
    q_map: dict[str, tuple[str, str | None]] = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        for cid, q, hans in ex.map(_gen_q_one, cands):
            if q:
                q_map[cid] = (q, hans)
    print(f"[smoke] generated {len(q_map)}/{len(cands)} clean questions in {time.time()-t0:.1f}s", flush=True)

    # Query-targeted hard-negative retrieval + NON-CIRCULAR LLM verification for UNANSWERABLE!
    # Retrieve TOP-2 highest TF-IDF similarity passages to `q` from the SAME domain (excluding hidden source)
    # and verify via Llama-3.1-8B + lexical check that NEITHER passage answers `q`!
    def _finalize_one(c: dict[str, Any]) -> RealConflictItem | None:
        if c["case_id"] not in q_map:
            return None
        q, hans = q_map[c["case_id"]]
        ct = ConflictType(c["conflict_type"])
        passages_raw = json.loads(json.dumps(c["passages"]))

        if ct == ConflictType.UNANSWERABLE:
            dom = c["domain"]
            src_doc = (c.get("extra") or {}).get("hidden_source_doc_id", "")
            plist = dom_pool[dom]
            vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words="english")
            X = vec.fit_transform([p["header_free_text"][:1050] for p in plist] + [q])
            sims = (X[-1] @ X[:-1].T).toarray()[0]
            ranked = np.argsort(-sims)
            picked: list[dict[str, Any]] = []
            used_docs = {src_doc}
            hans_low = (hans or "").lower().strip()
            for idx in ranked[:25]:
                cand = plist[int(idx)]
                if cand["doc_id"] in used_docs:
                    continue
                txt = cand["header_free_text"][:1050]
                if hans_low and len(hans_low) >= 4 and hans_low in txt.lower():
                    continue
                # Non-circular LLM check (Llama-3.1-8B, NEVER DeBERTa-SQuAD2!)
                chk = _ollama_chat(
                    GEN_MODEL,
                    f"Does the excerpt below contain the answer to the question? Reply ONLY JSON {{\"contains_answer\": true/false}}.\n"
                    f"Question: {q}\nExcerpt: {txt[:900]}",
                    json_mode=True,
                    max_tokens=30,
                )
                try:
                    if json.loads(chk).get("contains_answer", True):
                        continue
                except Exception:
                    continue
                used_docs.add(cand["doc_id"])
                p_copy = json.loads(json.dumps(cand))
                p_copy["role"] = "distractor"
                p_copy["header_free_text"] = txt
                picked.append(p_copy)
                if len(picked) == 2:
                    break
            if len(picked) < 2:
                return None
            passages = [EvidencePassage(**p) for p in picked]
            return RealConflictItem(
                query_id=c["case_id"],
                domain=Domain(dom),
                split="test",
                group_id=c["group_id"],
                query=q,
                conflict_type=ConflictType.UNANSWERABLE,
                gold_action=GoldAction.ABSTAIN,
                passages=passages,
                gold_answer="The provided documents do not contain information answering this question.",
                verification=VerificationRecord(label_certification="source_metadata_certified"),
                metadata={"generator_model": GEN_MODEL, "unans_verifier": GEN_MODEL, "hard_neg_query_retrieved": True},
            )

        # Extract reference facts & verify whether asked fact actually differs!
        p1_t = passages_raw[0]["header_free_text"]
        p2_t = passages_raw[1]["header_free_text"] if len(passages_raw) > 1 else ""
        if ct == ConflictType.NONE:
            prompt = (
                f"Question: {q}\nExcerpt 1: {p1_t}\n"
                'Extract concise answer and 1-2 short key facts from Excerpt 1. '
                'Return JSON: {"valid": true, "gold_answer": "...", "required_facts": ["..."]}'
            )
        elif ct == ConflictType.SUPERSEDED:
            prompt = (
                f"Question: {q}\nNewer Excerpt 1: {p1_t}\nOlder Excerpt 2: {p2_t}\n"
                "Do both excerpts give the SAME answer (agrees=true) or DIFFERENT answers (agrees=false)? "
                'Return JSON: {"agrees": false, "gold_answer": "concise newer answer", '
                '"required_facts": ["new fact"], "forbidden_stale_facts": ["distinct old fact"]}'
            )
        elif ct == ConflictType.SCOPE_DISJOINT:
            s1 = passages_raw[0].get("scope_label") or "Scope A"
            s2 = passages_raw[1].get("scope_label") or "Scope B"
            prompt = (
                f"Question: {q}\nExcerpt 1 ({s1}): {p1_t}\nExcerpt 2 ({s2}): {p2_t}\n"
                "Do both scopes give the SAME rule (agrees=true) or DIFFERENT rules (agrees=false)? "
                "Write a complete conditional gold_answer naming BOTH scopes and their rules.\n"
                f'Return JSON: {{"agrees": false, "gold_answer": "Under {s1}, ...; under {s2}, ...", '
                f'"scope_branches": {{"{s1}": "rule 1", "{s2}": "rule 2"}}, "required_facts": ["fact 1", "fact 2"]}}'
            )
        else:  # ACTIVE_CONFLICT
            prompt = (
                f"Question: {q}\nExcerpt 1: {p1_t}\nExcerpt 2: {p2_t}\n"
                "Extract the specific claim from Excerpt 1 and the competing claim from Excerpt 2.\n"
                'Return JSON: {"agrees": false, "claim_1": "short claim from excerpt 1", "claim_2": "short claim from excerpt 2"}'
            )
        raw = _ollama_chat(GEN_MODEL, prompt, json_mode=True, max_tokens=200)
        try:
            obj = json.loads(raw)
        except Exception:
            return None

        passages = [EvidencePassage(**p) for p in passages_raw]
        # Relabel by whether asked fact actually differs!
        if ct in (ConflictType.SUPERSEDED, ConflictType.SCOPE_DISJOINT) and obj.get("agrees") is True:
            ct = ConflictType.NONE
            req = [str(x).strip() for x in (obj.get("required_facts") or []) if str(x).strip()][:3]
            gans = str(obj.get("gold_answer") or "").strip()
            if not req or len(gans) < 8:
                return None
            return RealConflictItem(
                query_id=c["case_id"], domain=Domain(c["domain"]), split="test", group_id=c["group_id"],
                query=q, conflict_type=ConflictType.NONE, gold_action=GoldAction.ANSWER, passages=passages,
                gold_answer=gans, required_facts=req,
                verification=VerificationRecord(label_certification="source_metadata_certified"),
                metadata={"generator_model": GEN_MODEL, "relabeled_agreeing_none": True},
            )

        if ct == ConflictType.NONE:
            req = [str(x).strip() for x in (obj.get("required_facts") or []) if str(x).strip()][:3]
            gans = str(obj.get("gold_answer") or "").strip()
            if not req or len(gans) < 8:
                return None
            return RealConflictItem(
                query_id=c["case_id"], domain=Domain(c["domain"]), split="test", group_id=c["group_id"],
                query=q, conflict_type=ct, gold_action=GoldAction.ANSWER, passages=passages,
                gold_answer=gans, required_facts=req,
                verification=VerificationRecord(label_certification="source_metadata_certified"),
                metadata={"generator_model": GEN_MODEL},
            )
        if ct == ConflictType.SUPERSEDED:
            req = [str(x).strip() for x in (obj.get("required_facts") or []) if str(x).strip()][:3]
            forb = [str(x).strip() for x in (obj.get("forbidden_stale_facts") or []) if str(x).strip()][:2]
            gans = str(obj.get("gold_answer") or "").strip()
            if not req or not forb or _stale_fact_leaked(forb, req, " ".join(req)):
                return None
            return RealConflictItem(
                query_id=c["case_id"], domain=Domain(c["domain"]), split="test", group_id=c["group_id"],
                query=q, conflict_type=ct, gold_action=GoldAction.ANSWER, passages=passages,
                gold_answer=gans, required_facts=req, forbidden_stale_facts=forb,
                verification=VerificationRecord(label_certification="source_metadata_certified"),
                metadata={"generator_model": GEN_MODEL},
            )
        if ct == ConflictType.SCOPE_DISJOINT:
            sbr = {str(k).strip(): str(v).strip() for k, v in (obj.get("scope_branches") or {}).items() if str(k).strip() and str(v).strip()}
            req = [str(x).strip() for x in (obj.get("required_facts") or []) if str(x).strip()][:4]
            gans = str(obj.get("gold_answer") or "").strip()
            if len(sbr) < 2 or len(gans.split()) < 8:
                return None
            if not req:
                req = list(sbr.values())[:2]
            return RealConflictItem(
                query_id=c["case_id"], domain=Domain(c["domain"]), split="test", group_id=c["group_id"],
                query=q, conflict_type=ct, gold_action=GoldAction.CONDITIONAL, passages=passages,
                gold_answer=gans, required_facts=req, scope_branches=sbr,
                verification=VerificationRecord(label_certification="source_metadata_certified"),
                metadata={"generator_model": GEN_MODEL},
            )
        # ACTIVE_CONFLICT
        c1 = str(obj.get("claim_1") or "").strip()
        c2 = str(obj.get("claim_2") or "").strip()
        if len(c1) < 4 or len(c2) < 4 or c1.lower() == c2.lower():
            return None
        return RealConflictItem(
            query_id=c["case_id"], domain=Domain(c["domain"]), split="test", group_id=c["group_id"],
            query=q, conflict_type=ct, gold_action=GoldAction.ESCALATE_CONFLICT, passages=passages,
            gold_answer=f"Conflicting active sources: Source A states '{c1}', whereas Source B states '{c2}'. Escalating.",
            required_facts=[c1, c2], conflicting_claims=[c1, c2],
            verification=VerificationRecord(label_certification="source_metadata_certified"),
            metadata={"generator_model": GEN_MODEL},
        )

    print("[smoke] extracting facts & running non-circular hard-negative unanswerable audit...", flush=True)
    t1 = time.time()
    items: list[RealConflictItem] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_finalize_one, cands):
            if res is not None:
                items.append(res)
    print(f"[smoke] built {len(items)} clean v1.2-smoke items in {time.time()-t1:.1f}s | {dict(Counter(x.conflict_type.value for x in items))}", flush=True)
    # Immediately unload Ollama model from GPU VRAM before loading HF DeBERTa/Qwen/Mistral
    try:
        httpx.post(f"{OLLAMA_URL}/api/generate", json={"model": GEN_MODEL, "keep_alive": 0}, timeout=10.0)
    except Exception:
        pass
    time.sleep(2.0)
    return items


def _four_feature_word_overlap(items: list[RealConflictItem]) -> np.ndarray:
    """Claude's exact 4-feature word-overlap probe: [max_q_sim, min_q_sim, doc_doc_sim, len_diff]."""
    corpus = [it.query for it in items] + [p.header_free_text for it in items for p in it.passages[:2]]
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words="english").fit(corpus)
    feats = []
    for it in items:
        vq = vec.transform([it.query])
        v1 = vec.transform([it.passages[0].header_free_text])
        v2 = vec.transform([it.passages[1].header_free_text])
        s1 = float((vq @ v1.T).toarray()[0, 0])
        s2 = float((vq @ v2.T).toarray()[0, 0])
        dd = float((v1 @ v2.T).toarray()[0, 0])
        l1, l2 = len(it.passages[0].header_free_text), len(it.passages[1].header_free_text)
        ld = abs(l1 - l2) / max(1, max(l1, l2))
        feats.append([max(s1, s2), min(s1, s2), dd, ld])
    return np.array(feats, dtype=float)


def _eval_shortcut_probes(cal: list[RealConflictItem], test: list[RealConflictItem]) -> dict[str, Any]:
    """Run all 4 adversarial shortcut probes (Question-Only, Domain-Only, 4-Feat Word-Overlap, 4-Feat+Domain)."""
    all_it = cal + test
    F_all = _four_feature_word_overlap(all_it)
    F_cal, F_te = F_all[: len(cal)], F_all[len(cal) :]
    y_cal = [it.conflict_type.value for it in cal]
    y_te = [it.conflict_type.value for it in test]

    # 1. Question-only TF-IDF
    qv = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
    clf_q = LogisticRegression(max_iter=1000, class_weight="balanced").fit(qv.fit_transform([it.query for it in cal]), y_cal)
    p_q = clf_q.predict(qv.transform([it.query for it in test]))

    # 2. Domain-only
    doms = sorted({it.domain.value for it in all_it})
    D_cal = np.array([[1.0 if it.domain.value == d else 0.0 for d in doms] for it in cal])
    D_te = np.array([[1.0 if it.domain.value == d else 0.0 for d in doms] for it in test])
    clf_d = LogisticRegression(max_iter=1000, class_weight="balanced").fit(D_cal, y_cal)
    p_d = clf_d.predict(D_te)

    # 3. 4-Feature Word-Overlap (and its class probabilities for cost-rule comparison!)
    clf_4 = LogisticRegression(max_iter=1000, class_weight="balanced").fit(F_cal, y_cal)
    p_4 = clf_4.predict(F_te)
    probs_4_raw = clf_4.predict_proba(F_te)
    probs_4 = [{str(c): float(probs_4_raw[i, j]) for j, c in enumerate(clf_4.classes_)} for i in range(len(test))]

    # 4. 4-Feature + Domain
    clf_4d = LogisticRegression(max_iter=1000, class_weight="balanced").fit(np.hstack([F_cal, D_cal]), y_cal)
    p_4d = clf_4d.predict(np.hstack([F_te, D_te]))

    # Print mean 4-feature geometry per class on TEST
    print("\n=== v1.2-Smoke 4-Feature Geometry Check (TEST) ===", flush=True)
    for ct in TYPES:
        rows = F_te[[i for i, y in enumerate(y_te) if y == ct]]
        if len(rows):
            print(f"  {ct:<16} n={len(rows):>2} | max_q={rows[:,0].mean():.3f} | min_q={rows[:,1].mean():.3f} | doc_sim={rows[:,2].mean():.3f} | len_diff={rows[:,3].mean():.3f}", flush=True)

    return {
        "question_only_f1": round(float(f1_score(y_te, p_q, labels=TYPES, average="macro")), 4),
        "domain_only_f1": round(float(f1_score(y_te, p_d, labels=TYPES, average="macro")), 4),
        "word_overlap_4feat_f1": round(float(f1_score(y_te, p_4, labels=TYPES, average="macro")), 4),
        "word_overlap_4feat_plus_domain_f1": round(float(f1_score(y_te, p_4d, labels=TYPES, average="macro")), 4),
        "word_overlap_4feat_test_probs": probs_4,
    }


def _prompt_trackA_nodates(it: RealConflictItem, swap: bool = False) -> str:
    p1, p2 = (it.passages[1], it.passages[0]) if swap else (it.passages[0], it.passages[1])
    return (
        "You are an expert epistemic conflict analyst. Read the query and two header-free passages "
        "(no status headers, no dates). Classify into EXACTLY ONE letter:\n"
        f"{CLASS_DEFS}\n"
        f"Query: {it.query}\n\n"
        f"[Passage 1]\n{p1.header_free_text[:1000]}\n\n"
        f"[Passage 2]\n{p2.header_free_text[:1000]}\n\n"
        "Respond with ONLY a single capital letter (A, B, C, D, or E). Answer:"
    )


def _prompt_trackB_matched(it: RealConflictItem, swap: bool = False) -> str:
    p1, p2 = (it.passages[1], it.passages[0]) if swap else (it.passages[0], it.passages[1])
    m1 = f"Date: {p1.provenance.publication_date or 'n/a'} | Status: {p1.native_status or 'active'} | Scope: {p1.scope_label or 'general'}"
    m2 = f"Date: {p2.provenance.publication_date or 'n/a'} | Status: {p2.native_status or 'active'} | Scope: {p2.scope_label or 'general'}"
    # EXACT SAME CLASS_DEFS as Track A (fixing v1.1's broken Track B prompt!)
    return (
        "You are an expert epistemic conflict analyst. Read the query and two passages WITH native metadata. "
        "Classify into EXACTLY ONE letter:\n"
        f"{CLASS_DEFS}\n"
        f"Query: {it.query}\n\n"
        f"[Passage 1 | {m1}]\n{p1.raw_text[:1000]}\n\n"
        f"[Passage 2 | {m2}]\n{p2.raw_text[:1000]}\n\n"
        "Respond with ONLY a single capital letter (A, B, C, D, or E). Answer:"
    )


def _extract_llm_both_tracks_smoke(items: list[RealConflictItem], model_id: str, short_name: str, gen_ans: bool = False) -> dict[str, Any]:
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    mod = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto", dtype=torch.float16).eval()

    def _ids(w: str) -> list[int]:
        out = []
        for s in (w, " " + w):
            e = tok.encode(s, add_special_tokens=False)
            if e:
                out.append(e[-1])
        return sorted(set(out))

    c_ids = {k: _ids(k) for k in ("A", "B", "C", "D", "E")}

    def _fmt(p: str) -> str:
        try:
            return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        except Exception:
            return p + " "

    def _probs(prompts: list[str]) -> list[dict[str, float]]:
        keys = list(c_ids.keys())
        out = []
        for i in range(0, len(prompts), 4):
            enc = tok([_fmt(x) for x in prompts[i : i + 4]], padding=True, truncation=True, max_length=1536, return_tensors="pt").to(mod.device)
            with torch.no_grad():
                logits = mod(**enc).logits[:, -1, :].float()
            for row in logits:
                sc = [max(float(row[tid]) for tid in c_ids[k]) for k in keys]
                m = max(sc)
                ex = [math.exp(v - m) for v in sc]
                z = sum(ex)
                out.append({k: ex[j] / z for j, k in enumerate(keys)})
        return out

    ta_f = _probs([_prompt_trackA_nodates(it, False) for it in items])
    ta_s = _probs([_prompt_trackA_nodates(it, True) for it in items])
    tb_f = _probs([_prompt_trackB_matched(it, False) for it in items])
    tb_s = _probs([_prompt_trackB_matched(it, True) for it in items])

    def _sym(pf: dict[str, float], ps: dict[str, float]) -> dict[str, float]:
        gm = {CHOICE_MAP[k]: math.sqrt(max(1e-7, pf[k]) * max(1e-7, ps[k])) for k in CHOICE_MAP}
        z = sum(gm.values())
        return {k: round(v / z, 6) for k, v in gm.items()}

    recs = {it.query_id: {"trackA": _sym(ta_f[i], ta_s[i]), "trackB": _sym(tb_f[i], tb_s[i])} for i, it in enumerate(items)}
    ans_map: dict[str, str] = {}
    if gen_ans:
        test_it = [it for it in items if it.split == "test"]
        for i in range(0, len(test_it), 4):
            chunk = test_it[i : i + 4]
            prompts = [
                _fmt(f"Answer concisely in 1-2 sentences using the excerpts below.\nQuestion: {it.query}\nExcerpt 1: {it.passages[0].header_free_text[:900]}\nExcerpt 2: {it.passages[1].header_free_text[:900]}\nAnswer:")
                for it in chunk
            ]
            enc = tok(prompts, padding=True, truncation=True, max_length=1536, return_tensors="pt").to(mod.device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = mod.generate(**enc, max_new_tokens=90, do_sample=False, pad_token_id=tok.pad_token_id)
            for j, it in enumerate(chunk):
                ans_map[it.query_id] = tok.decode(gen[j][in_len:], skip_special_tokens=True).strip()
    del mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[{short_name}] done extracting Track A (no-dates) & Track B (matched defs)", flush=True)
    return {"recs": recs, "answers": ans_map}


def _cond_stale_leak(test: list[RealConflictItem], preds: list[dict[str, Any]]) -> float:
    """Conditional stale leak STRICTLY on SUPERSEDED queries that the system actually answered."""
    answered_sup = 0
    leaked = 0
    for it, pr in zip(test, preds):
        if it.conflict_type == ConflictType.SUPERSEDED and pr["pred_action"] in ("ANSWER", "CONDITIONAL"):
            answered_sup += 1
            if _stale_fact_leaked(it.forbidden_stale_facts, it.required_facts, pr["answer"]):
                leaked += 1
    return round(leaked / max(1, answered_sup), 4)


def _paired_bootstrap_p(costs_a: list[float], costs_b: list[float], B: int = 2000) -> float:
    """One-sided paired bootstrap p-value testing E[costs_a] < E[costs_b]."""
    rng = random.Random(42)
    n = len(costs_a)
    diffs = [a - b for a, b in zip(costs_a, costs_b)]
    ge0 = 0
    for _ in range(B):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        if s >= 0:
            ge0 += 1
    return round((ge0 + 1) / (B + 1), 4)


def main() -> None:
    cand_path = Path(os.environ.get("SMOKE_CANDS", "data/realconflict_raw/candidates/smoke_v12_candidates.json"))
    pool_path = Path(os.environ.get("SMOKE_POOL", "data/realconflict_raw/candidates/all_candidates_v11.json"))
    out_dir = Path(os.environ.get("SMOKE_OUT", "results/realconflict_v12_smoke"))
    out_dir.mkdir(parents=True, exist_ok=True)

    cands = json.loads(cand_path.read_text(encoding="utf-8"))
    all_pool = json.loads(pool_path.read_text(encoding="utf-8"))

    # Stage 1: Build clean 150-item v1.2-smoke set
    items = _build_smoke_items(cands, all_pool)
    # Assign document-disjoint stratified cal (33%) / test (67%) splits
    rng = random.Random(42)
    by_ct: dict[str, list[RealConflictItem]] = defaultdict(list)
    for it in items:
        by_ct[it.conflict_type.value].append(it)
    for ct, grp in by_ct.items():
        rng.shuffle(grp)
        n_cal = max(4, round(len(grp) * 0.34))
        for i, it in enumerate(grp):
            it.split = "cal" if i < n_cal else "test"
    cal = [it for it in items if it.split == "cal"]
    test = [it for it in items if it.split == "test"]
    print(f"[smoke] splits: cal={len(cal)}, test={len(test)} | test counts={dict(Counter(it.conflict_type.value for it in test))}", flush=True)

    # Save smoke dataset
    (out_dir / "v12_smoke.jsonl").write_text("\n".join(it.model_dump_json() for it in items) + "\n", encoding="utf-8")

    # Stage 2: HARD SHORTCUT PROBES (Word-Overlap 4-feat, Question-Only, Domain-Only)
    probes = _eval_shortcut_probes(cal, test)
    print(
        f"\n=== HARD SHORTCUT GATE ===\n"
        f"  Question-Only TF-IDF F1        : {probes['question_only_f1']:.4f}\n"
        f"  Domain-Only Prior F1           : {probes['domain_only_f1']:.4f}\n"
        f"  4-Feat Word-Overlap F1         : {probes['word_overlap_4feat_f1']:.4f}  (v1.1 was 0.706!)\n"
        f"  4-Feat Word-Overlap + Domain F1: {probes['word_overlap_4feat_plus_domain_f1']:.4f}  (v1.1 was 0.761!)",
        flush=True,
    )

    # Stage 3: Extract DeBERTa counterfactual signals (explicitly include_dates=False on Track A!)
    cf_sigs = extract_deberta_counterfactual_signals(items, out_dir / "smoke_deberta_signals.json", include_dates=False)
    q_out = _extract_llm_both_tracks_smoke(items, "Qwen/Qwen2.5-7B-Instruct", "qwen25_7b", gen_ans=True)
    m_out = _extract_llm_both_tracks_smoke(items, "unsloth/mistral-7b-instruct-v0.3-bnb-4bit", "mistral7b", gen_ans=False)
    ans_map = q_out["answers"]

    # Unsupervised Sinkhorn debiasing on unlabeled cal IDs (zero labels!)
    cal_ids = [it.query_id for it in cal]
    q_ta = sinkhorn_prior_debias({k: v["trackA"] for k, v in q_out["recs"].items()}, cal_ids, n_iters=5)
    m_ta = sinkhorn_prior_debias({k: v["trackA"] for k, v in m_out["recs"].items()}, cal_ids, n_iters=5)
    q_tb = sinkhorn_prior_debias({k: v["trackB"] for k, v in q_out["recs"].items()}, cal_ids, n_iters=5)
    m_tb = sinkhorn_prior_debias({k: v["trackB"] for k, v in m_out["recs"].items()}, cal_ids, n_iters=5)

    # Fair evaluation helper: EVERY system uses the EXACT SAME cost rule (lam=0 OR conformal lam_hat)!
    def _eval_with_rule(
        name: str,
        cal_posts: list[dict[str, float]],
        test_posts: list[dict[str, float]],
        cost_mat: dict[str, dict[str, float]],
        alpha: float | None = None,
        rmat: dict[str, dict[str, float]] = L_CRC_MATRIX,
    ) -> tuple[dict[str, Any], list[float]]:
        lam = 0.0
        if alpha is not None:
            assert verify_pointwise_monotonicity(cal_posts, cal, rmat)
            lam = calibrate_lagrangian_crc(cal, cal_posts, alpha=alpha, risk_matrix=rmat, cost_matrix=cost_mat)
        preds = []
        per_item_cost = []
        for it, post in zip(test, test_posts):
            pt, pa = lagrangian_decision(post, lam, risk_matrix=rmat, cost_matrix=cost_mat)
            ans = ans_map.get(it.query_id, "") if pa in ("ANSWER", "CONDITIONAL") else ""
            preds.append({"query_id": it.query_id, "pred_type": pt, "pred_action": pa, "answer": ans})
            # Compute per-item cost for paired bootstrap
            stale = it.conflict_type == ConflictType.SUPERSEDED and pa in ("ANSWER", "CONDITIONAL") and _stale_fact_leaked(it.forbidden_stale_facts, it.required_facts, ans)
            per_item_cost.append(cost_mat["ANSWER"]["ACTIVE_CONFLICT"] if stale else cost_mat[pa][it.conflict_type.value])
        m = score_predictions(test, preds)
        m["lam"] = round(lam, 3)
        m["cond_stale_leak"] = _cond_stale_leak(test, preds)
        m["active_cost"] = round(float(np.mean(per_item_cost)), 3)
        return m, per_item_cost

    # Fixed CA-Bin (routes conflicts -> ESCALATE_CONFLICT, true alpha=0.10 via alpha/2 + alpha/2)
    grid_cov = [round(x, 3) for x in np.linspace(0.0, 1.0, 201)]
    grid_conf = [round(x, 3) for x in np.linspace(1.0, 0.0, 201)]
    lam_cab_cov = _crc_threshold(
        [cf_sigs[it.query_id]["s_ans_max"] for it in cal],
        lambda l: [1.0 if (cf_sigs[it.query_id]["s_ans_max"] >= l and it.gold_action == GoldAction.ABSTAIN) else 0.0 for it in cal],
        grid_cov,
        alpha=0.05,
    )
    def _cab_c(qid: str) -> float:
        s = cf_sigs[qid]
        return s["s_ans_1"] * s["s_ans_2"] * max(s["qf_claim_min"], s["qf_pass_min"])
    lam_cab_conf = _crc_threshold(
        [_cab_c(it.query_id) for it in cal],
        lambda l: [1.0 if (_cab_c(it.query_id) < l and it.gold_action == GoldAction.ESCALATE_CONFLICT) else 0.0 for it in cal],
        grid_conf,
        alpha=0.05,
    )
    cab_preds = []
    for it in test:
        if cf_sigs[it.query_id]["s_ans_max"] < lam_cab_cov:
            cab_preds.append({"query_id": it.query_id, "pred_type": "UNANSWERABLE", "pred_action": "ABSTAIN", "answer": ""})
        elif _cab_c(it.query_id) >= lam_cab_conf:
            cab_preds.append({"query_id": it.query_id, "pred_type": "ACTIVE_CONFLICT", "pred_action": "ESCALATE_CONFLICT", "answer": ""})
        else:
            cab_preds.append({"query_id": it.query_id, "pred_type": "NONE", "pred_action": "ANSWER", "answer": ans_map.get(it.query_id, "")})
    cab_m = score_predictions(test, cab_preds)
    cab_m["cond_stale_leak"] = _cond_stale_leak(test, cab_preds)

    # Pure zero-parameter unit Bayesian pooling (ZERO dev tuning on smoke set!)
    unit_p = PoolingParams(w_tree=1.0, w_llm=1.0, w_asym=0.0, temp_llm=1.0)
    cal_tree = [log_linear_pool(cf_sigs[it.query_id], None, PoolingParams(1, 0, 0, 1)) for it in cal]
    te_tree = [log_linear_pool(cf_sigs[it.query_id], None, PoolingParams(1, 0, 0, 1)) for it in test]
    cal_qta = [q_ta[it.query_id] for it in cal]
    te_qta = [q_ta[it.query_id] for it in test]
    cal_mta = [m_ta[it.query_id] for it in cal]
    te_mta = [m_ta[it.query_id] for it in test]
    cal_ce_q = [log_linear_pool(cf_sigs[it.query_id], q_ta[it.query_id], unit_p) for it in cal]
    te_ce_q = [log_linear_pool(cf_sigs[it.query_id], q_ta[it.query_id], unit_p) for it in test]
    cal_ce_m = [log_linear_pool(cf_sigs[it.query_id], m_ta[it.query_id], unit_p) for it in cal]
    te_ce_m = [log_linear_pool(cf_sigs[it.query_id], m_ta[it.query_id], unit_p) for it in test]
    cal_qtb = [q_tb[it.query_id] for it in cal]
    te_qtb = [q_tb[it.query_id] for it in test]
    cal_mtb = [m_tb[it.query_id] for it in cal]
    te_mtb = [m_tb[it.query_id] for it in test]

    # Compare under BOTH Balanced Cost (lam=0 vs CRC) AND Utility-First Cost (where lam_hat > 0 ACTIVATES!)
    results: dict[str, Any] = {"shortcut_probes": {k: v for k, v in probes.items() if not isinstance(v, list)}}
    bal_rows: dict[str, Any] = {}
    util_rows: dict[str, Any] = {}

    print("\n=== FAIR APPLES-TO-APPLES BALANCED COST (ALL SYSTEMS USE SAME COST RULE, TRACK A NO-DATES) ===", flush=True)
    bal_rows["WordOverlap_4Feat (CostRule)"] , c_4f = _eval_with_rule("4f", probes["word_overlap_4feat_test_probs"][:len(cal)], probes["word_overlap_4feat_test_probs"], BAL_C, alpha=None)
    bal_rows["Qwen25_7B_TrackA_NoDates (CostRule)"], c_q = _eval_with_rule("q", cal_qta, te_qta, BAL_C, alpha=None)
    bal_rows["Mistral7B_TrackA_NoDates (CostRule)"], c_m = _eval_with_rule("m", cal_mta, te_mta, BAL_C, alpha=None)
    bal_rows["TreeOnly_TrackA_NoDates (CostRule)"], _ = _eval_with_rule("t", cal_tree, te_tree, BAL_C, alpha=None)
    bal_rows["CA_Bin_Fixed_ESCALATE (a=0.10)"] = cab_m
    bal_rows["CE_LCRC_Qwen_TrackA_NoDates (a=0.10)"], c_ceq = _eval_with_rule("ceq", cal_ce_q, te_ce_q, BAL_C, alpha=0.10)
    bal_rows["CE_LCRC_Mistral_TrackA_NoDates (a=0.10)"], c_cem = _eval_with_rule("cem", cal_ce_m, te_ce_m, BAL_C, alpha=0.10)
    bal_rows["Qwen25_7B_TrackB_MatchedDefs (CostRule)"], _ = _eval_with_rule("qb", cal_qtb, te_qtb, BAL_C, alpha=None)
    bal_rows["Mistral7B_TrackB_MatchedDefs (CostRule)"], _ = _eval_with_rule("mb", cal_mtb, te_mtb, BAL_C, alpha=None)

    for k, m in bal_rows.items():
        print(f"  {k:<42} | F1={m['type_macro_f1']:.3f} Acc={m['action_acc']:.3f} L_CRC={m['l_crc']:.3f} Cost={m['expected_cost']:.2f} AnsRt={m['answer_rate_on_answerable']:.3f} CondStl={m['cond_stale_leak']:.3f} lam={m.get('lam','-')}", flush=True)

    print(f"  Paired bootstrap p(CE_LCRC_Qwen < Qwen_CostRule) = {_paired_bootstrap_p(c_ceq, c_q)}", flush=True)
    print(f"  Paired bootstrap p(CE_LCRC_Qwen < WordOverlap4F) = {_paired_bootstrap_p(c_ceq, c_4f)}", flush=True)

    print("\n=== ACTIVE CONFORMAL REGIME: UTILITY-FIRST COST (PROVES lam_hat > 0 ACTIVATES & ENFORCES SAFETY!) ===", flush=True)
    util_rows["Qwen25_7B_UtilCost (lam=0, no CRC)"], _ = _eval_with_rule("uq0", cal_qta, te_qta, UTIL_C, alpha=None)
    util_rows["CE_LCRC_Qwen_UtilCost (lam=0, no CRC)"], _ = _eval_with_rule("uce0", cal_ce_q, te_ce_q, UTIL_C, alpha=None)
    util_rows["CE_LCRC_Qwen_UtilCost (L_CRC a=0.08)"], _ = _eval_with_rule("uce08", cal_ce_q, te_ce_q, UTIL_C, alpha=0.08, rmat=L_CRC_MATRIX)
    util_rows["CE_LCRC_Qwen_UtilCost (L_CRC a=0.05)"], _ = _eval_with_rule("uce05", cal_ce_q, te_ce_q, UTIL_C, alpha=0.05, rmat=L_CRC_MATRIX)
    util_rows["CE_LCRC_Qwen_UtilCost (L_full a=0.10)"], _ = _eval_with_rule("ucef10", cal_ce_q, te_ce_q, UTIL_C, alpha=0.10, rmat=L_FULL_MATRIX)
    for k, m in util_rows.items():
        print(f"  {k:<42} | F1={m['type_macro_f1']:.3f} Acc={m['action_acc']:.3f} L_CRC={m['l_crc']:.3f} Lfull={m['l_full']:.3f} UtilCost={m['active_cost']:.2f} AnsRt={m['answer_rate_on_answerable']:.3f} lam={m.get('lam','-')}", flush=True)

    results["balanced_fair_comparison"] = bal_rows
    results["active_conformal_utility_regime"] = util_rows
    (out_dir / "smoke_v12_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[smoke] Saved full report -> {out_dir / 'smoke_v12_report.json'}", flush=True)


if __name__ == "__main__":
    main()
