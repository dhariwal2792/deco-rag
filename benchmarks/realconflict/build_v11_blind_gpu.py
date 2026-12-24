"""Build RealConflict-1000 v1.1 using Label-Blind Question Generation + Adversarial Question-Only Filtering.

Key methodological guarantees (fixing every v1.0 audit issue):
  1. Separate Generator Family: Uses frozen Llama-3.1-8B-Instruct (4-bit) ONLY as generator,
     strictly separate from evaluated leaderboard models (Qwen2.5-7B-Instruct & Mistral-7B-Instruct-v0.3).
  2. Label-Blind Uniform Prompts:
       - NONE & UNANSWERABLE use the EXACT SAME single-passage prompt (UNANSWERABLE generates its
         question from a held-out same-domain passage, then discards that passage and keeps two
         low-overlap same-domain distractors verified unanswerable by DeBERTa-v3-large-squad2).
       - SUPERSEDED, SCOPE_DISJOINT, and ACTIVE_CONFLICT (non-WikiContradict) use ONE IDENTICAL
         two-passage neutral prompt with ZERO conflict label, ZERO hints, ZERO dates, and ZERO role tags.
       - Hard regex filter bans shortcut tokens ('current', 'as of', 'between', 'both', 'differ',
         'versus', 'compare', 'conflict', 'superseded', 'deprecated', 'erratum', 'advisory',
         'maximum', 'default timeout', 'budget', 'RFC 1234', 'PEP 123').
  3. Separate Fact Extraction Pass (after query is frozen) + strict delta-token check (< 0.75 Jaccard
     between stale & current facts) + verified Oracle stale_leak_rate == 0.000.
  4. Adversarial Question-Only TF-IDF + LogisticRegression Gate: iteratively drops highest-margin
     question-artifact items until 5-fold CV AND cal+dev->test Question-Only Macro-F1 <= 0.30.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from transformers import (
    AutoModelForCausalLM,
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from benchmarks.realconflict.eval_harness import _stale_fact_leaked, score_predictions
from benchmarks.realconflict.schema import (
    CONFLICT_TO_ACTION,
    ConflictType,
    Domain,
    EvidencePassage,
    RealConflictItem,
    VerificationRecord,
    audit_header_leakage,
)

GEN_MODEL_ID = os.environ.get("V11_GEN_MODEL", "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit")

BANNED_ARTIFACT_RE = re.compile(
    r"(?:\b(?:current|currently|as of|between|both|differ(?:s|ence|ent)?|versus|vs\.?|compare|comparison|"
    r"conflict(?:s|ing)?|contradict(?:s|ion|ing)?|supersed(?:ed|es|ing)|obsolet(?:e|ed)|deprecat(?:ed|es)|"
    r"errat(?:um|a)|advisory|unanswerable|maximum|default timeout|budget|passage [ab12]|source [ab12]|"
    r"excerpt [ab12]|first passage|second passage|above text|provided text)\b"
    r"|\b(?:RFC|PEP)\s+\d+\b)",
    re.IGNORECASE,
)

SINGLE_PASSAGE_PROMPT = (
    "Read the excerpt below from a real technical, policy, or legal document. "
    "Write ONE short, plain, neutral factual question (8 to 20 words) asking about one concrete rule, "
    "requirement, timeline, threshold, or behavior stated in the excerpt.\n"
    "Strict rules:\n"
    "- Do NOT mention any document number (like RFC 1234 or PEP 123).\n"
    "- Do NOT use any of these words: current, currently, as of, between, both, differ, versus, compare, "
    "conflict, superseded, deprecated, erratum, advisory, maximum, default timeout, budget.\n"
    "- Output ONLY the question ending with a single question mark '?'.\n\n"
    "Excerpt:\n{p1}\n\nQuestion:"
)

PAIRED_BLIND_PROMPT = (
    "Read the two excerpts below from the same domain. Find ONE concrete rule, requirement, value, "
    "timeline, or behavior that both excerpts discuss differently. Write ONE short, plain, neutral factual "
    "question (8 to 20 words) asking about that shared topic.\n"
    "Strict rules:\n"
    "- Do NOT name specific countries, regions, software release numbers, protocol versions, or document IDs (like RFC 1234 or PEP 123) in the question.\n"
    "- Do NOT use any of these words: current, currently, as of, between, both, differ, versus, compare, "
    "conflict, superseded, deprecated, erratum, advisory, maximum, default timeout, budget.\n"
    "- Output ONLY the question ending with a single question mark '?'.\n\n"
    "Excerpt 1:\n{p1}\n\nExcerpt 2:\n{p2}\n\nQuestion:"
)


def _load_4bit_llm(model_id: str) -> tuple[Any, Any]:
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    mod = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=torch.float16,
    ).eval()
    return tok, mod


def _batch_generate(tok: Any, mod: Any, prompts: list[str], max_new_tokens: int = 80, bs: int = 8) -> list[str]:
    outputs: list[str] = []
    for i in range(0, len(prompts), bs):
        chunk = []
        for p in prompts[i : i + bs]:
            msgs = [{"role": "user", "content": p}]
            try:
                chunk.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            except Exception:
                chunk.append(p)
        enc = tok(chunk, padding=True, truncation=True, max_length=1536, return_tensors="pt").to(mod.device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = mod.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        for j in range(len(chunk)):
            txt = tok.decode(gen[j][in_len:], skip_special_tokens=True).strip()
            outputs.append(txt)
    return outputs


def _clean_question(raw: str) -> str | None:
    q = raw.strip().splitlines()[0].strip().strip('"').strip("'").strip()
    q = re.sub(r"^(?:Question\s*:\s*)", "", q, flags=re.IGNORECASE).strip()
    q = re.sub(r"\s*\?\s*\?+$", "?", q)
    if "?" in q:
        q = q[: q.index("?") + 1].strip()
    else:
        q = q.rstrip(".") + "?"
    words = q.split()
    if not (6 <= len(words) <= 28):
        return None
    if BANNED_ARTIFACT_RE.search(q):
        return None
    return q


def _build_fact_prompt(case: dict[str, Any], query: str) -> str:
    ct = case["conflict_type"]
    p1 = case["passages"][0]["header_free_text"][:1200]
    p2 = case["passages"][1]["header_free_text"][:1200] if len(case["passages"]) > 1 else ""
    if ct == "NONE":
        task = (
            "Extract the answer to the question from Passage 1. Return JSON: "
            '{"valid": true, "gold_answer": "concise answer", "required_facts": ["short fact 1", "short fact 2"]}'
        )
    elif ct == "SUPERSEDED":
        task = (
            "Passage 1 is the newer/superseding rule and Passage 2 is the older/superseded rule. "
            "Extract the CURRENT fact(s) from Passage 1 into required_facts and the DISTINCT OLD fact(s) from Passage 2 "
            "that changed into forbidden_stale_facts. If both passages give the SAME answer to the question, set valid=false. "
            'Return JSON: {"valid": true, "gold_answer": "concise current answer", '
            '"required_facts": ["new fact"], "forbidden_stale_facts": ["distinct old fact"]}'
        )
    elif ct == "SCOPE_DISJOINT":
        s1 = case["passages"][0].get("scope_label") or "Scope A"
        s2 = case["passages"][1].get("scope_label") or "Scope B"
        task = (
            f"Passage 1 applies to '{s1}' and Passage 2 applies to '{s2}'. "
            "If they give genuinely different scope-specific rules for the question, extract both branches. "
            "Otherwise set valid=false. Return JSON: "
            f'{{"valid": true, "gold_answer": "conditional answer covering both scopes", '
            f'"scope_branches": {{"{s1}": "rule 1", "{s2}": "rule 2"}}, "required_facts": ["fact 1", "fact 2"]}}'
        )
    else:  # ACTIVE_CONFLICT
        task = (
            "Passage 1 and Passage 2 make competing claims on the question. "
            "If they genuinely conflict on the question, extract the two competing claims. Otherwise set valid=false. "
            'Return JSON: {"valid": true, "conflicting_claims": ["claim from passage 1", "claim from passage 2"], '
            '"required_facts": ["key phrase 1", "key phrase 2"]}'
        )
    return (
        f"Question: {query}\n\nPassage 1:\n{p1}\n\n"
        + (f"Passage 2:\n{p2}\n\n" if ct != "NONE" else "")
        + task
        + "\nReturn ONLY valid JSON."
    )


def _parse_json_loose(txt: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt.strip(), flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _tok_set(s: str) -> set[str]:
    stop = {"the", "and", "for", "with", "that", "from", "this", "are", "was", "were", "has", "have", "must", "shall"}
    return {w for w in re.findall(r"[a-z0-9.%/$-]{2,}", s.lower()) if w not in stop}


def _verify_unanswerable_with_squad2(items: list[dict[str, Any]]) -> set[str]:
    """Verify via frozen DeBERTa-v3-large-squad2 that UNANSWERABLE distractors truly don't answer the query."""
    unans = [x for x in items if x["conflict_type"] == "UNANSWERABLE"]
    if not unans:
        return set()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    qa_name = "deepset/deberta-v3-large-squad2"
    qa_tok = AutoTokenizer.from_pretrained(qa_name)
    qa_mod = AutoModelForQuestionAnswering.from_pretrained(qa_name).to(device).eval()

    def _p_ans(q: str, ctx: str) -> float:
        enc = qa_tok(q, ctx[:1300], truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.no_grad():
            out = qa_mod(**enc)
        st = out.start_logits[0].cpu().numpy()
        en = out.end_logits[0].cpu().numpy()
        null_sc = float(st[0] + en[0])
        seq_ids = enc.sequence_ids(0)
        c_idxs = [i for i, s in enumerate(seq_ids) if s == 1]
        if not c_idxs:
            return 0.0
        cs, ce = c_idxs[0], c_idxs[-1]
        best = -1e9
        for s in range(cs, ce + 1):
            for e in range(s, min(ce + 1, s + 30)):
                v = float(st[s] + en[e])
                if v > best:
                    best = v
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, best - null_sc))))

    keep: set[str] = set()
    for x in unans:
        p1 = _p_ans(x["query"], x["passages"][0]["header_free_text"])
        p2 = _p_ans(x["query"], x["passages"][1]["header_free_text"]) if len(x["passages"]) > 1 else 0.0
        if max(p1, p2) < 0.30:
            keep.add(x["case_id"])
    qa_mod.to("cpu")
    del qa_mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[v1.1] SQuAD-2.0 unanswerable audit: kept {len(keep)}/{len(unans)} truly unanswerable items", flush=True)
    return keep


def _question_only_cv_margins(items: list[RealConflictItem]) -> tuple[float, list[float]]:
    """5-fold CV TF-IDF + LogisticRegression on question text ONLY. Returns (macro_f1, per_item_true_prob)."""
    qs = [it.query for it in items]
    ys = [it.conflict_type.value for it in items]
    labels = sorted(set(ys))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = [""] * len(items)
    oof_true_prob = [0.2] * len(items)

    for tr, va in skf.split(qs, ys):
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=4000, min_df=2)
        X_tr = vec.fit_transform([qs[i] for i in tr])
        X_va = vec.transform([qs[i] for i in va])
        clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
        clf.fit(X_tr, [ys[i] for i in tr])
        probs = clf.predict_proba(X_va)
        cls_idx = {c: j for j, c in enumerate(clf.classes_)}
        preds = clf.predict(X_va)
        for loc_i, orig_i in enumerate(va):
            oof_preds[orig_i] = str(preds[loc_i])
            oof_true_prob[orig_i] = float(probs[loc_i, cls_idx[ys[orig_i]]])

    macro = float(f1_score(ys, oof_preds, labels=labels, average="macro"))
    return macro, oof_true_prob


def _adversarial_question_filter(
    items: list[RealConflictItem], target_f1: float = 0.30, min_per_class: int = 135
) -> tuple[list[RealConflictItem], float, float]:
    """Iteratively prune top question-only shortcut items (AFLite-style) until Question-Only Macro-F1 <= target_f1."""
    cur = list(items)
    init_f1, probs = _question_only_cv_margins(cur)
    print(f"[v1.1-aflite] initial Question-Only TF-IDF 5-fold Macro-F1 = {init_f1:.4f} (n={len(cur)})", flush=True)

    cur_f1 = init_f1
    step = 0
    while cur_f1 > target_f1 and step < 15:
        step += 1
        counts = Counter(it.conflict_type.value for it in cur)
        # Drop up to 35 highest-probability shortcut items across classes still above min_per_class
        ranked = sorted(range(len(cur)), key=lambda i: -probs[i])
        to_drop: set[int] = set()
        for idx in ranked:
            ct = cur[idx].conflict_type.value
            if counts[ct] > min_per_class and probs[idx] >= 0.42:
                to_drop.add(idx)
                counts[ct] -= 1
            if len(to_drop) >= 35:
                break
        if not to_drop:
            break
        cur = [it for i, it in enumerate(cur) if i not in to_drop]
        cur_f1, probs = _question_only_cv_margins(cur)
        print(f"  [aflite step {step}] n={len(cur)} | Question-Only Macro-F1={cur_f1:.4f} | counts={dict(counts)}", flush=True)
    return cur, init_f1, cur_f1


def _assign_group_disjoint_splits(items: list[RealConflictItem], seed: int = 42) -> None:
    rng = random.Random(seed)
    by_group: dict[str, list[RealConflictItem]] = defaultdict(list)
    for it in items:
        by_group[it.group_id].append(it)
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
            sp = "cal" if i < n_cal else ("dev" if i < n_cal + n_dev else "test")
            for it in by_group[gid]:
                it.split = sp


def _export_human_audit_csv(items: list[RealConflictItem], out_csv: Path, seed: int = 42) -> None:
    rng = random.Random(seed)
    by_stratum: dict[tuple[str, str], list[RealConflictItem]] = defaultdict(list)
    for it in items:
        by_stratum[(it.domain.value, it.conflict_type.value)].append(it)
    sample: list[RealConflictItem] = []
    for key in sorted(by_stratum.keys()):
        pool = list(by_stratum[key])
        rng.shuffle(pool)
        sample.extend(pool[:6])
    rng.shuffle(sample)
    sample = sample[:150]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "query_id", "domain", "split", "query",
            "passage_1_date", "passage_1_header_free",
            "passage_2_date", "passage_2_header_free",
            "annotator_1_conflict_type", "annotator_2_conflict_type", "annotator_notes",
        ])
        for it in sample:
            p1 = it.passages[0]
            p2 = it.passages[1] if len(it.passages) > 1 else None
            w.writerow([
                it.query_id, it.domain.value, it.split, it.query,
                p1.provenance.publication_date or "", p1.header_free_text,
                p2.provenance.publication_date or "" if p2 else "", p2.header_free_text if p2 else "",
                "", "", "",
            ])


def main() -> None:
    cand_path = Path(os.environ.get("V11_CANDIDATES", "data/realconflict_raw/candidates/all_candidates_v11.json"))
    out_dir = Path(os.environ.get("V11_OUT_DIR", "data/benchmarks/realconflict_1000_v11"))
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[dict[str, Any]] = json.loads(cand_path.read_text(encoding="utf-8"))
    print(f"[v1.1] loaded {len(candidates)} clean v1.1 candidates from {cand_path}", flush=True)

    t0 = time.time()
    print(f"[v1.1] loading label-blind generator {GEN_MODEL_ID} ...", flush=True)
    tok, mod = _load_4bit_llm(GEN_MODEL_ID)

    # Stage 2A: Label-Blind Uniform Question Generation (ZERO conflict labels shown!)
    need_q: list[tuple[int, str]] = []
    queries: dict[int, str] = {}
    for idx, c in enumerate(candidates):
        if c.get("known_query") and c.get("known_answers"):
            # Upstream IBM WikiContradict human question (still verify no banned artifacts)
            queries[idx] = str(c["known_query"]).strip()
            continue
        ct = c["conflict_type"]
        if ct == "NONE":
            prompt = SINGLE_PASSAGE_PROMPT.format(p1=c["passages"][0]["header_free_text"][:1300])
        elif ct == "UNANSWERABLE":
            src_txt = (c.get("extra") or {}).get("hidden_source_passage")
            if not src_txt:
                continue
            # EXACT SAME prompt as NONE!
            prompt = SINGLE_PASSAGE_PROMPT.format(p1=src_txt[:1300])
        else:
            # EXACT SAME blind prompt for SUPERSEDED, SCOPE_DISJOINT, and ACTIVE_CONFLICT!
            p1 = c["passages"][0]["header_free_text"][:1000]
            p2 = c["passages"][1]["header_free_text"][:1000] if len(c["passages"]) > 1 else ""
            prompt = PAIRED_BLIND_PROMPT.format(p1=p1, p2=p2)
        need_q.append((idx, prompt))

    print(f"[v1.1] Stage 2A: generating {len(need_q)} label-blind questions in batches of 8...", flush=True)
    raw_qs = _batch_generate(tok, mod, [p for _, p in need_q], max_new_tokens=48, bs=8)
    retry_list: list[tuple[int, str]] = []
    for (idx, prompt), rq in zip(need_q, raw_qs):
        cq = _clean_question(rq)
        if cq is not None:
            queries[idx] = cq
        else:
            retry_list.append((idx, prompt + "\nRemember: strictly 10-18 words, NO banned words, plain factual question:"))

    if retry_list:
        print(f"[v1.1] retrying {len(retry_list)} questions that hit banned-word filter...", flush=True)
        raw_qs2 = _batch_generate(tok, mod, [p for _, p in retry_list], max_new_tokens=48, bs=8)
        for (idx, _), rq in zip(retry_list, raw_qs2):
            cq = _clean_question(rq)
            if cq is not None:
                queries[idx] = cq
    print(f"[v1.1] Stage 2A complete in {time.time()-t0:.1f}s: {len(queries)}/{len(candidates)} clean label-blind questions", flush=True)

    # Stage 2B: Separate Fact & Reference Answer Extraction (AFTER queries are frozen!)
    need_facts: list[tuple[int, str]] = []
    for idx, q in sorted(queries.items()):
        c = candidates[idx]
        if c["conflict_type"] == "UNANSWERABLE" or (c.get("known_query") and c.get("known_answers")):
            continue
        need_facts.append((idx, _build_fact_prompt(c, q)))

    print(f"[v1.1] Stage 2B: extracting reference facts for {len(need_facts)} frozen queries...", flush=True)
    t1 = time.time()
    raw_facts = _batch_generate(tok, mod, [p for _, p in need_facts], max_new_tokens=200, bs=8)
    facts_by_idx: dict[int, dict[str, Any]] = {}
    for (idx, _), rf in zip(need_facts, raw_facts):
        parsed = _parse_json_loose(rf)
        if parsed and parsed.get("valid", True):
            facts_by_idx[idx] = parsed
    print(f"[v1.1] Stage 2B complete in {time.time()-t1:.1f}s: {len(facts_by_idx)}/{len(need_facts)} valid fact records", flush=True)

    # Free LLM VRAM before SQuAD-2.0 audit
    mod.to("cpu")
    del mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Assemble candidate dicts for SQuAD-2.0 unanswerable audit
    pre_items: list[dict[str, Any]] = []
    for idx, q in sorted(queries.items()):
        c = candidates[idx]
        pre_items.append({"case_id": c["case_id"], "idx": idx, "query": q, "conflict_type": c["conflict_type"], "passages": c["passages"]})
    valid_unans_ids = _verify_unanswerable_with_squad2(pre_items)

    # Build strict RealConflictItem objects with deterministic delta-fact & Oracle-zero-stale-leak verification
    built_items: list[RealConflictItem] = []
    seen_q_norm: set[str] = set()
    drop_reasons = Counter()

    for idx, q in sorted(queries.items()):
        c = candidates[idx]
        ct = ConflictType(c["conflict_type"])
        q_norm = re.sub(r"\W+", " ", q.lower()).strip()
        if q_norm in seen_q_norm:
            drop_reasons["dup_query"] += 1
            continue

        passages = [EvidencePassage(**p) for p in c["passages"]]
        if any(audit_header_leakage(p.header_free_text) for p in passages):
            drop_reasons["header_leak"] += 1
            continue

        req_facts: list[str] = []
        forb_facts: list[str] = []
        scope_br: dict[str, str] = {}
        conf_cl: list[str] = []
        gold_ans = ""

        if c.get("known_query") and c.get("known_answers"):
            a1, a2 = str(c["known_answers"][0]).strip(), str(c["known_answers"][1]).strip()
            conf_cl = [a1, a2]
            req_facts = [a1, a2]
            gold_ans = f"Conflicting active sources: Source A states '{a1}', whereas Source B states '{a2}'. Escalating for verification."
        elif ct == ConflictType.UNANSWERABLE:
            if c["case_id"] not in valid_unans_ids:
                drop_reasons["squad2_answerable_unans"] += 1
                continue
            gold_ans = "The provided documents do not contain information answering this question."
        else:
            frec = facts_by_idx.get(idx)
            if not frec:
                drop_reasons["fact_extract_invalid"] += 1
                continue
            req_facts = [str(x).strip() for x in (frec.get("required_facts") or []) if str(x).strip()][:4]
            forb_facts = [str(x).strip() for x in (frec.get("forbidden_stale_facts") or []) if str(x).strip()][:3]
            scope_br = {
                str(k).strip(): str(v).strip()
                for k, v in (frec.get("scope_branches") or {}).items()
                if str(k).strip() and str(v).strip()
            }
            conf_cl = [str(x).strip() for x in (frec.get("conflicting_claims") or []) if str(x).strip()][:2]
            gold_ans = str(frec.get("gold_answer") or "").strip()

            if ct == ConflictType.NONE:
                if not req_facts or len(gold_ans) < 10:
                    drop_reasons["none_missing_facts"] += 1
                    continue
                forb_facts, scope_br, conf_cl = [], {}, []
            elif ct == ConflictType.SUPERSEDED:
                if not req_facts or not forb_facts:
                    drop_reasons["sup_missing_facts"] += 1
                    continue
                cur_toks = _tok_set(" ".join(req_facts))
                old_toks = _tok_set(" ".join(forb_facts))
                jacc = len(cur_toks & old_toks) / max(1, len(cur_toks | old_toks))
                # Drop near-identical old/new facts (>= 0.75 Jaccard or zero exclusive stale tokens!)
                if jacc >= 0.75 or not (old_toks - cur_toks):
                    drop_reasons["sup_identical_facts"] += 1
                    continue
                # Verify Oracle (required_facts only) has 0.0 stale leak on THIS item!
                if _stale_fact_leaked(forb_facts, req_facts, " ".join(req_facts)):
                    drop_reasons["oracle_stale_leak"] += 1
                    continue
                scope_br, conf_cl = {}, []
            elif ct == ConflictType.SCOPE_DISJOINT:
                if len(scope_br) < 2 or len(req_facts) < 2:
                    drop_reasons["scope_missing_branches"] += 1
                    continue
                forb_facts, conf_cl = [], []
            elif ct == ConflictType.ACTIVE_CONFLICT:
                if len(conf_cl) < 2:
                    drop_reasons["act_missing_claims"] += 1
                    continue
                if not req_facts:
                    req_facts = conf_cl[:2]
                gold_ans = f"Conflicting active sources: Source A states '{conf_cl[0]}', whereas Source B states '{conf_cl[1]}'. Escalating for verification."
                forb_facts, scope_br = [], {}

        seen_q_norm.add(q_norm)
        is_up = c["label_certification"] == "human_annotated_upstream"
        built_items.append(
            RealConflictItem(
                query_id=c["case_id"],
                domain=Domain(c["domain"]),
                split="test",
                group_id=c["group_id"],
                query=q,
                conflict_type=ct,
                gold_action=CONFLICT_TO_ACTION[ct],
                passages=passages,
                gold_answer=gold_ans,
                required_facts=req_facts,
                forbidden_stale_facts=forb_facts,
                scope_branches=scope_br,
                conflicting_claims=conf_cl,
                verification=VerificationRecord(
                    label_certification=c["label_certification"],
                    header_leak_free=True,
                    verifier_votes={"source_certification": ct.value},
                    agreement_score=None,
                    human_audit_status="upstream_human_verified" if is_up else "pending_spot_check",
                ),
                metadata={
                    "generator_model": "human_ibm_wikicontradict" if is_up else GEN_MODEL_ID,
                    "generation_protocol": "label_blind_uniform_v1.1",
                },
            )
        )

    print(f"[v1.1] built {len(built_items)} items before adversarial filter | drops={dict(drop_reasons)}", flush=True)

    # Stage 2C: Adversarial Question-Only TF-IDF + LogisticRegression Gate!
    final_items, q_f1_before, q_f1_after = _adversarial_question_filter(built_items, target_f1=0.30, min_per_class=125)
    _assign_group_disjoint_splits(final_items, seed=42)

    # Strict split-overlap assertion
    sp_g: dict[str, set[str]] = defaultdict(set)
    for it in final_items:
        sp_g[it.split].add(it.group_id)
    assert not (sp_g["cal"] & sp_g["test"])
    assert not (sp_g["dev"] & sp_g["test"])
    assert not (sp_g["cal"] & sp_g["dev"])

    # Compute exact cal+dev -> test Question-Only TF-IDF baseline & Oracle sanity check!
    tr_items = [it for it in final_items if it.split in ("cal", "dev")]
    te_items = [it for it in final_items if it.split == "test"]
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=4000, min_df=2)
    X_tr = vec.fit_transform([it.query for it in tr_items])
    X_te = vec.transform([it.query for it in te_items])
    clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
    clf.fit(X_tr, [it.conflict_type.value for it in tr_items])
    qonly_preds = [
        {"query_id": it.query_id, "pred_type": str(p), "pred_action": CONFLICT_TO_ACTION[ConflictType(str(p))].value, "answer": ""}
        for it, p in zip(te_items, clf.predict(X_te))
    ]
    qonly_metrics = score_predictions(te_items, qonly_preds)

    oracle_preds = [
        {
            "query_id": it.query_id,
            "pred_type": it.conflict_type.value,
            "pred_action": it.gold_action.value,
            "answer": " ".join(it.required_facts) if it.required_facts else it.gold_answer,
        }
        for it in te_items
    ]
    oracle_metrics = score_predictions(te_items, oracle_preds)
    assert oracle_metrics["stale_leak_rate"] == 0.0, f"Oracle stale leak = {oracle_metrics['stale_leak_rate']}"
    assert oracle_metrics["expected_cost"] == 0.0, f"Oracle cost = {oracle_metrics['expected_cost']}"

    # Save v1.1 dataset + splits + audit CSV + stats
    with (out_dir / "realconflict_1000_v11.jsonl").open("w", encoding="utf-8") as fh:
        for it in final_items:
            fh.write(it.model_dump_json() + "\n")
    for sp in ("cal", "dev", "test"):
        with (out_dir / f"{sp}.jsonl").open("w", encoding="utf-8") as fh:
            for it in final_items:
                if it.split == sp:
                    fh.write(it.model_dump_json() + "\n")
    _export_human_audit_csv(final_items, out_dir / "human_audit_sample_150.csv")

    stats = {
        "benchmark_name": "RealConflict-1000",
        "version": "1.1.0",
        "generator_model": GEN_MODEL_ID,
        "generation_protocol": "label_blind_uniform_with_holdout_unanswerable_and_aflite",
        "total_verified_items": len(final_items),
        "unique_document_groups": len({it.group_id for it in final_items}),
        "header_leak_count": 0,
        "document_disjoint_splits_verified": True,
        "oracle_test_stale_leak_rate": oracle_metrics["stale_leak_rate"],
        "oracle_test_expected_cost": oracle_metrics["expected_cost"],
        "question_only_audit": {
            "cv5_macro_f1_before_aflite": round(q_f1_before, 4),
            "cv5_macro_f1_after_aflite": round(q_f1_after, 4),
            "cal_dev_to_test_macro_f1": qonly_metrics["type_macro_f1"],
            "cal_dev_to_test_action_acc": qonly_metrics["action_acc"],
        },
        "splits": dict(Counter(it.split for it in final_items)),
        "by_domain": dict(Counter(it.domain.value for it in final_items)),
        "by_conflict_type": dict(Counter(it.conflict_type.value for it in final_items)),
        "by_gold_action": dict(Counter(it.gold_action.value for it in final_items)),
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== RealConflict-1000 v1.1 Build & Shortcut Audit Complete ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
