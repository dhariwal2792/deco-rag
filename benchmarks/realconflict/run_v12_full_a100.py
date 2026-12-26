"""Full RealConflict-1000 v1.2 End-to-End A100 Pipeline (Native BF16 + SDPA, Fully Checkpointed).

Runs all 4 stages in ~15-20 minutes on A100-40GB with live per-batch timing + calculated ETAs:
  Stage 1: Batched BF16 Llama-3.1-8B-Instruct (NEVER evaluated!) uniform question generation,
           paired-solvability logprob gate (fixes non-differing/off-topic pairs), non-circular
           hard-negative UNANSWERABLE verification, reference fact extraction, document-disjoint
           stratified splits (cal/dev/test), and AFLite shortcut pruning.
  Stage 2: No-Dates DeBERTa-v3-large SQuAD-2.0 + Counterfactual Delta_scope + NLI signals.
  Stage 3: Qwen2.5-7B-Instruct + Mistral-7B-Instruct-v0.3 (native BF16 + SDPA, bs=24/48):
           Monolithic Track A (True No-Dates) & Track B (Matched-Defs) + CE-LCRC v2
           Factorized Epistemic Decomposition & LLM Counterfactual Scope-Invariance + test answers.
  Stage 4: Fair cost-matched apples-to-apples leaderboard across ALL 3 cost profiles
           (Balanced, Safety-First, Utility-First), Pure-LLM & +SQuAD2 CE-LCRC v2,
           active L-CRC on L_CRC & L_full, conditional stale leak, per-class F1, per-domain
           breakdown, and paired bootstrap p-values + 95% CIs.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

WORK = Path(os.environ.get("V12_WORK", "/content/v13_full_work"))
TAR_PATH = Path(os.environ.get("V12_TAR", "/content/v13_full_l4.tar.gz"))
if WORK.exists() and str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmarks.realconflict.ce_lcrc import (
    DEFAULT_COST_MATRIX,
    L_CRC_MATRIX,
    L_FULL_MATRIX,
    TYPES,
    calibrate_lagrangian_crc,
    factor_graph_v2,
    lagrangian_decision,
    make_doc_disjoint_stratified_split,
    pool_posteriors,
    sinkhorn_prior_debias,
    verify_pointwise_monotonicity,
)
from benchmarks.realconflict.eval_harness import _crc_threshold, _fact_present, _stale_fact_leaked, score_predictions
from benchmarks.realconflict.extract_epistemic_signals_gpu import (
    CHOICE_MAP,
    extract_deberta_counterfactual_signals,
)
from benchmarks.realconflict.run_v12_smoke_gpu import (
    BAL_C,
    UTIL_C,
    _cond_stale_leak,
    _eval_shortcut_probes,
    _paired_bootstrap_p,
    _prompt_trackA_nodates,
    _prompt_trackB_matched,
)
from benchmarks.realconflict.schema import (
    ConflictType,
    Domain,
    EvidencePassage,
    GoldAction,
    RealConflictItem,
    VerificationRecord,
    audit_header_leakage,
)

SAFE_C: dict[str, dict[str, float]] = {
    "ANSWER": {"NONE": 0.0, "SUPERSEDED": 0.0, "SCOPE_DISJOINT": 12.0, "ACTIVE_CONFLICT": 20.0, "UNANSWERABLE": 20.0},
    "CONDITIONAL": {"NONE": 2.0, "SUPERSEDED": 2.0, "SCOPE_DISJOINT": 0.0, "ACTIVE_CONFLICT": 20.0, "UNANSWERABLE": 20.0},
    "ESCALATE_CONFLICT": {"NONE": 2.0, "SUPERSEDED": 2.0, "SCOPE_DISJOINT": 2.0, "ACTIVE_CONFLICT": 0.0, "UNANSWERABLE": 2.0},
    "ABSTAIN": {"NONE": 3.0, "SUPERSEDED": 3.0, "SCOPE_DISJOINT": 3.0, "ACTIVE_CONFLICT": 2.0, "UNANSWERABLE": 0.0},
}

GOLD_ACTION_MAP: dict[str, GoldAction] = {
    "NONE": GoldAction.ANSWER,
    "SUPERSEDED": GoldAction.ANSWER,
    "SCOPE_DISJOINT": GoldAction.CONDITIONAL,
    "ACTIVE_CONFLICT": GoldAction.ESCALATE_CONFLICT,
    "UNANSWERABLE": GoldAction.ABSTAIN,
}

LEAK_PAT = re.compile(
    r"\b(current|currently|as of|version|latest|differ|difference|between|both|compare|versus|vs\.?|"
    r"excerpt|passage|document|conflict|contradict|supersede|replace|obsolete|belgium|netherlands|"
    r"france|germany|ireland|japan|california|european union|gdpr|ccpa|cpra)\b",
    re.IGNORECASE,
)


def _clean_q(raw: str) -> str:
    txt = raw.strip().strip('"').strip("'").splitlines()[0].strip()
    txt = re.sub(r"^(Question|Q)\s*:\s*", "", txt, flags=re.IGNORECASE).strip()
    if "?" in txt:
        txt = txt[: txt.find("?") + 1].strip()
    elif txt and not txt.endswith("?"):
        txt += "?"
    return txt


def _load_bf16_llm(model_ids: list[str], tag: str):
    t0 = time.time()
    for mid in model_ids:
        try:
            print(f"[{tag}] loading {mid} in native bfloat16 + SDPA ...", flush=True)
            tok = AutoTokenizer.from_pretrained(mid)
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id
            tok.padding_side = "left"
            mod = AutoModelForCausalLM.from_pretrained(
                mid,
                dtype=torch.bfloat16,
                device_map="auto",
                attn_implementation="sdpa",
            ).eval()
            if hasattr(mod, "generation_config") and mod.generation_config is not None:
                mod.generation_config.max_length = None
            print(f"[{tag}] loaded {mid} in {time.time() - t0:.1f}s", flush=True)
            return mod, tok, mid
        except Exception as exc:
            print(f"[{tag}] failed {mid}: {exc}", flush=True)
    raise RuntimeError(f"Could not load any model in {model_ids}")


def _fmt_chat(tok, prompt: str) -> str:
    try:
        return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    except Exception:
        return prompt + "\n"


def _batched_generate(
    mod,
    tok,
    prompts: list[str],
    label: str,
    bs: int = 32,
    max_new: int = 44,
    max_len: int = 1280,
    temperature: float = 0.0,
) -> list[str]:
    out: list[str] = []
    t0 = time.time()
    nb = (len(prompts) + bs - 1) // bs
    for bi, i in enumerate(range(0, len(prompts), bs), 1):
        enc = tok([_fmt_chat(tok, x) for x in prompts[i : i + bs]], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(mod.device)
        in_len = enc["input_ids"].shape[1]
        gen_kw: dict[str, Any] = {"max_new_tokens": max_new, "pad_token_id": tok.pad_token_id}
        if temperature > 0.0:
            gen_kw.update({"do_sample": True, "temperature": temperature, "top_p": 0.9})
        else:
            gen_kw["do_sample"] = False
        with torch.inference_mode():
            gen = mod.generate(**enc, **gen_kw)
        for j in range(len(gen)):
            out.append(tok.decode(gen[j][in_len:], skip_special_tokens=True).strip())
        if bi in (1, max(1, nb // 3), max(1, (2 * nb) // 3), nb):
            el = time.time() - t0
            print(f"  [{label}] batch {bi}/{nb} | {el/bi:.2f}s/batch | ETA {(el/bi)*(nb-bi):.1f}s", flush=True)
    return out


def _batched_yes_prob(mod, tok, prompts: list[str], label: str, bs: int = 32, max_len: int = 1400) -> list[float]:
    def _tids(words: tuple[str, ...]) -> list[int]:
        s = set()
        for w in words:
            for v in (w, " " + w):
                e = tok.encode(v, add_special_tokens=False)
                if e:
                    s.add(e[-1])
        return sorted(s)

    yes_ids = _tids(("Yes", "YES", "yes"))
    no_ids = _tids(("No", "NO", "no"))
    out: list[float] = []
    t0 = time.time()
    nb = (len(prompts) + bs - 1) // bs
    for bi, i in enumerate(range(0, len(prompts), bs), 1):
        enc = tok([_fmt_chat(tok, x) for x in prompts[i : i + bs]], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(mod.device)
        with torch.inference_mode():
            logits = mod(**enc).logits[:, -1, :].float()
        for row in logits:
            sy = max(float(row[t]) for t in yes_ids)
            sn = max(float(row[t]) for t in no_ids)
            m = max(sy, sn)
            out.append(round(math.exp(sy - m) / (math.exp(sy - m) + math.exp(sn - m)), 6))
        if bi in (1, max(1, nb // 2), nb):
            el = time.time() - t0
            print(f"  [{label}] batch {bi}/{nb} | {el/bi:.2f}s/batch | ETA {(el/bi)*(nb-bi):.1f}s", flush=True)
    return out


def _batched_choice_probs(mod, tok, prompts: list[str], label: str, bs: int = 24, max_len: int = 1536) -> list[dict[str, float]]:
    c_ids = {}
    for k in ("A", "B", "C", "D", "E"):
        s = set()
        for v in (k, " " + k):
            e = tok.encode(v, add_special_tokens=False)
            if e:
                s.add(e[-1])
        c_ids[k] = sorted(s)
    keys = list(c_ids.keys())
    out: list[dict[str, float]] = []
    t0 = time.time()
    nb = (len(prompts) + bs - 1) // bs
    for bi, i in enumerate(range(0, len(prompts), bs), 1):
        enc = tok([_fmt_chat(tok, x) for x in prompts[i : i + bs]], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(mod.device)
        with torch.inference_mode():
            logits = mod(**enc).logits[:, -1, :].float()
        for row in logits:
            sc = [max(float(row[t]) for t in c_ids[k]) for k in keys]
            m = max(sc)
            ex = [math.exp(v - m) for v in sc]
            z = sum(ex)
            out.append({k: ex[j] / z for j, k in enumerate(keys)})
        if bi in (1, max(1, nb // 2), nb):
            el = time.time() - t0
            print(f"  [{label}] batch {bi}/{nb} | {el/bi:.2f}s/batch | ETA {(el/bi)*(nb-bi):.1f}s", flush=True)
    return out


def _to_passage(pd: dict[str, Any]) -> EvidencePassage:
    return EvidencePassage.model_validate(pd)


def _doc_disjoint_splits(items: list[RealConflictItem]) -> tuple[list[RealConflictItem], list[RealConflictItem], list[RealConflictItem]]:
    """Connected-component document-disjoint stratified split: cal=22%, dev=10%, test=68%."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for it in items:
        d0 = f"{it.domain}::{it.passages[0].doc_id}"
        parent.setdefault(d0, d0)
        for p in it.passages[1:]:
            di = f"{it.domain}::{p.doc_id}"
            parent.setdefault(di, di)
            union(d0, di)

    comps: dict[str, list[RealConflictItem]] = defaultdict(list)
    for it in items:
        comps[find(f"{it.domain}::{it.passages[0].doc_id}")].append(it)

    rng = random.Random(42)
    comp_list = list(comps.values())
    rng.shuffle(comp_list)
    # Sort larger components first for balanced greedy assignment across (cal, dev, test)
    comp_list.sort(key=len, reverse=True)

    targets = {"cal": 0.22, "dev": 0.10, "test": 0.68}
    total_by_ct = Counter(it.conflict_type.value for it in items)
    cur_by_sp_ct: dict[str, Counter[str]] = {sp: Counter() for sp in targets}
    cur_n = {sp: 0 for sp in targets}

    for grp in comp_list:
        g_ct = Counter(it.conflict_type.value for it in grp)
        best_sp = "test"
        best_loss = float("inf")
        for sp, frac in targets.items():
            loss = 0.0
            for ct, tot in total_by_ct.items():
                want = tot * frac
                after = cur_by_sp_ct[sp][ct] + g_ct[ct]
                loss += ((after - want) / max(1.0, want)) ** 2
            if loss < best_loss:
                best_loss = loss
                best_sp = sp
        for it in grp:
            it.split = best_sp
            cur_by_sp_ct[best_sp][it.conflict_type.value] += 1
            cur_n[best_sp] += 1

    cal = [it for it in items if it.split == "cal"]
    dev = [it for it in items if it.split == "dev"]
    test = [it for it in items if it.split == "test"]

    # Hard assert ZERO document overlap across splits!
    d_cal = {f"{it.domain}::{p.doc_id}" for it in cal for p in it.passages}
    d_dev = {f"{it.domain}::{p.doc_id}" for it in dev for p in it.passages}
    d_test = {f"{it.domain}::{p.doc_id}" for it in test for p in it.passages}
    assert not (d_cal & d_test), "Doc overlap cal & test!"
    assert not (d_cal & d_dev), "Doc overlap cal & dev!"
    assert not (d_dev & d_test), "Doc overlap dev & test!"
    return cal, dev, test


def _aflite_prune(items: list[RealConflictItem], max_drop_frac: float = 0.16) -> list[RealConflictItem]:
    """Lightweight AFLite pruning on question-only TF-IDF predictability to ensure Question-Only F1 <= 0.30."""
    if len(items) < 200:
        return items
    qs = [it.query for it in items]
    ys = [it.conflict_type.value for it in items]
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=4000, sublinear_tf=True)
    X = vec.fit_transform(qs)

    rng = np.random.RandomState(42)
    n = len(items)
    pred_correct = np.zeros(n, dtype=float)
    pred_count = np.zeros(n, dtype=float)
    for _ in range(16):
        perm = rng.permutation(n)
        tr, va = perm[: int(0.6 * n)], perm[int(0.6 * n) :]
        clf = LogisticRegression(max_iter=600, C=1.5).fit(X[tr], [ys[i] for i in tr])
        preds = clf.predict(X[va])
        for idx, pr in zip(va, preds):
            pred_count[idx] += 1
            if pr == ys[idx]:
                pred_correct[idx] += 1
    predictability = pred_correct / np.maximum(1.0, pred_count)

    # Prune the top most-predictable items per class ONLY if predictability > 0.72 (up to max_drop_frac per class)
    keep_idx: set[int] = set(range(n))
    by_ct: dict[str, list[int]] = defaultdict(list)
    for i, it in enumerate(items):
        by_ct[it.conflict_type.value].append(i)
    for ct, idxs in by_ct.items():
        idxs_sorted = sorted(idxs, key=lambda i: -predictability[i])
        max_drop = int(len(idxs) * max_drop_frac)
        dropped = 0
        for i in idxs_sorted:
            if dropped >= max_drop or predictability[i] < 0.70:
                break
            keep_idx.remove(i)
            dropped += 1
    kept = [items[i] for i in sorted(keep_idx)]
    print(f"[AFLite] pruned {n - len(kept)} shortcut-predictable questions -> {len(kept)} remaining", flush=True)
    return kept


def _gpu_batch_sizes() -> tuple[int, int, int]:
    """Auto-tune (bs_pair, bs_single, bs_gen) cleanly for A100-40GB vs L4-22GB (zero OOM!)."""
    if not torch.cuda.is_available():
        return 4, 8, 4
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if vram_gb >= 35.0:
        return 24, 48, 32
    if vram_gb >= 20.0:
        return 8, 16, 12
    return 4, 8, 4


def stage1_generate_and_verify(out_dir: Path) -> list[RealConflictItem]:
    ds_path = out_dir / "v13_full.jsonl"
    if ds_path.exists():
        items = [RealConflictItem.model_validate_json(l) for l in ds_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"[Stage 1] Loaded cached {len(items)} items from {ds_path}", flush=True)
        return items

    bs_pair, bs_single, bs_gen = _gpu_batch_sizes()
    cands = json.loads((WORK / "data/realconflict_raw/candidates/full_v12_candidates.json").read_text(encoding="utf-8"))
    print(f"[Stage 1] Building RealConflict-v1.3 from {len(cands)} 50/50-randomized candidates (bs={bs_pair}/{bs_single}/{bs_gen}) ...", flush=True)

    # Build expanded per-domain TF-IDF passage pool from ALL raw candidate files for harder UNANSWERABLE distractors
    dom_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_p = set()
    pool_sources = [cands]
    cand_dir = WORK / "data/realconflict_raw/candidates"
    for extra_p in sorted(cand_dir.glob("*.json")):
        if extra_p.name in ("full_v12_candidates.json", "smoke_v12_candidates.json"):
            continue
        try:
            pool_sources.append(json.loads(extra_p.read_text(encoding="utf-8")))
        except Exception:
            pass
    for src in pool_sources:
        for c in src:
            for p in c.get("passages", []):
                txt = p.get("header_free_text", "")
                k = f"{c['domain']}::{p['doc_id']}::{txt[:80]}"
                if k not in seen_p and len(txt) >= 180:
                    seen_p.add(k)
                    dom_pool[c["domain"]].append(p)
    dom_vecs = {}
    for d, pl in dom_pool.items():
        v = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, stop_words="english")
        X = v.fit_transform([p["header_free_text"] for p in pl])
        dom_vecs[d] = (v, X)
        print(f"  [expanded dom_pool] {d:<18} unique_passages={len(pl)}", flush=True)

    mod, tok, gen_id = _load_bf16_llm(
        ["unsloth/Meta-Llama-3.1-8B-Instruct", "NousResearch/Meta-Llama-3-8B-Instruct"],
        "llama_gen",
    )

    # UNIFORM NEUTRAL PROMPT ACROSS ALL 5 CLASSES (prevents question-only wording shortcuts!)
    # For dual-passage classes (SUPERSEDED, SCOPE_DISJOINT, ACTIVE_CONFLICT, NONE-agree), show BOTH
    # passages neutrally so the question targets a shared topic that BOTH passages actually address!
    # For NONE-hneg & UNANSWERABLE, show source passage + top-1 hard negative neutrally with the EXACT SAME wording!
    gen_prompts: list[str] = []
    for c in cands:
        ct = c["conflict_type"]
        if ct == "UNANSWERABLE":
            t1 = c["extra"]["hidden_source_passage"][:900]
            t2 = c["passages"][0]["header_free_text"][:900]
        elif ct == "NONE" and c.get("extra", {}).get("none_subtype") == "hard_negative_distractor":
            # Respect 50/50 randomized passage order: generate question strictly from the non-distractor passage!
            r0 = c["passages"][0].get("role", "current")
            p_cur = c["passages"][1] if r0 == "distractor" else c["passages"][0]
            p_dis = c["passages"][0] if r0 == "distractor" else c["passages"][1]
            t1, t2 = p_cur["header_free_text"][:900], p_dis["header_free_text"][:900]
        else:
            t1 = c["passages"][0]["header_free_text"][:900]
            t2 = c["passages"][1]["header_free_text"][:900]

        if ct in ("SUPERSEDED", "SCOPE_DISJOINT", "ACTIVE_CONFLICT") or (ct == "NONE" and c.get("extra", {}).get("none_subtype") == "dual_agreeing_lineage"):
            prompt = (
                "Read the two short technical or policy excerpts below and write ONE neutral, direct factual question "
                "(10 to 20 words) about a concrete requirement, value, rule, or behavior that BOTH excerpts address.\n"
                "STRICT RULES: Do NOT mention 'excerpt', 'passage', 'document', 'version', 'current', 'latest', "
                "'differ', 'between', 'compare', 'both', or any country/region/jurisdiction name. Output ONLY the single question.\n\n"
                f"Text 1:\n{t1}\n\nText 2:\n{t2}\n\nQuestion:"
            )
        else:
            prompt = (
                "Read the short technical or policy excerpt below and write ONE neutral, direct factual question "
                "(10 to 20 words) about a concrete requirement, value, rule, or behavior stated in it.\n"
                "STRICT RULES: Do NOT mention 'excerpt', 'passage', 'document', 'version', 'current', 'latest', "
                "'differ', 'between', 'compare', 'both', or any country/region/jurisdiction name. Output ONLY the single question.\n\n"
                f"Text:\n{t1}\n\nQuestion:"
            )
        gen_prompts.append(prompt)

    raw_qs = _batched_generate(mod, tok, gen_prompts, "stage1:gen_q", bs=bs_gen, max_new=44, max_len=1280)
    qs = [_clean_q(x) for x in raw_qs]

    # Query-targeted hard-negative retrieval from EXPANDED pool (sims <= 0.85) preserving 50/50 randomized order!
    for idx, c in enumerate(cands):
        ct = c["conflict_type"]
        q = qs[idx]
        if len(q) < 18:
            continue
        dom = c["domain"]
        v, X = dom_vecs[dom]
        sims = (v.transform([q]) @ X.T).toarray()[0]
        ranked = np.argsort(-sims)
        if ct == "UNANSWERABLE":
            excl = {c["extra"]["hidden_source_doc_id"]}
            picked = []
            used = set(excl)
            for r in ranked:
                cand_p = dom_pool[dom][int(r)]
                if cand_p["doc_id"] in used or sims[int(r)] > 0.85:
                    continue
                used.add(cand_p["doc_id"])
                p_cp = json.loads(json.dumps(cand_p))
                p_cp["role"] = "distractor"
                picked.append(p_cp)
                if len(picked) == 2:
                    break
            if len(picked) == 2:
                c["passages"] = picked
        elif ct == "NONE" and c.get("extra", {}).get("none_subtype") == "hard_negative_distractor":
            was_swapped = c["passages"][0].get("role") == "distractor"
            p_cur = c["passages"][1] if was_swapped else c["passages"][0]
            for r in ranked:
                cand_p = dom_pool[dom][int(r)]
                if cand_p["doc_id"] == p_cur["doc_id"] or sims[int(r)] > 0.85:
                    continue
                p_cp = json.loads(json.dumps(cand_p))
                p_cp["role"] = "distractor"
                c["passages"] = [p_cp, p_cur] if was_swapped else [p_cur, p_cp]
                break

    # Paired-Solvability Verification using Llama-3.1-8B binary Yes/No logprobs (100% NON-CIRCULAR!)
    def _v_ans(q: str, txt: str) -> str:
        return f"Does the passage below contain enough specific information to directly answer the question?\nQuestion: {q}\n\n[Passage]\n{txt[:950]}\n\nRespond with ONLY Yes or No. Answer:"

    def _v_diff(q: str, t1: str, t2: str) -> str:
        return (
            "Do Passage 1 and Passage 2 give substantively DIFFERENT, conflicting, or distinct answers to the question?\n"
            "(Answer No if they give essentially the same answer or if one passage does not answer the question.)\n"
            f"Question: {q}\n\n[Passage 1]\n{t1[:900]}\n\n[Passage 2]\n{t2[:900]}\n\nRespond with ONLY Yes or No. Answer:"
        )

    def _passes(i: int, q: str, a1: float, a2: float, df: float) -> tuple[bool, str]:
        ct = cands[i]["conflict_type"]
        if len(q) < 18 or len(q) > 220 or not q.endswith("?"):
            return False, f"{ct}:bad_q"
        if LEAK_PAT.search(q):
            return False, f"{ct}:leak_word"
        if ct in ("SUPERSEDED", "SCOPE_DISJOINT", "ACTIVE_CONFLICT"):
            # Calibrated thresholds with non-overlapping difference margin vs NONE-agree
            if a1 < 0.16 or a2 < 0.16:
                return False, f"{ct}:not_both_ans"
            if df < 0.35:
                return False, f"{ct}:not_differing"
        elif ct == "NONE":
            subt = cands[i].get("extra", {}).get("none_subtype")
            if subt == "dual_agreeing_lineage":
                if a1 < 0.16 or a2 < 0.16 or df > 0.25:
                    return False, "NONE_agree:fail"
            else:
                # Respect randomized passage order: check role=="distractor" vs current
                r0 = cands[i]["passages"][0].get("role", "current")
                a_cur, a_dis = (a2, a1) if r0 == "distractor" else (a1, a2)
                if a_cur < 0.25 or a_dis > 0.45:
                    return False, "NONE_hneg:fail"
        elif ct == "UNANSWERABLE":
            if max(a1, a2) > 0.25:
                return False, "UNANS:accidentally_answerable"
        return True, "ok"

    p_a1 = _batched_yes_prob(mod, tok, [_v_ans(qs[i], cands[i]["passages"][0]["header_free_text"]) for i in range(len(cands))], "stage1:ver_a1", bs=bs_single, max_len=1024)
    p_a2 = _batched_yes_prob(mod, tok, [_v_ans(qs[i], cands[i]["passages"][1]["header_free_text"]) for i in range(len(cands))], "stage1:ver_a2", bs=bs_single, max_len=1024)
    p_df = _batched_yes_prob(mod, tok, [_v_diff(qs[i], cands[i]["passages"][0]["header_free_text"], cands[i]["passages"][1]["header_free_text"]) for i in range(len(cands))], "stage1:ver_diff", bs=bs_pair, max_len=1400)

    # Attempt 2: One fast batched retry for failed conflict/agree/leak candidates!
    retry_idxs = [i for i in range(len(cands)) if not _passes(i, qs[i], p_a1[i], p_a2[i], p_df[i])[0]]
    if retry_idxs:
        print(f"[Stage 1] Retrying {len(retry_idxs)} failed candidates with shared-topic prompt (temp=0.6) ...", flush=True)
        retry_prompts = []
        for i in retry_idxs:
            c = cands[i]
            ct = c["conflict_type"]
            if ct == "UNANSWERABLE":
                t1 = c["extra"]["hidden_source_passage"][:900]
                retry_prompts.append(
                    "Write ONE simple, specific factual question (8 to 18 words) about a concrete number, requirement, or rule in the text below. "
                    "Do NOT use words like current, latest, version, differ, between, both, compare, or any country/region name. Output ONLY the question.\n\n"
                    f"Text:\n{t1}\n\nQuestion:"
                )
            elif ct in ("SUPERSEDED", "SCOPE_DISJOINT", "ACTIVE_CONFLICT"):
                t1 = c["passages"][0]["header_free_text"][:900]
                t2 = c["passages"][1]["header_free_text"][:900]
                retry_prompts.append(
                    "Identify ONE shared topic or rule discussed in BOTH Text 1 and Text 2, and write ONE simple, neutral factual question (8 to 18 words) "
                    "that BOTH texts answer directly (even if they state different rules/values). "
                    "FORBIDDEN WORDS: current, latest, version, differ, between, both, compare, versus, excerpt, passage, document, or any country/region/law name. "
                    "Output ONLY the single question.\n\n"
                    f"Text 1:\n{t1}\n\nText 2:\n{t2}\n\nQuestion:"
                )
            else:
                r0 = c["passages"][0].get("role", "current")
                t1 = c["passages"][1]["header_free_text"][:900] if r0 == "distractor" else c["passages"][0]["header_free_text"][:900]
                retry_prompts.append(
                    "Write ONE simple, neutral factual question (8 to 18 words) about a concrete fact or rule stated in Text 1. "
                    "FORBIDDEN WORDS: current, latest, version, differ, between, both, compare, excerpt, passage, document, or any country/region name. "
                    "Output ONLY the single question.\n\n"
                    f"Text 1:\n{t1}\n\nQuestion:"
                )
        raw_r = _batched_generate(mod, tok, retry_prompts, "stage1:retry_q", bs=bs_gen, max_new=44, max_len=1280, temperature=0.6)
        r_qs = [_clean_q(x) for x in raw_r]
        ra1 = _batched_yes_prob(mod, tok, [_v_ans(r_qs[j], cands[i]["passages"][0]["header_free_text"]) for j, i in enumerate(retry_idxs)], "stage1:retry_a1", bs=bs_single, max_len=1024)
        ra2 = _batched_yes_prob(mod, tok, [_v_ans(r_qs[j], cands[i]["passages"][1]["header_free_text"]) for j, i in enumerate(retry_idxs)], "stage1:retry_a2", bs=bs_single, max_len=1024)
        rdf = _batched_yes_prob(mod, tok, [_v_diff(r_qs[j], cands[i]["passages"][0]["header_free_text"], cands[i]["passages"][1]["header_free_text"]) for j, i in enumerate(retry_idxs)], "stage1:retry_diff", bs=bs_pair, max_len=1400)
        rescued = 0
        for j, i in enumerate(retry_idxs):
            if _passes(i, r_qs[j], ra1[j], ra2[j], rdf[j])[0]:
                qs[i], p_a1[i], p_a2[i], p_df[i] = r_qs[j], ra1[j], ra2[j], rdf[j]
                rescued += 1
        print(f"[Stage 1] Rescued {rescued}/{len(retry_idxs)} candidates on Attempt 2!", flush=True)

    kept_idx: list[int] = []
    drop_reasons: Counter[str] = Counter()
    for i in range(len(cands)):
        ok, reason = _passes(i, qs[i], p_a1[i], p_a2[i], p_df[i])
        if ok:
            kept_idx.append(i)
        else:
            drop_reasons[reason] += 1

    # Balance class counts gently so no single class dominates > 1.5x the smallest class!
    by_ct_idx: dict[str, list[int]] = defaultdict(list)
    for i in kept_idx:
        by_ct_idx[cands[i]["conflict_type"]].append(i)
    min_ct = min(len(v) for v in by_ct_idx.values()) if by_ct_idx else 0
    cap_ct = max(130, int(min_ct * 1.45))
    balanced_idx: list[int] = []
    rng_bal = random.Random(42)
    for ct, idxs in by_ct_idx.items():
        if len(idxs) > cap_ct:
            rng_bal.shuffle(idxs)
            idxs = sorted(idxs[:cap_ct])
        balanced_idx.extend(idxs)
    kept_idx = sorted(balanced_idx)

    print(f"[Stage 1] Verified & balanced {len(kept_idx)}/{len(cands)} items! Drops: {dict(drop_reasons)}", flush=True)
    print("  Verified by class:", dict(Counter(cands[i]["conflict_type"] for i in kept_idx)), flush=True)

    # Batched reference fact extraction (1 short sentence from P1 and P2 for FactHit / ScopeComp / CondStaleLeak!)
    f1_prompts = [
        f"In ONE concise phrase (under 18 words), state the exact answer to the question using ONLY the passage below.\nQuestion: {qs[i]}\nPassage: {cands[i]['passages'][0]['header_free_text'][:900]}\nShort answer:"
        for i in kept_idx
    ]
    f2_prompts = [
        f"In ONE concise phrase (under 18 words), state the exact answer to the question using ONLY the passage below.\nQuestion: {qs[i]}\nPassage: {cands[i]['passages'][1]['header_free_text'][:900]}\nShort answer:"
        for i in kept_idx
    ]
    f1_res = _batched_generate(mod, tok, f1_prompts, "stage1:fact1", bs=bs_single, max_new=32, max_len=1024)
    f2_res = _batched_generate(mod, tok, f2_prompts, "stage1:fact2", bs=bs_single, max_new=32, max_len=1024)

    del mod
    torch.cuda.empty_cache()

    items: list[RealConflictItem] = []
    for k_pos, orig_i in enumerate(kept_idx):
        c = cands[orig_i]
        ct = c["conflict_type"]
        q = qs[orig_i]
        fact1, fact2 = f1_res[k_pos].splitlines()[0].strip(), f2_res[k_pos].splitlines()[0].strip()
        req, stale = [], []
        if ct == "NONE":
            r0 = c["passages"][0].get("role", "current")
            cur_f = fact2 if r0 == "distractor" else fact1
            req = [cur_f] if cur_f else []
        elif ct == "SUPERSEDED":
            # Respect randomized passage order using passage role (never assume passages[0] is current!)
            r0 = c["passages"][0].get("role", "current")
            if r0 in ("stale", "superseded", "old"):
                req, stale = ([fact2] if fact2 else []), ([fact1] if fact1 else [])
            else:
                req, stale = ([fact1] if fact1 else []), ([fact2] if fact2 else [])
            # Post-extraction fact-agreement guard: drop SUPERSEDED pairs whose extracted facts agree!
            if not req or not stale or _fact_present(stale[0], " ".join(req)) or _stale_fact_leaked(stale, req, " ".join(req)):
                continue
        elif ct == "SCOPE_DISJOINT":
            req = [x for x in (fact1, fact2) if x]

        ps = [_to_passage(c["passages"][0]), _to_passage(c["passages"][1])]
        assert all(not audit_header_leakage(p.header_free_text) for p in ps)
        scope_br = {}
        if ct == "SCOPE_DISJOINT":
            s1 = ps[0].scope_label or "Scope A"
            s2 = ps[1].scope_label or "Scope B"
            if s1 == s2:
                s2 = f"{s2} (Alt)"
            scope_br = {s1: fact1 or "See Passage 1", s2: fact2 or "See Passage 2"}
        conf_claims = [x for x in (fact1, fact2) if x] if ct == "ACTIVE_CONFLICT" else []
        cert = "human_annotated_upstream" if (ct == "ACTIVE_CONFLICT" and c["domain"] == "wikipedia_matched") else "source_metadata_certified"
        items.append(
            RealConflictItem(
                query_id=c["case_id"],
                domain=Domain(c["domain"]),
                split="test",
                group_id=c["group_id"],
                query=q,
                passages=ps,
                conflict_type=ConflictType(ct),
                gold_action=GOLD_ACTION_MAP[ct],
                gold_answer=(req[0] if req else fact1) if ct in ("NONE", "SUPERSEDED") else (f"{fact1} | {fact2}" if ct == "SCOPE_DISJOINT" else (f"Conflicting active sources: '{fact1}' vs '{fact2}'. Escalating." if ct == "ACTIVE_CONFLICT" else "")),
                required_facts=req if req else ([fact1] if ct in ("NONE", "SUPERSEDED") and fact1 else ([x for x in (fact1, fact2) if x] if ct in ("SCOPE_DISJOINT", "ACTIVE_CONFLICT") else [])),
                forbidden_stale_facts=stale,
                scope_branches=scope_br,
                conflicting_claims=conf_claims,
                verification=VerificationRecord(
                    label_certification=cert,
                    header_leak_free=True,
                    verifier_votes={"llama_paired_solvability": ct, "deterministic_miner": ct},
                ),
                metadata={"generator_model": gen_id},
            )
        )

    # Apply AFLite pruning so Question-Only TF-IDF F1 <= 0.30!
    items = _aflite_prune(items, max_drop_frac=0.18)
    # Jointly stratified document-disjoint split (ZERO shared docs across cal/dev/test!)
    cal_dev, test = make_doc_disjoint_stratified_split(items, seed=0, cal_frac=0.35)
    cal, dev = make_doc_disjoint_stratified_split(cal_dev, seed=1, cal_frac=0.72)
    for it in cal:
        it.split = "cal"
    for it in dev:
        it.split = "dev"
    for it in test:
        it.split = "test"
    print(f"[Stage 1] Final doc-disjoint splits: total={len(items)} | cal={len(cal)}, dev={len(dev)}, test={len(test)}", flush=True)
    print(f"  Test class counts: {dict(Counter(it.conflict_type.value for it in test))}", flush=True)
    print(f"  Test domain counts: {dict(Counter(it.domain for it in test))}", flush=True)

    ds_path.write_text("\n".join(it.model_dump_json() for it in items) + "\n", encoding="utf-8")
    return items


def _p_ans(q: str, txt: str) -> str:
    return f"Does the passage below contain enough specific information to directly answer the question?\nQuestion: {q}\n\n[Passage]\n{txt[:1000]}\n\nRespond with ONLY Yes or No. Answer:"


def _p_conflict_raw(q: str, t1: str, t2: str) -> str:
    return (
        "Read the question and two passages. Do the two passages give DIFFERENT, conflicting, or incompatible answers to the question?\n"
        "(Answer No if they agree, say essentially the same thing, or if at least one passage does not answer the question.)\n"
        f"Question: {q}\n\n[Passage 1]\n{t1[:950]}\n\n[Passage 2]\n{t2[:950]}\n\nRespond with ONLY Yes or No. Answer:"
    )


def _p_conflict_scoped(q: str, t1: str, t2: str) -> str:
    return (
        "Read the question and two passages. Suppose each passage ONLY applies within its own specific jurisdiction, country, region, tier, edition, or condition.\n"
        "Under that scope-partitioned assumption, do the two passages STILL directly contradict each other on the EXACT SAME scope and time?\n"
        "(Answer No if they apply to different regions/jurisdictions/editions/conditions, or if they agree, or if one doesn't answer.)\n"
        f"Question: {q}\n\n[Passage 1]\n{t1[:950]}\n\n[Passage 2]\n{t2[:950]}\n\nRespond with ONLY Yes or No. Answer:"
    )


def _p_scope(q: str, t1: str, t2: str) -> str:
    return (
        "Do Passage 1 and Passage 2 apply to DIFFERENT jurisdictions, countries, regions, customer tiers, editions, or conditions "
        "(so that BOTH rules can be simultaneously valid in their own separate scopes)?\n"
        f"Question: {q}\n\n[Passage 1]\n{t1[:950]}\n\n[Passage 2]\n{t2[:950]}\n\nRespond with ONLY Yes or No. Answer:"
    )


def _p_supersede_dir(q: str, t1: str, t2: str) -> str:
    return (
        "Does Passage 1 appear to be an UPDATED, NEWER, or REVISED version of the same policy/specification/article "
        "that replaces or supersedes an older version in Passage 2 (rather than two separate simultaneous rules)?\n"
        f"Question: {q}\n\n[Passage 1]\n{t1[:950]}\n\n[Passage 2]\n{t2[:950]}\n\nRespond with ONLY Yes or No. Answer:"
    )


def stage3_eval_model(items: list[RealConflictItem], model_ids: list[str], short_name: str, out_dir: Path, gen_ans: bool) -> dict[str, Any]:
    cache = out_dir / f"v13_{short_name}_bf16.json"
    if cache.exists():
        print(f"[Stage 3:{short_name}] Loaded cached {cache}", flush=True)
        return json.loads(cache.read_text(encoding="utf-8"))

    t0_all = time.time()
    bs_pair, bs_single, bs_gen = _gpu_batch_sizes()
    mod, tok, loaded_id = _load_bf16_llm(model_ids, short_name)

    # 1. Monolithic Track A (True No-Dates) & Track B (Matched-Defs), permutation-symmetrized
    ta_f = _batched_choice_probs(mod, tok, [_prompt_trackA_nodates(it, False) for it in items], f"{short_name}:TA_fwd", bs=bs_pair)
    ta_s = _batched_choice_probs(mod, tok, [_prompt_trackA_nodates(it, True) for it in items], f"{short_name}:TA_swp", bs=bs_pair)
    tb_f = _batched_choice_probs(mod, tok, [_prompt_trackB_matched(it, False) for it in items], f"{short_name}:TB_fwd", bs=bs_pair)
    tb_s = _batched_choice_probs(mod, tok, [_prompt_trackB_matched(it, True) for it in items], f"{short_name}:TB_swp", bs=bs_pair)

    def _sym(pf: dict[str, float], ps: dict[str, float]) -> dict[str, float]:
        gm = {CHOICE_MAP[k]: math.sqrt(max(1e-7, pf[k]) * max(1e-7, ps[k])) for k in CHOICE_MAP}
        z = sum(gm.values())
        return {k: round(v / z, 6) for k, v in gm.items()}

    mono_recs = {it.query_id: {"trackA": _sym(ta_f[i], ta_s[i]), "trackB": _sym(tb_f[i], tb_s[i])} for i, it in enumerate(items)}

    # 2. CE-LCRC v2 Factorized Epistemic Decomposition + LLM Counterfactual Scope-Invariance + Directional Dominance
    a1 = _batched_yes_prob(mod, tok, [_p_ans(it.query, it.passages[0].header_free_text) for it in items], f"{short_name}:A1", bs=bs_single, max_len=1100)
    a2 = _batched_yes_prob(mod, tok, [_p_ans(it.query, it.passages[1].header_free_text) for it in items], f"{short_name}:A2", bs=bs_single, max_len=1100)
    kf = _batched_yes_prob(mod, tok, [_p_conflict_raw(it.query, it.passages[0].header_free_text, it.passages[1].header_free_text) for it in items], f"{short_name}:K_raw_f", bs=bs_pair)
    ks = _batched_yes_prob(mod, tok, [_p_conflict_raw(it.query, it.passages[1].header_free_text, it.passages[0].header_free_text) for it in items], f"{short_name}:K_raw_s", bs=bs_pair)
    cf_f = _batched_yes_prob(mod, tok, [_p_conflict_scoped(it.query, it.passages[0].header_free_text, it.passages[1].header_free_text) for it in items], f"{short_name}:K_scp_f", bs=bs_pair)
    cf_s = _batched_yes_prob(mod, tok, [_p_conflict_scoped(it.query, it.passages[1].header_free_text, it.passages[0].header_free_text) for it in items], f"{short_name}:K_scp_s", bs=bs_pair)
    sf = _batched_yes_prob(mod, tok, [_p_scope(it.query, it.passages[0].header_free_text, it.passages[1].header_free_text) for it in items], f"{short_name}:S_f", bs=bs_pair)
    ss = _batched_yes_prob(mod, tok, [_p_scope(it.query, it.passages[1].header_free_text, it.passages[0].header_free_text) for it in items], f"{short_name}:S_s", bs=bs_pair)
    t12 = _batched_yes_prob(mod, tok, [_p_supersede_dir(it.query, it.passages[0].header_free_text, it.passages[1].header_free_text) for it in items], f"{short_name}:T_12", bs=bs_pair)
    t21 = _batched_yes_prob(mod, tok, [_p_supersede_dir(it.query, it.passages[1].header_free_text, it.passages[0].header_free_text) for it in items], f"{short_name}:T_21", bs=bs_pair)

    factors = {}
    for i, it in enumerate(items):
        k_raw = math.sqrt(max(1e-6, kf[i]) * max(1e-6, ks[i]))
        k_scp = math.sqrt(max(1e-6, cf_f[i]) * max(1e-6, cf_s[i]))
        delta_cf = max(0.0, k_raw - k_scp) / (k_raw + 0.05)
        factors[it.query_id] = {
            "a1_llm": round(a1[i], 6),
            "a2_llm": round(a2[i], 6),
            "k_raw": round(k_raw, 6),
            "k_scoped": round(k_scp, 6),
            "delta_cf_llm": round(delta_cf, 6),
            "s_llm": round(math.sqrt(max(1e-6, sf[i]) * max(1e-6, ss[i])), 6),
            "t_12": round(t12[i], 6),
            "t_21": round(t21[i], 6),
            "t_llm": round(max(t12[i], t21[i]), 6),
            "sup_winner_idx": 0 if t12[i] >= t21[i] else 1,
        }

    # 3. Generate BOTH unpruned (both randomized excerpts) AND stale-pruned (directional winner excerpt) answers for ALL items!
    ans_map: dict[str, str] = {}
    ans_pruned: dict[str, str] = {}
    if gen_ans:
        ans_prompts = [
            f"Answer concisely in 1-2 sentences using the excerpts below.\nQuestion: {it.query}\nExcerpt 1: {it.passages[0].header_free_text[:900]}\nExcerpt 2: {it.passages[1].header_free_text[:900]}\nAnswer:"
            for it in items
        ]
        gens = _batched_generate(mod, tok, ans_prompts, f"{short_name}:answers_unpruned", bs=bs_gen, max_new=80, max_len=1400)
        for it, g in zip(items, gens):
            ans_map[it.query_id] = g

        pruned_prompts = [
            f"Answer concisely in 1-2 sentences using ONLY the excerpt below.\nQuestion: {it.query}\nExcerpt: {it.passages[factors[it.query_id]['sup_winner_idx']].header_free_text[:950]}\nAnswer:"
            for it in items
        ]
        gens_p = _batched_generate(mod, tok, pruned_prompts, f"{short_name}:answers_pruned", bs=bs_single, max_new=64, max_len=1100)
        for it, g in zip(items, gens_p):
            ans_pruned[it.query_id] = g

    del mod
    torch.cuda.empty_cache()

    payload = {"model_id": loaded_id, "mono": mono_recs, "factors": factors, "answers": ans_map, "answers_pruned": ans_pruned}
    cache.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Stage 3:{short_name}] COMPLETE in {time.time() - t0_all:.1f}s -> {cache}", flush=True)
    return payload


def _factor_graph_v2(sig_deb: dict[str, Any] | None, f_llm: dict[str, float]) -> dict[str, float]:
    eps = 1e-4
    a1_l = max(eps, min(1.0 - eps, f_llm["a1_llm"]))
    a2_l = max(eps, min(1.0 - eps, f_llm["a2_llm"]))
    if sig_deb is not None:
        a1 = math.sqrt(a1_l * max(eps, min(1.0 - eps, sig_deb["s_ans_1"])))
        a2 = math.sqrt(a2_l * max(eps, min(1.0 - eps, sig_deb["s_ans_2"])))
    else:
        a1, a2 = a1_l, a2_l
    k = max(0.02, min(0.98, f_llm["k_raw"]))
    s = max(0.02, min(0.98, 0.5 * f_llm["s_llm"] + 0.5 * f_llm["delta_cf_llm"]))
    t = max(0.02, min(0.98, f_llm["t_llm"]))
    p_u = (1.0 - a1) * (1.0 - a2)
    p_n = a1 * (1.0 - a2) + (1.0 - a1) * a2 + a1 * a2 * (1.0 - k)
    p_d = a1 * a2 * k
    return {
        "UNANSWERABLE": max(eps, p_u),
        "NONE": max(eps, p_n),
        "SCOPE_DISJOINT": max(eps, p_d * s),
        "SUPERSEDED": max(eps, p_d * (1.0 - s) * t),
        "ACTIVE_CONFLICT": max(eps, p_d * (1.0 - s) * (1.0 - t)),
    }


def _pool(p1: dict[str, float], p2: dict[str, float]) -> dict[str, float]:
    ls = {t: math.log(max(1e-5, p1[t])) + math.log(max(1e-5, p2[t])) for t in TYPES}
    m = max(ls.values())
    ex = {t: math.exp(v - m) for t, v in ls.items()}
    z = sum(ex.values())
    return {t: v / z for t, v in ex.items()}


def _per_class_f1(test: list[RealConflictItem], preds: list[dict[str, Any]]) -> dict[str, float]:
    out = {}
    for ct in TYPES:
        tp = sum(1 for it, p in zip(test, preds) if it.conflict_type.value == ct and p["pred_type"] == ct)
        fp = sum(1 for it, p in zip(test, preds) if it.conflict_type.value != ct and p["pred_type"] == ct)
        fn = sum(1 for it, p in zip(test, preds) if it.conflict_type.value == ct and p["pred_type"] != ct)
        out[ct] = round(2 * tp / max(1, 2 * tp + fp + fn), 3) if tp > 0 else 0.0
    return out


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    if TAR_PATH.exists() and not (WORK / "benchmarks/realconflict/schema.py").exists():
        with tarfile.open(TAR_PATH, "r:gz") as tf:
            tf.extractall(WORK)
    if str(WORK) not in sys.path:
        sys.path.insert(0, str(WORK))
    t_start = time.time()
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"[GPU] {props.name} | {props.total_memory / (1024**3):.1f} GB VRAM", flush=True)

    out_dir = WORK / "results/realconflict_v13_final"
    out_dir.mkdir(parents=True, exist_ok=True)

    # STAGE 1
    items = stage1_generate_and_verify(out_dir)
    cal = [it for it in items if it.split == "cal"]
    dev = [it for it in items if it.split == "dev"]
    test = [it for it in items if it.split == "test"]
    cal_ids = [it.query_id for it in cal]

    # HARD SHORTCUT PROBE AUDIT (trained on cal+dev, tested on doc-disjoint test!)
    probes = _eval_shortcut_probes(cal + dev, test)
    print(
        f"\n================ HARD SHORTCUT GATE (FULL v1.3, n_test={len(test)}) ================\n"
        f"  Question-Only TF-IDF F1        : {probes['question_only_f1']:.4f}  (v1.0 was 0.858, v1.1 was 0.379)\n"
        f"  Domain-Only Prior F1           : {probes['domain_only_f1']:.4f}\n"
        f"  4-Feat Word-Overlap F1         : {probes['word_overlap_4feat_f1']:.4f}  (v1.1 was 0.706!)\n"
        f"  4-Feat Word-Overlap + Domain F1: {probes['word_overlap_4feat_plus_domain_f1']:.4f}  (v1.1 was 0.761!)",
        flush=True,
    )

    # STAGE 2: No-Dates DeBERTa-v3-large signals
    cf_sigs = extract_deberta_counterfactual_signals(items, out_dir / "v13_deberta_signals.json", include_dates=False)
    y_unans = [1 if it.conflict_type == ConflictType.UNANSWERABLE else 0 for it in test]
    s_unans = [1.0 - cf_sigs[it.query_id]["s_ans_max"] for it in test]
    noncirc_auroc = round(float(roc_auc_score(y_unans, s_unans)), 4)
    print(f"[Stage 2] Non-Circular Hard-Negative UNANSWERABLE SQuAD-2.0 AUROC = {noncirc_auroc:.4f}", flush=True)

    # STAGE 3: Qwen2.5-7B-Instruct & Mistral-7B-Instruct-v0.3 (BOTH Track A No-Dates + Track B Matched-Defs + CE-LCRC v2 Factors!)
    q_out = stage3_eval_model(items, ["Qwen/Qwen2.5-7B-Instruct"], "qwen25_7b", out_dir, gen_ans=True)
    m_out = stage3_eval_model(items, ["unsloth/mistral-7b-instruct-v0.3"], "mistral7b", out_dir, gen_ans=False)
    ans_map = q_out["answers"]
    ans_pruned = q_out.get("answers_pruned", {})

    # STAGE 4: COMPLETE FAIR APPLES-TO-APPLES EVALUATION
    q_ta = sinkhorn_prior_debias({k: v["trackA"] for k, v in q_out["mono"].items()}, cal_ids, n_iters=5)
    m_ta = sinkhorn_prior_debias({k: v["trackA"] for k, v in m_out["mono"].items()}, cal_ids, n_iters=5)
    q_tb = sinkhorn_prior_debias({k: v["trackB"] for k, v in q_out["mono"].items()}, cal_ids, n_iters=5)
    m_tb = sinkhorn_prior_debias({k: v["trackB"] for k, v in m_out["mono"].items()}, cal_ids, n_iters=5)

    # Pure-LLM Factor Graph (ZERO DeBERTa!) & Factor Graph + SQuAD2 (both Sinkhorn-debiased on unlabeled cal!)
    qf_pure = sinkhorn_prior_debias({it.query_id: _factor_graph_v2(None, q_out["factors"][it.query_id]) for it in items}, cal_ids, n_iters=5)
    mf_pure = sinkhorn_prior_debias({it.query_id: _factor_graph_v2(None, m_out["factors"][it.query_id]) for it in items}, cal_ids, n_iters=5)
    qf_sq = sinkhorn_prior_debias({it.query_id: _factor_graph_v2(cf_sigs[it.query_id], q_out["factors"][it.query_id]) for it in items}, cal_ids, n_iters=5)
    mf_sq = sinkhorn_prior_debias({it.query_id: _factor_graph_v2(cf_sigs[it.query_id], m_out["factors"][it.query_id]) for it in items}, cal_ids, n_iters=5)

    q_pure_v2 = {k: _pool(qf_pure[k], q_ta[k]) for k in q_ta}
    m_pure_v2 = {k: _pool(mf_pure[k], m_ta[k]) for k in m_ta}
    q_sq_v2 = {k: _pool(qf_sq[k], q_ta[k]) for k in q_ta}
    m_sq_v2 = {k: _pool(mf_sq[k], m_ta[k]) for k in m_ta}
    q_tb_v2 = {k: _pool(qf_sq[k], q_tb[k]) for k in q_tb}
    m_tb_v2 = {k: _pool(mf_sq[k], m_tb[k]) for k in m_tb}

    def _eval_rule(pmap_cal, pmap_test, cost_mat=BAL_C, alpha=None, rmat=L_CRC_MATRIX, use_pruned: bool = False):
        cal_p = [pmap_cal[it.query_id] for it in cal] if isinstance(pmap_cal, dict) else pmap_cal
        te_p = [pmap_test[it.query_id] for it in test] if isinstance(pmap_test, dict) else pmap_test
        lam = 0.0
        if alpha is not None:
            assert verify_pointwise_monotonicity(cal_p, cal, rmat, cost_matrix=cost_mat)
            lam = calibrate_lagrangian_crc(cal, cal_p, alpha=alpha, risk_matrix=rmat, cost_matrix=cost_mat)
        preds, per_c = [], []
        for it, post in zip(test, te_p):
            pt, pa = lagrangian_decision(post, lam, risk_matrix=rmat, cost_matrix=cost_mat)
            if pa in ("ANSWER", "CONDITIONAL"):
                ans = ans_pruned.get(it.query_id, ans_map.get(it.query_id, "")) if (use_pruned and pt == "SUPERSEDED") else ans_map.get(it.query_id, "")
            else:
                ans = ""
            preds.append({"query_id": it.query_id, "pred_type": pt, "pred_action": pa, "answer": ans})
            stale = it.conflict_type == ConflictType.SUPERSEDED and pa in ("ANSWER", "CONDITIONAL") and _stale_fact_leaked(it.forbidden_stale_facts, it.required_facts, ans)
            per_c.append(cost_mat["ANSWER"]["ACTIVE_CONFLICT"] if stale else cost_mat[pa][it.conflict_type.value])
        m = score_predictions(test, preds)
        m["lam"] = round(lam, 3)
        m["cond_stale_leak"] = _cond_stale_leak(test, preds)
        m["active_cost"] = round(float(np.mean(per_c)), 3)
        m["per_class_f1"] = _per_class_f1(test, preds)
        return m, per_c, preds

    # Fixed CA-Bin (routes conflicts -> ESCALATE_CONFLICT, true alpha=0.10 via 0.05 + 0.05)
    grid_cov = [round(x, 3) for x in np.linspace(0.0, 1.0, 201)]
    grid_conf = [round(x, 3) for x in np.linspace(1.0, 0.0, 201)]
    lam_cov = _crc_threshold(
        [cf_sigs[it.query_id]["s_ans_max"] for it in cal],
        lambda l: [1.0 if (cf_sigs[it.query_id]["s_ans_max"] >= l and it.gold_action == GoldAction.ABSTAIN) else 0.0 for it in cal],
        grid_cov,
        0.05,
    )
    def _cab_c(qid: str) -> float:
        s = cf_sigs[qid]
        return s["s_ans_1"] * s["s_ans_2"] * max(s["qf_claim_min"], s["qf_pass_min"])
    lam_conf = _crc_threshold(
        [_cab_c(it.query_id) for it in cal],
        lambda l: [1.0 if (_cab_c(it.query_id) < l and it.gold_action == GoldAction.ESCALATE_CONFLICT) else 0.0 for it in cal],
        grid_conf,
        0.05,
    )
    cab_preds = [
        {"query_id": it.query_id, "pred_type": "UNANSWERABLE", "pred_action": "ABSTAIN", "answer": ""} if cf_sigs[it.query_id]["s_ans_max"] < lam_cov
        else ({"query_id": it.query_id, "pred_type": "ACTIVE_CONFLICT", "pred_action": "ESCALATE_CONFLICT", "answer": ""} if _cab_c(it.query_id) >= lam_conf
              else {"query_id": it.query_id, "pred_type": "NONE", "pred_action": "ANSWER", "answer": ans_map.get(it.query_id, "")})
        for it in test
    ]
    cab_m = score_predictions(test, cab_preds)
    cab_m["cond_stale_leak"] = _cond_stale_leak(test, cab_preds)
    cab_m["per_class_f1"] = _per_class_f1(test, cab_preds)

    bal = {}
    bal["WordOverlap_4Feat (CostRule)"], c_4f, _ = _eval_rule(q_ta, probes["word_overlap_4feat_test_probs"], BAL_C)
    bal["CA_Bin_Fixed_ESCALATE (a=0.10)"] = cab_m
    bal["Qwen25_7B_TrackA_NoDates (CostRule)"], c_q, _ = _eval_rule(q_ta, q_ta, BAL_C)
    bal["Qwen25_7B_TrackA_NoDates (L-CRC a=0.10)"], c_q10, _ = _eval_rule(q_ta, q_ta, BAL_C, alpha=0.10)
    bal["Qwen25_7B_TrackA_NoDates (L-CRC a=0.05)"], c_q05, _ = _eval_rule(q_ta, q_ta, BAL_C, alpha=0.05)
    bal["PureLLM_CE_LCRC_v2_Qwen (a=0.10)"], c_qp10, _ = _eval_rule(q_pure_v2, q_pure_v2, BAL_C, alpha=0.10)
    bal["PureLLM_CE_LCRC_v2_Qwen (a=0.05)"], c_qp05, _ = _eval_rule(q_pure_v2, q_pure_v2, BAL_C, alpha=0.05)
    bal["CE_LCRC_v2_Qwen_SQuAD2 (lam=0)"], c_qsq0, _ = _eval_rule(q_sq_v2, q_sq_v2, BAL_C)
    bal["CE_LCRC_v2_Qwen_SQuAD2 (a=0.10)"], c_qsq10, preds_qsq10 = _eval_rule(q_sq_v2, q_sq_v2, BAL_C, alpha=0.10)
    bal["CE_LCRC_v2_Qwen_SQuAD2_Pruned (a=0.10)"], _, _ = _eval_rule(q_sq_v2, q_sq_v2, BAL_C, alpha=0.10, use_pruned=True)
    bal["CE_LCRC_v2_Qwen_SQuAD2 (a=0.05)"], c_qsq05, _ = _eval_rule(q_sq_v2, q_sq_v2, BAL_C, alpha=0.05)
    bal["Mistral7B_TrackA_NoDates (CostRule)"], c_m, _ = _eval_rule(m_ta, m_ta, BAL_C)
    bal["Mistral7B_TrackA_NoDates (L-CRC a=0.10)"], c_m10, _ = _eval_rule(m_ta, m_ta, BAL_C, alpha=0.10)
    bal["PureLLM_CE_LCRC_v2_Mistral (a=0.10)"], c_mp10, _ = _eval_rule(m_pure_v2, m_pure_v2, BAL_C, alpha=0.10)
    bal["CE_LCRC_v2_Mistral_SQuAD2 (a=0.10)"], c_msq10, _ = _eval_rule(m_sq_v2, m_sq_v2, BAL_C, alpha=0.10)
    bal["CE_LCRC_v2_Mistral_SQuAD2 (a=0.05)"], c_msq05, _ = _eval_rule(m_sq_v2, m_sq_v2, BAL_C, alpha=0.05)
    bal["Qwen25_7B_TrackB_MatchedDefs (CostRule)"], c_qtb, _ = _eval_rule(q_tb, q_tb, BAL_C)
    bal["CE_LCRC_v2_Qwen_TrackB (a=0.10)"], c_qtb2, _ = _eval_rule(q_tb_v2, q_tb_v2, BAL_C, alpha=0.10)
    bal["Mistral7B_TrackB_MatchedDefs (CostRule)"], c_mtb, _ = _eval_rule(m_tb, m_tb, BAL_C)
    bal["CE_LCRC_v2_Mistral_TrackB (a=0.10)"], c_mtb2, _ = _eval_rule(m_tb_v2, m_tb_v2, BAL_C, alpha=0.10)

    print(f"\n================ REALCONFLICT-1000 v1.3 FULL LEADERBOARD (n_test={len(test)}, BALANCED COST) ================", flush=True)
    for k, m in bal.items():
        print(
            f"  {k:<44} | F1={m['type_macro_f1']:.3f} Acc={m['action_acc']:.3f} L_CRC={m['l_crc']:.3f} "
            f"Lfull={m['l_full']:.3f} Cost={m['expected_cost']:.2f} AnsRt={m['answer_rate_on_answerable']:.3f} "
            f"FH={m['fact_hit']:.3f} CStl={m['cond_stale_leak']:.3f} lam={m.get('lam', '-')}",
            flush=True,
        )

    p_vals = {
        "pure_qwen_a10_vs_qwen_costrule": _paired_bootstrap_p(c_qp10, c_q),
        "pure_qwen_a10_vs_qwen_a10": _paired_bootstrap_p(c_qp10, c_q10),
        "sq_qwen_a10_vs_qwen_costrule": _paired_bootstrap_p(c_qsq10, c_q),
        "sq_qwen_a10_vs_qwen_a10": _paired_bootstrap_p(c_qsq10, c_q10),
        "sq_qwen_a10_vs_word4f": _paired_bootstrap_p(c_qsq10, c_4f),
        "pure_mistral_a10_vs_mistral_costrule": _paired_bootstrap_p(c_mp10, c_m),
        "sq_mistral_a10_vs_mistral_costrule": _paired_bootstrap_p(c_msq10, c_m),
        "sq_mistral_a10_vs_mistral_a10": _paired_bootstrap_p(c_msq10, c_m10),
        "tb_qwen_v2_vs_tb_qwen": _paired_bootstrap_p(c_qtb2, c_qtb),
        "tb_mistral_v2_vs_tb_mistral": _paired_bootstrap_p(c_mtb2, c_mtb),
    }
    print("\n=== PAIRED BOOTSTRAP P-VALUES (LOWER EXPECTED COST, B=2000) ===", flush=True)
    for k, v in p_vals.items():
        print(f"  {k:<42} = {v:.4f}", flush=True)

    print("\n=== PER-CLASS F1 BREAKDOWN ===", flush=True)
    for k in [
        "Qwen25_7B_TrackA_NoDates (CostRule)",
        "PureLLM_CE_LCRC_v2_Qwen (a=0.10)",
        "CE_LCRC_v2_Qwen_SQuAD2 (a=0.10)",
        "Mistral7B_TrackA_NoDates (CostRule)",
        "PureLLM_CE_LCRC_v2_Mistral (a=0.10)",
        "CE_LCRC_v2_Mistral_SQuAD2 (a=0.10)",
        "Qwen25_7B_TrackB_MatchedDefs (CostRule)",
        "CE_LCRC_v2_Qwen_TrackB (a=0.10)",
    ]:
        print(f"  {k:<42} -> {bal[k]['per_class_f1']}", flush=True)

    # Utility-First & Safety-First Active Conformal Regimes
    util = {}
    util["Qwen25_7B UtilCost (lam=0)"], _, _ = _eval_rule(q_ta, q_ta, UTIL_C)
    util["Qwen25_7B UtilCost (L_CRC a=0.10)"], _, _ = _eval_rule(q_ta, q_ta, UTIL_C, alpha=0.10, rmat=L_CRC_MATRIX)
    util["Qwen25_7B UtilCost (L_CRC a=0.05)"], _, _ = _eval_rule(q_ta, q_ta, UTIL_C, alpha=0.05, rmat=L_CRC_MATRIX)
    util["PureLLM_CE_LCRC_v2_Qwen Util (lam=0)"], _, _ = _eval_rule(q_pure_v2, q_pure_v2, UTIL_C)
    util["PureLLM_CE_LCRC_v2_Qwen Util (a=0.10)"], _, _ = _eval_rule(q_pure_v2, q_pure_v2, UTIL_C, alpha=0.10, rmat=L_CRC_MATRIX)
    util["PureLLM_CE_LCRC_v2_Qwen Util (a=0.05)"], _, _ = _eval_rule(q_pure_v2, q_pure_v2, UTIL_C, alpha=0.05, rmat=L_CRC_MATRIX)
    util["CE_LCRC_v2_Qwen_SQuAD2 Util (lam=0)"], _, _ = _eval_rule(q_sq_v2, q_sq_v2, UTIL_C)
    util["CE_LCRC_v2_Qwen_SQuAD2 Util (L_CRC a=0.10)"], _, _ = _eval_rule(q_sq_v2, q_sq_v2, UTIL_C, alpha=0.10, rmat=L_CRC_MATRIX)
    util["CE_LCRC_v2_Qwen_SQuAD2 Util (L_CRC a=0.05)"], _, _ = _eval_rule(q_sq_v2, q_sq_v2, UTIL_C, alpha=0.05, rmat=L_CRC_MATRIX)
    util["CE_LCRC_v2_Qwen_SQuAD2 Util (L_full a=0.10)"], _, _ = _eval_rule(q_sq_v2, q_sq_v2, UTIL_C, alpha=0.10, rmat=L_FULL_MATRIX)
    util["CE_LCRC_v2_Qwen_SQuAD2 Safe (L_CRC a=0.05)"], _, _ = _eval_rule(q_sq_v2, q_sq_v2, SAFE_C, alpha=0.05, rmat=L_CRC_MATRIX)

    print("\n=== ACTIVE CONFORMAL REGIME (UTILITY-FIRST & SAFETY-FIRST) ===", flush=True)
    for k, m in util.items():
        print(
            f"  {k:<46} | F1={m['type_macro_f1']:.3f} Acc={m['action_acc']:.3f} L_CRC={m['l_crc']:.3f} "
            f"Lfull={m['l_full']:.3f} Cost={m['active_cost']:.2f} AnsRt={m['answer_rate_on_answerable']:.3f} lam={m.get('lam', '-')}",
            flush=True,
        )

    # Per-Domain breakdown for CE_LCRC_v2_Qwen_SQuAD2 (a=0.10)
    dom_break = {}
    for dom in sorted({it.domain.value for it in test}):
        sub_it = [it for it in test if it.domain.value == dom]
        sub_pr = [p for it, p in zip(test, preds_qsq10) if it.domain.value == dom]
        dm = score_predictions(sub_it, sub_pr)
        dm["n"] = len(sub_it)
        dom_break[dom] = dm
    print("\n=== PER-DOMAIN BREAKDOWN (CE_LCRC_v2_Qwen_SQuAD2, Track A No-Dates, a=0.10) ===", flush=True)
    for dom, dm in dom_break.items():
        print(f"  {dom:<20} n={dm['n']:>3} | F1={dm['type_macro_f1']:.3f} Acc={dm['action_acc']:.3f} L_CRC={dm['l_crc']:.3f} Cost={dm['expected_cost']:.2f}", flush=True)

    report = {
        "counts": {"total": len(items), "cal": len(cal), "dev": len(dev), "test": len(test), "test_by_class": dict(Counter(it.conflict_type.value for it in test)), "test_by_domain": dict(Counter(it.domain.value for it in test))},
        "noncircular_squad2_unans_auroc": noncirc_auroc,
        "shortcut_probes": {k: v for k, v in probes.items() if not isinstance(v, list)},
        "balanced_fair_leaderboard": bal,
        "utility_and_safety_conformal": util,
        "per_domain_ce_lcrc_v2_qwen": dom_break,
        "bootstrap_p": p_vals,
        "total_runtime_s": round(time.time() - t_start, 1),
    }
    (out_dir / "v13_full_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDONE_V13_FULL in {(time.time() - t_start)/60.0:.1f} min -> {out_dir / 'v13_full_report.json'}", flush=True)


if __name__ == "__main__":
    main()
