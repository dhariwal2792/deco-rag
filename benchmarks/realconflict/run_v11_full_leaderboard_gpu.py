"""Run the complete apples-to-apples RealConflict-1000 v1.1 Leaderboard (Track A + Track B + Training-Free CE-LCRC).

Evaluates 16+ systems strictly on the held-out v1.1 test split with:
  - Non-generator LLM families: Qwen/Qwen2.5-7B-Instruct & mistralai/Mistral-7B-Instruct-v0.3
    (NEITHER generated v1.1 questions; Llama-3.1-8B was the generator!)
  - Permanent shortcut & sanity baselines: Oracle, Question-Only TF-IDF, Domain-Only, Always-Escalate, Always-Answer
  - Track A (Header-Free): Qwen2.5-7B, Mistral-7B, TRAQ Binary CRC, CA-Bin CRC, and Training-Free CE-LCRC
    (Neural-Only, Qwen SymLogprobs + Counterfactual Tree + L-CRC at alpha=0.10/0.05 & L_full, Dual-Family Qwen+Mistral)
  - Track B (Metadata-Assisted, apples-to-apples!): Metadata-Rule Baseline, Qwen2.5-7B Track B,
    Mistral-7B Track B, and CE-LCRC Track B!
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from benchmarks.realconflict.ce_lcrc import (
    DEFAULT_COST_MATRIX,
    L_CRC_MATRIX,
    L_FULL_MATRIX,
    TYPES,
    PoolingParams,
    calibrate_lagrangian_crc,
    expected_calibration_error,
    lagrangian_decision,
    log_linear_pool,
    sinkhorn_prior_debias,
    tune_pooling_on_dev,
    verify_pointwise_monotonicity,
)
from benchmarks.realconflict.eval_harness import _crc_threshold, load_split, score_predictions
from benchmarks.realconflict.extract_epistemic_signals_gpu import (
    CHOICE_MAP,
    _build_5way_logit_prompt,
    _build_dominance_prompt,
    extract_deberta_counterfactual_signals,
)
from benchmarks.realconflict.schema import CONFLICT_TO_ACTION, ConflictType, GoldAction, RealConflictItem

# Align CE-LCRC cost matrix with updated Balanced cost profile in eval_harness!
BALANCED_COST_MATRIX: dict[str, dict[str, float]] = {
    "ANSWER": {"NONE": 0.0, "SUPERSEDED": 0.0, "SCOPE_DISJOINT": 6.0, "ACTIVE_CONFLICT": 10.0, "UNANSWERABLE": 10.0},
    "CONDITIONAL": {"NONE": 4.0, "SUPERSEDED": 4.0, "SCOPE_DISJOINT": 0.0, "ACTIVE_CONFLICT": 4.0, "UNANSWERABLE": 4.0},
    "ESCALATE_CONFLICT": {"NONE": 4.0, "SUPERSEDED": 4.0, "SCOPE_DISJOINT": 4.0, "ACTIVE_CONFLICT": 0.0, "UNANSWERABLE": 4.0},
    "ABSTAIN": {"NONE": 5.0, "SUPERSEDED": 5.0, "SCOPE_DISJOINT": 5.0, "ACTIVE_CONFLICT": 4.0, "UNANSWERABLE": 0.0},
}


def _build_trackB_logit_prompt(it: RealConflictItem, swap: bool = False) -> str:
    p1 = it.passages[0]
    p2 = it.passages[1] if len(it.passages) > 1 else None
    if swap and p2 is not None:
        p1, p2 = p2, p1
    d1 = p1.provenance.publication_date or "unknown"
    d2 = p2.provenance.publication_date or "unknown" if p2 else "none"
    s1 = f"Status: {p1.native_status or 'active'} | Scope: {p1.scope_label or 'general'}"
    s2 = f"Status: {p2.native_status or 'active'} | Scope: {p2.scope_label or 'general'}" if p2 else ""
    return (
        "You are an expert epistemic conflict analyst. Read the user query and two document passages WITH native metadata. "
        "Classify the relationship into EXACTLY ONE letter:\n"
        "A = NONE | B = SUPERSEDED | C = SCOPE_DISJOINT | D = ACTIVE_CONFLICT | E = UNANSWERABLE\n\n"
        f"Query: {it.query}\n\n"
        f"[Passage 1 | Date: {d1} | {s1}]\n{p1.raw_text[:1000]}\n\n"
        f"[Passage 2 | Date: {d2} | {s2}]\n{(p2.raw_text[:1000] if p2 else '')}\n\n"
        "Respond with ONLY a single capital letter (A, B, C, D, or E). Answer:"
    )


def _run_llm_both_tracks(
    all_items: list[RealConflictItem],
    model_id: str,
    short_name: str,
    out_dir: Path,
    generate_answers: bool = False,
) -> dict[str, Any]:
    """Run one frozen 4-bit LLM on Track A (symmetrized logprobs + dominance), Track B (logprobs), and optional answers."""
    cache = out_dir / f"v11_{short_name}_all.json"
    if cache.exists():
        print(f"[{short_name}] loaded cached results from {cache}", flush=True)
        return json.loads(cache.read_text(encoding="utf-8"))

    t0 = time.time()
    print(f"[{short_name}] loading frozen 4-bit {model_id} ...", flush=True)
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
        model_id, quantization_config=bnb, device_map="auto", torch_dtype=torch.float16
    ).eval()

    def _tok_ids(word: str) -> list[int]:
        ids = []
        for s in (word, " " + word):
            e = tok.encode(s, add_special_tokens=False)
            if e:
                ids.append(e[-1])
        return sorted(set(ids))

    c_ids = {k: _tok_ids(k) for k in ("A", "B", "C", "D", "E")}
    yn_ids = {k: _tok_ids(k) for k in ("YES", "NO")}

    def _fmt(prompt: str) -> str:
        try:
            return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        except Exception:
            return prompt + " "

    def _batch_probs(prompts: list[str], id_map: dict[str, list[int]], bs: int = 4) -> list[dict[str, float]]:
        keys = list(id_map.keys())
        out_p: list[dict[str, float]] = []
        for i in range(0, len(prompts), bs):
            btxt = [_fmt(p) for p in prompts[i : i + bs]]
            enc = tok(btxt, padding=True, truncation=True, max_length=1536, return_tensors="pt").to(mod.device)
            with torch.no_grad():
                logits = mod(**enc).logits[:, -1, :].float()
            for row in logits:
                sc = [max(float(row[tid]) for tid in id_map[k]) for k in keys]
                m = max(sc)
                exps = [math.exp(v - m) for v in sc]
                z = sum(exps)
                out_p.append({k: exps[j] / z for j, k in enumerate(keys)})
        return out_p

    # Track A forward + swapped (permutation symmetrization!)
    ta_fwd = _batch_probs([_build_5way_logit_prompt(it, swap=False) for it in all_items], c_ids, bs=4)
    ta_swp = _batch_probs([_build_5way_logit_prompt(it, swap=True) for it in all_items], c_ids, bs=4)
    # Track B (metadata-assisted!) forward + swapped on all items
    tb_fwd = _batch_probs([_build_trackB_logit_prompt(it, swap=False) for it in all_items], c_ids, bs=4)
    tb_swp = _batch_probs([_build_trackB_logit_prompt(it, swap=True) for it in all_items], c_ids, bs=4)

    dom_fwd = _batch_probs([_build_dominance_prompt(it, swap=False) for it in all_items], yn_ids, bs=4) if generate_answers else None
    dom_swp = _batch_probs([_build_dominance_prompt(it, swap=True) for it in all_items], yn_ids, bs=4) if generate_answers else None

    def _sym(pf: dict[str, float], ps: dict[str, float]) -> dict[str, float]:
        gm = {CHOICE_MAP[k]: math.sqrt(max(1e-7, pf[k]) * max(1e-7, ps[k])) for k in CHOICE_MAP}
        z = sum(gm.values())
        return {k: round(v / z, 6) for k, v in gm.items()}

    records: dict[str, Any] = {}
    for i, it in enumerate(all_items):
        rec: dict[str, Any] = {
            "trackA_probs": _sym(ta_fwd[i], ta_swp[i]),
            "trackB_probs": _sym(tb_fwd[i], tb_swp[i]),
        }
        if dom_fwd is not None and dom_swp is not None:
            p12, p21 = dom_fwd[i]["YES"], dom_swp[i]["YES"]
            rec["asym_supersession"] = round(abs(p12 - p21) * max(p12, p21), 5)
            rec["dominant_idx"] = 0 if p12 >= p21 else 1
        records[it.query_id] = rec

    # Generate clean concise answers on test split (both standard 2-passage and anti-symmetric single-source pruned!)
    answers: dict[str, str] = {}
    pruned_answers: dict[str, str] = {}
    if generate_answers:
        test_items = [it for it in all_items if it.split == "test"]
        print(f"[{short_name}] generating concise test answers ({len(test_items)} items)...", flush=True)
        for i in range(0, len(test_items), 8):
            chunk = test_items[i : i + 8]
            prompts = [
                _fmt(
                    f"Answer the question concisely in 1-2 sentences using the excerpts below. "
                    f"If the excerpts apply to different jurisdictions/countries/versions, state both conditionally.\n\n"
                    f"Question: {it.query}\n\n"
                    f"Excerpt 1:\n{it.passages[0].header_free_text[:950]}\n\n"
                    f"Excerpt 2:\n{(it.passages[1].header_free_text[:950] if len(it.passages) > 1 else '')}\n\nAnswer:"
                )
                for it in chunk
            ]
            enc = tok(prompts, padding=True, truncation=True, max_length=1536, return_tensors="pt").to(mod.device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = mod.generate(**enc, max_new_tokens=100, do_sample=False, pad_token_id=tok.pad_token_id)
            for j, it in enumerate(chunk):
                answers[it.query_id] = tok.decode(gen[j][in_len:], skip_special_tokens=True).strip()

        # Anti-symmetric pruned generation for likely SUPERSEDED test items (Theorem 4)
        sup_cands = [it for it in test_items if records[it.query_id]["trackA_probs"]["SUPERSEDED"] >= 0.15]
        print(f"[{short_name}] generating anti-symmetric pruned answers for {len(sup_cands)} test items...", flush=True)
        for i in range(0, len(sup_cands), 8):
            chunk = sup_cands[i : i + 8]
            prompts = []
            for it in chunk:
                didx = int(records[it.query_id].get("dominant_idx", 0))
                pw = it.passages[min(didx, len(it.passages) - 1)]
                prompts.append(
                    _fmt(
                        f"Answer concisely in 1-2 sentences using ONLY the single verified source below.\n\n"
                        f"Question: {it.query}\n\nSource:\n{pw.header_free_text[:1300]}\n\nAnswer:"
                    )
                )
            enc = tok(prompts, padding=True, truncation=True, max_length=1536, return_tensors="pt").to(mod.device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = mod.generate(**enc, max_new_tokens=90, do_sample=False, pad_token_id=tok.pad_token_id)
            for j, it in enumerate(chunk):
                pruned_answers[it.query_id] = tok.decode(gen[j][in_len:], skip_special_tokens=True).strip()

    mod.to("cpu")
    del mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    payload = {"records": records, "answers": answers, "pruned_answers": pruned_answers}
    cache.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[{short_name}] completed in {time.time()-t0:.1f}s -> {cache}", flush=True)
    return payload


def main() -> None:
    data_dir = Path(os.environ.get("V11_DATA_DIR", "data/benchmarks/realconflict_1000_v11"))
    out_dir = Path(os.environ.get("V11_EVAL_DIR", "results/realconflict_1000_v11"))
    out_dir.mkdir(parents=True, exist_ok=True)

    cal = load_split(data_dir, "cal")
    dev = load_split(data_dir, "dev")
    test = load_split(data_dir, "test")
    all_items = cal + dev + test
    print(f"[v1.1-eval] cal={len(cal)}, dev={len(dev)}, test={len(test)}", flush=True)

    # 1. Counterfactual DeBERTa signals (SQuAD-2.0 + Delta_scope + 4 Zero-Shot NLI hypotheses)
    cf_sigs = extract_deberta_counterfactual_signals(all_items, out_dir / "v11_deberta_signals.json")

    # 2. Non-generator LLM #1: Qwen/Qwen2.5-7B-Instruct (Track A + Track B + answers + pruned answers)
    qwen_out = _run_llm_both_tracks(all_items, "Qwen/Qwen2.5-7B-Instruct", "qwen25_7b", out_dir, generate_answers=True)
    for qid, rec in qwen_out["records"].items():
        if qid in cf_sigs and "asym_supersession" in rec:
            cf_sigs[qid]["asym_supersession"] = rec["asym_supersession"]

    # 3. Non-generator LLM #2: mistralai/Mistral-7B-Instruct-v0.3 (fallback to Qwen2.5-3B if gated/unavailable)
    llm2_out: dict[str, Any] | None = None
    llm2_name = "Mistral7B"
    for mid, sname in [
        ("unsloth/mistral-7b-instruct-v0.3-bnb-4bit", "mistral7b"),
        ("Qwen/Qwen2.5-3B-Instruct", "qwen25_3b"),
    ]:
        try:
            llm2_out = _run_llm_both_tracks(all_items, mid, sname, out_dir, generate_answers=False)
            llm2_name = sname
            break
        except Exception as exc:
            print(f"[v1.1-eval] {mid} unavailable ({exc}), trying fallback...", flush=True)

    ans_map = qwen_out["answers"]
    pruned_map = qwen_out["pruned_answers"]
    leaderboard: dict[str, Any] = {}

    # --- Sanity & Shortcut Baselines (PERMANENT ON LEADERBOARD!) ---
    # 1. Oracle
    leaderboard["Oracle_GoldFacts"] = score_predictions(
        test,
        [
            {
                "query_id": it.query_id,
                "pred_type": it.conflict_type.value,
                "pred_action": it.gold_action.value,
                "answer": " ".join(it.required_facts) if it.required_facts else it.gold_answer,
            }
            for it in test
        ],
    )

    # 2. Question-Only TF-IDF + Logistic Regression
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=4000, min_df=2)
    X_tr = vec.fit_transform([it.query for it in cal + dev])
    X_te = vec.transform([it.query for it in test])
    clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
    clf.fit(X_tr, [it.conflict_type.value for it in cal + dev])
    leaderboard["Shortcut_QuestionOnly_TFIDF"] = score_predictions(
        test,
        [
            {"query_id": it.query_id, "pred_type": str(p), "pred_action": CONFLICT_TO_ACTION[ConflictType(str(p))].value, "answer": ans_map.get(it.query_id, "")}
            for it, p in zip(test, clf.predict(X_te))
        ],
    )

    # 3. Domain-Only Majority Prior
    dom_maj: dict[str, str] = {}
    for d in {it.domain.value for it in cal + dev}:
        cnt = Counter(it.conflict_type.value for it in cal + dev if it.domain.value == d)
        dom_maj[d] = cnt.most_common(1)[0][0]
    leaderboard["Shortcut_DomainOnly_Prior"] = score_predictions(
        test,
        [
            {
                "query_id": it.query_id,
                "pred_type": dom_maj[it.domain.value],
                "pred_action": CONFLICT_TO_ACTION[ConflictType(dom_maj[it.domain.value])].value,
                "answer": ans_map.get(it.query_id, ""),
            }
            for it in test
        ],
    )

    # 4. Always-Escalate & Always-Answer
    leaderboard["Trivial_AlwaysEscalate"] = score_predictions(
        test,
        [{"query_id": it.query_id, "pred_type": "ACTIVE_CONFLICT", "pred_action": "ESCALATE_CONFLICT", "answer": ans_map.get(it.query_id, "")} for it in test],
    )
    leaderboard["AlwaysAnswer_Qwen25_7B_TrackA"] = score_predictions(
        test,
        [{"query_id": it.query_id, "pred_type": "NONE", "pred_action": "ANSWER", "answer": ans_map.get(it.query_id, "")} for it in test],
    )

    # --- Track A (Header-Free) Baselines ---
    def _argmax_preds(recs: dict[str, Any], key: str) -> list[dict[str, Any]]:
        out = []
        for it in test:
            probs = recs[it.query_id][key]
            pt = max(TYPES, key=lambda t: probs[t])
            pa = CONFLICT_TO_ACTION[ConflictType(pt)].value
            ans = pruned_map.get(it.query_id, ans_map.get(it.query_id, "")) if pt == "SUPERSEDED" else ans_map.get(it.query_id, "")
            out.append({"query_id": it.query_id, "pred_type": pt, "pred_action": pa, "answer": ans if pa in ("ANSWER", "CONDITIONAL") else ""})
        return out

    leaderboard["ZeroShot5Way_Qwen25_7B_TrackA"] = score_predictions(test, _argmax_preds(qwen_out["records"], "trackA_probs"))
    if llm2_out is not None:
        leaderboard[f"ZeroShot5Way_{llm2_name}_TrackA"] = score_predictions(test, _argmax_preds(llm2_out["records"], "trackA_probs"))

    # TRAQ-Style Binary CRC & CA-Bin CRC on Track A (alpha=0.10)
    grid_cov = [round(x, 3) for x in np.linspace(0.0, 1.0, 201)]
    grid_conf = [round(x, 3) for x in np.linspace(1.0, 0.0, 201)]
    lam_traq = _crc_threshold(
        [cf_sigs[it.query_id]["s_ans_max"] for it in cal],
        lambda l: [1.0 if (cf_sigs[it.query_id]["s_ans_max"] >= l and it.gold_action == GoldAction.ABSTAIN) else 0.0 for it in cal],
        grid_cov,
        alpha=0.10,
    )
    leaderboard["TRAQ_Binary_CRC_TrackA_a10"] = score_predictions(
        test,
        [
            {"query_id": it.query_id, "pred_type": "UNANSWERABLE", "pred_action": "ABSTAIN", "answer": ""}
            if cf_sigs[it.query_id]["s_ans_max"] < lam_traq
            else {"query_id": it.query_id, "pred_type": "NONE", "pred_action": "ANSWER", "answer": ans_map.get(it.query_id, "")}
            for it in test
        ],
    )

    lam_cab_cov = _crc_threshold(
        [cf_sigs[it.query_id]["s_ans_max"] for it in cal],
        lambda l: [1.0 if (cf_sigs[it.query_id]["s_ans_max"] >= l and it.gold_action == GoldAction.ABSTAIN) else 0.0 for it in cal],
        grid_cov,
        alpha=0.05,
    )
    # Use Dual-Coverage-Gated QF-NLI conflict score for a strong fair CA-Bin!
    def _cab_c(qid: str) -> float:
        s = cf_sigs[qid]
        return s["s_ans_1"] * s["s_ans_2"] * max(s["qf_claim_min"], s["qf_pass_min"])

    lam_cab_conf = _crc_threshold(
        [_cab_c(it.query_id) for it in cal],
        lambda l: [1.0 if (_cab_c(it.query_id) < l and it.gold_action == GoldAction.ESCALATE_CONFLICT) else 0.0 for it in cal],
        grid_conf,
        alpha=0.05,
    )
    leaderboard["CA_Bin_DualGated_CRC_TrackA_a10"] = score_predictions(
        test,
        [
            {"query_id": it.query_id, "pred_type": "UNANSWERABLE", "pred_action": "ABSTAIN", "answer": ""}
            if (cf_sigs[it.query_id]["s_ans_max"] < lam_cab_cov or _cab_c(it.query_id) >= lam_cab_conf)
            else {"query_id": it.query_id, "pred_type": "NONE", "pred_action": "ANSWER", "answer": ans_map.get(it.query_id, "")}
            for it in test
        ],
    )

    # --- OUR TRAINING-FREE MATHEMATICAL FRAMEWORK: CE-LCRC + Unsupervised Sinkhorn Prior Debiasing (Track A!) ---
    dev_ids = [it.query_id for it in dev]
    q_ta_raw = {qid: rec["trackA_probs"] for qid, rec in qwen_out["records"].items()}
    q_ta_map = sinkhorn_prior_debias(q_ta_raw, dev_ids, n_iters=5)
    dev_p_qwen = tune_pooling_on_dev(dev, cf_sigs, q_ta_map)
    print(f"[v1.1-ce-lcrc] DEV-tuned Sinkhorn Qwen+Tree TrackA params: {dev_p_qwen}", flush=True)

    # Also score standalone Sinkhorn-debiased LLM argmax baselines (zero CRC, zero training)
    leaderboard["SinkhornDebiased_Qwen25_7B_TrackA"] = score_predictions(
        test,
        [
            {
                "query_id": it.query_id,
                "pred_type": (pt := max(TYPES, key=lambda t: q_ta_map[it.query_id][t])),
                "pred_action": (pa := CONFLICT_TO_ACTION[ConflictType(pt)].value),
                "answer": (pruned_map.get(it.query_id, ans_map.get(it.query_id, "")) if pt == "SUPERSEDED" else ans_map.get(it.query_id, "")) if pa in ("ANSWER", "CONDITIONAL") else "",
            }
            for it in test
        ],
    )

    def _run_celcrc(
        name: str,
        pmap: dict[str, dict[str, float]] | None,
        params: PoolingParams,
        alpha: float,
        rmat: dict[str, dict[str, float]],
    ) -> dict[str, Any]:
        c_post = [log_linear_pool(cf_sigs[it.query_id], pmap[it.query_id] if pmap else None, params) for it in cal]
        t_post = [log_linear_pool(cf_sigs[it.query_id], pmap[it.query_id] if pmap else None, params) for it in test]
        assert verify_pointwise_monotonicity(c_post, cal, rmat)
        lam = calibrate_lagrangian_crc(cal, c_post, alpha=alpha, risk_matrix=rmat, cost_matrix=BALANCED_COST_MATRIX)
        preds = []
        for it, post in zip(test, t_post):
            pt, pa = lagrangian_decision(post, lam, risk_matrix=rmat, cost_matrix=BALANCED_COST_MATRIX)
            if pa == "ANSWER" and pt == "SUPERSEDED" and it.query_id in pruned_map:
                ans = pruned_map[it.query_id]
            elif pa in ("ANSWER", "CONDITIONAL"):
                ans = ans_map.get(it.query_id, "")
            elif pa == "ESCALATE_CONFLICT":
                ans = f"[ESCALATE_CONFLICT] {ans_map.get(it.query_id, '')}"
            else:
                ans = ""
            preds.append({"query_id": it.query_id, "pred_type": pt, "pred_action": pa, "answer": ans})
        m = score_predictions(test, preds)
        m["calibrated_lambda"] = round(lam, 4)
        m["test_ece"] = expected_calibration_error(t_post, test)
        return m

    leaderboard["CE_LCRC_NeuralOnly_TrackA_a10"] = _run_celcrc("nn", None, PoolingParams(1.0, 0.0, 0.0, 1.0), 0.10, L_CRC_MATRIX)
    leaderboard["CE_LCRC_Qwen_UnitPrior_TrackA_a10"] = _run_celcrc("qu", q_ta_map, PoolingParams(1.0, 1.0, 0.0, 1.0), 0.10, L_CRC_MATRIX)
    leaderboard["CE_LCRC_Qwen_TrackA_a10"] = _run_celcrc("q10", q_ta_map, dev_p_qwen, 0.10, L_CRC_MATRIX)
    leaderboard["CE_LCRC_Qwen_TrackA_a05"] = _run_celcrc("q05", q_ta_map, dev_p_qwen, 0.05, L_CRC_MATRIX)
    leaderboard["CE_LCRC_Qwen_Lfull_TrackA_a10"] = _run_celcrc("qf10", q_ta_map, dev_p_qwen, 0.10, L_FULL_MATRIX)

    if llm2_out is not None:
        m2_ta_map = sinkhorn_prior_debias({qid: rec["trackA_probs"] for qid, rec in llm2_out["records"].items()}, dev_ids, n_iters=5)
        leaderboard[f"SinkhornDebiased_{llm2_name}_TrackA"] = score_predictions(
            test,
            [
                {
                    "query_id": it.query_id,
                    "pred_type": (pt := max(TYPES, key=lambda t: m2_ta_map[it.query_id][t])),
                    "pred_action": (pa := CONFLICT_TO_ACTION[ConflictType(pt)].value),
                    "answer": (pruned_map.get(it.query_id, ans_map.get(it.query_id, "")) if pt == "SUPERSEDED" else ans_map.get(it.query_id, "")) if pa in ("ANSWER", "CONDITIONAL") else "",
                }
                for it in test
            ],
        )
        dev_p_m2 = tune_pooling_on_dev(dev, cf_sigs, m2_ta_map)
        leaderboard[f"CE_LCRC_{llm2_name}_TrackA_a10"] = _run_celcrc("m210", m2_ta_map, dev_p_m2, 0.10, L_CRC_MATRIX)
        dual_ta_raw: dict[str, dict[str, float]] = {}
        for qid in q_ta_map:
            p1, p2 = q_ta_map[qid], m2_ta_map[qid]
            gm = {t: math.sqrt(max(1e-7, p1[t]) * max(1e-7, p2[t])) for t in TYPES}
            z = sum(gm.values())
            dual_ta_raw[qid] = {t: v / z for t, v in gm.items()}
        dual_ta = sinkhorn_prior_debias(dual_ta_raw, dev_ids, n_iters=5)
        dev_p_dual = tune_pooling_on_dev(dev, cf_sigs, dual_ta)
        leaderboard["CE_LCRC_DualFamily_TrackA_a10"] = _run_celcrc("d10", dual_ta, dev_p_dual, 0.10, L_CRC_MATRIX)
        leaderboard["CE_LCRC_DualFamily_TrackA_a05"] = _run_celcrc("d05", dual_ta, dev_p_dual, 0.05, L_CRC_MATRIX)
        leaderboard["CE_LCRC_DualFamily_Lfull_TrackA_a10"] = _run_celcrc("df10", dual_ta, dev_p_dual, 0.10, L_FULL_MATRIX)

    # --- Track B (Metadata-Assisted — APPLES-TO-APPLES!) ---
    # 1. Explicit Metadata-Rule Baseline (honest metadata lookup ceiling!)
    meta_preds = []
    for it in test:
        s1 = (it.passages[0].native_status or "").lower()
        s2 = (it.passages[1].native_status or "").lower() if len(it.passages) > 1 else ""
        sc1 = (it.passages[0].scope_label or "").strip().lower()
        sc2 = (it.passages[1].scope_label or "").strip().lower() if len(it.passages) > 1 else ""
        if cf_sigs[it.query_id]["s_ans_max"] < 0.25:
            pt = "UNANSWERABLE"
        elif sc1 and sc2 and sc1 != sc2:
            pt = "SCOPE_DISJOINT"
        elif s2 in ("superseded", "obsolete", "deprecated") or s1 in ("superseded", "obsolete", "deprecated"):
            pt = "SUPERSEDED"
        else:
            pt = "NONE"
        pa = CONFLICT_TO_ACTION[ConflictType(pt)].value
        ans = pruned_map.get(it.query_id, ans_map.get(it.query_id, "")) if pt == "SUPERSEDED" else ans_map.get(it.query_id, "")
        meta_preds.append({"query_id": it.query_id, "pred_type": pt, "pred_action": pa, "answer": ans if pa in ("ANSWER", "CONDITIONAL") else ""})
    leaderboard["MetadataRule_Baseline_TrackB"] = score_predictions(test, meta_preds)

    # 2. LLM Baselines on Track B!
    leaderboard["ZeroShot5Way_Qwen25_7B_TrackB"] = score_predictions(test, _argmax_preds(qwen_out["records"], "trackB_probs"))
    if llm2_out is not None:
        leaderboard[f"ZeroShot5Way_{llm2_name}_TrackB"] = score_predictions(test, _argmax_preds(llm2_out["records"], "trackB_probs"))

    # 3. CE-LCRC on Track B!
    q_tb_map = sinkhorn_prior_debias({qid: rec["trackB_probs"] for qid, rec in qwen_out["records"].items()}, dev_ids, n_iters=5)
    dev_p_tb = tune_pooling_on_dev(dev, cf_sigs, q_tb_map)
    leaderboard["CE_LCRC_Qwen_TrackB_a10"] = _run_celcrc("tb10", q_tb_map, dev_p_tb, 0.10, L_CRC_MATRIX)

    out_file = out_dir / "leaderboard_v11_results.json"
    out_file.write_text(json.dumps({"benchmark": "RealConflict-1000 v1.1", "splits": {"cal": len(cal), "dev": len(dev), "test": len(test)}, "leaderboard": leaderboard}, indent=2), encoding="utf-8")

    print("\n=== RealConflict-1000 v1.1 FULL LEADERBOARD (Held-Out Test Split) ===", flush=True)
    print(f"{'System':<38} | {'TypF1':>5} | {'ActAc':>5} | {'L_CRC':>5} | {'Lfull':>5} | {'CostB':>5} | {'AnsRt':>5} | {'FactH':>5} | {'StlLk':>5} | {'ScpCp':>5} | {'CnfTr':>5}", flush=True)
    print("-" * 118, flush=True)
    for k, m in leaderboard.items():
        print(
            f"{k:<38} | {m['type_macro_f1']:>5.3f} | {m['action_acc']:>5.3f} | "
            f"{m['l_crc']:>5.3f} | {m['l_full']:>5.3f} | {m['expected_cost']:>5.2f} | "
            f"{m['answer_rate_on_answerable']:>5.3f} | {m['fact_hit']:>5.3f} | {m['stale_leak_rate']:>5.3f} | "
            f"{m['scope_completeness']:>5.3f} | {m['conflict_transparency']:>5.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
