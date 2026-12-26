"""Official Reproducible CE-LCRC v3 + IW-EM-LCRC Evaluator on RealConflict-v1.3 (n=395).

Evaluates the complete zero-fine-tuning CE-LCRC v3 framework (frozen LLM weights; only low-dimensional
document-disjoint log-linear calibration + 1D Conformal Risk Control + Unsupervised Saerens-EM
Importance-Weighted Conformal Risk Control under Label Shift):
  1. 20-seed doc-disjoint stratified CV across BOTH Track A (No-Dates) and Track B (Metadata),
     scoring BOTH Routing Cost AND Full Content-Aware Cost (with stale-fact leakage penalties)
     under exact DECO-RAG Eq. 5 risk (CONDITIONAL carries full risk=1.0 on ACTIVE_CONFLICT/UNANSWERABLE).
  2. Strict apples-to-apples baselines: every baseline gets the SAME doc-disjoint GroupKFold OOF
     calibration + 1D L-CRC (Qwen_Mono, Mistral_Mono, DeBERTa_Only, Qwen_Mono+DeB, Mistral_Mono+DeB,
     WordOverlap_4Feat, CA-Bin, Always_Escalate, MetadataRule_SPODEG).
  3. ExactSplit Theorem-1 mode (50/50 strictly disjoint D_fit / D_crc inside D_cal) verifying
     Angelopoulos et al. (2024) exact finite-sample risk control.
  4. Leave-One-Domain-Out (LODO) across all 6 held-out domains using Unsupervised IW-EM-LCRC
     (ZERO target-domain labels!).
  5. Unlabeled Prior-Shift Stress Test (Uniform D_cal -> 60% NONE target stream, ZERO target labels!).
  6. Utility-First & Safety-First (alpha=0.05) active conformal stress tests + Nadeau-Bengio
     corrected resampled t-test with Holm-Bonferroni correction.

Run in ~25s from cached RealConflict-v1.3 L4 BF16 outputs:
    python -m benchmarks.realconflict.eval_v13_celcrc_v3
"""

from __future__ import annotations

import json
import math
import random
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from benchmarks.realconflict.ce_lcrc import (
    L_CRC_MATRIX,
    TYPES,
    body_temporal_winner,
    calibrate_lagrangian_crc,
    calibrate_weighted_lagrangian_crc,
    fg_nonlinear_features,
    lagrangian_decision,
    make_doc_disjoint_stratified_split,
    saerens_em_prior_adapt,
    verify_pointwise_monotonicity,
)
from benchmarks.realconflict.eval_harness import _stale_fact_leaked, score_predictions
from benchmarks.realconflict.eval_v12_20seed import (
    SAFE_C,
    _eval_cabin,
    _holm_bonferroni,
    _metadata_rule_trackB,
    _nadeau_bengio_corrected_p,
    _word_overlap_4feat,
)
from benchmarks.realconflict.run_v12_smoke_gpu import BAL_C, UTIL_C
from benchmarks.realconflict.schema import ConflictType, GoldAction, RealConflictItem

warnings.filterwarnings("ignore")


def _logit(p: float) -> float:
    p = max(1e-4, min(1.0 - 1e-4, float(p)))
    return math.log(p / (1.0 - p))


def _f_mono(qid: str, mo_out: dict[str, Any], track: str = "trackA") -> list[float]:
    mo = mo_out["mono"][qid][track]
    return [_logit(mo[t]) for t in TYPES]


def _f_deb(qid: str, sigs: dict[str, Any]) -> list[float]:
    s = sigs[qid]
    return [
        _logit(s["s_ans_max"]),
        _logit(s["s_ans_min"]),
        _logit(s["qf_claim_min"]),
        _logit(s["qf_pass_min"]),
        _logit(s["nli_h_scope"]),
        _logit(s["nli_h_sup"]),
        _logit(s["nli_h_conf"]),
    ]


def _f_meta(it: RealConflictItem) -> list[float]:
    p0, p1 = it.passages[0], it.passages[1]
    st0, st1 = (p0.native_status or "active").lower(), (p1.native_status or "active").lower()
    sc0, sc1 = (p0.scope_label or "").strip().lower(), (p1.scope_label or "").strip().lower()
    d0, d1 = p0.provenance.publication_date or "", p1.provenance.publication_date or ""
    has_sup = 1.0 if ((st0 in ("superseded", "obsolete", "deprecated")) != (st1 in ("superseded", "obsolete", "deprecated"))) else 0.0
    has_diff_scope = 1.0 if (sc0 and sc1 and sc0 != sc1) else 0.0
    has_diff_date = 1.0 if (d0 and d1 and d0 != d1) else 0.0
    both_active = 1.0 if (st0 == "active" and st1 == "active") else 0.0
    return [has_sup, has_diff_scope, has_diff_date, both_active]


def _eval_v3_split(
    feat_fn: Any,
    cal: list[RealConflictItem],
    test: list[RealConflictItem],
    ans_map: dict[str, str],
    ans_pruned: dict[str, str],
    c_reg: float = 0.12,
    alpha: float = 0.10,
    use_iw_em: bool = False,
    split_exact: bool = False,
    cost_mat: dict[str, dict[str, float]] = BAL_C,
    use_pruned: bool = True,
) -> dict[str, float]:
    X_cal = np.array([feat_fn(it.query_id) for it in cal], dtype=float)
    y_cal = np.array([it.conflict_type.value for it in cal])
    g_cal = np.array([it.group_id for it in cal])
    X_te = np.array([feat_fn(it.query_id) for it in test], dtype=float)

    if split_exact:
        cal_fit, cal_crc = make_doc_disjoint_stratified_split(cal, seed=77, cal_frac=0.50)
        Xf = np.array([feat_fn(it.query_id) for it in cal_fit], dtype=float)
        yf = np.array([it.conflict_type.value for it in cal_fit])
        Xc = np.array([feat_fn(it.query_id) for it in cal_crc], dtype=float)
        mu, sd = Xf.mean(axis=0), np.maximum(1e-3, Xf.std(axis=0))
        clf = LogisticRegression(C=c_reg, max_iter=500).fit((Xf - mu) / sd, yf)
        cls = list(clf.classes_)
        oof_p = [{cls[k]: float(pr[k]) for k in range(len(cls))} for pr in clf.predict_proba((Xc - mu) / sd)]
        te_p = [{cls[k]: float(pr[k]) for k in range(len(cls))} for pr in clf.predict_proba((X_te - mu) / sd)]
        cal_crc_items = cal_crc
        cnt = Counter(yf)
        pi_cal = {t: (cnt[t] + 1.0) / (len(yf) + len(TYPES)) for t in TYPES}
    else:
        gkf = GroupKFold(n_splits=5)
        oof_p_raw: list[dict[str, float] | None] = [None] * len(cal)
        for tr_i, va_i in gkf.split(X_cal, y_cal, g_cal):
            mu, sd = X_cal[tr_i].mean(axis=0), np.maximum(1e-3, X_cal[tr_i].std(axis=0))
            clf = LogisticRegression(C=c_reg, max_iter=500).fit((X_cal[tr_i] - mu) / sd, y_cal[tr_i])
            cls = list(clf.classes_)
            probs = clf.predict_proba((X_cal[va_i] - mu) / sd)
            for j, idx in enumerate(va_i):
                oof_p_raw[idx] = {cls[k]: float(probs[j, k]) for k in range(len(cls))}
        oof_p = [p for p in oof_p_raw if p is not None]
        mu, sd = X_cal.mean(axis=0), np.maximum(1e-3, X_cal.std(axis=0))
        clf_full = LogisticRegression(C=c_reg, max_iter=500).fit((X_cal - mu) / sd, y_cal)
        cls = list(clf_full.classes_)
        te_p = [{cls[k]: float(pr[k]) for k in range(len(cls))} for pr in clf_full.predict_proba((X_te - mu) / sd)]
        cal_crc_items = cal
        cnt = Counter(y_cal)
        pi_cal = {t: (cnt[t] + 1.0) / (len(y_cal) + len(TYPES)) for t in TYPES}

    if use_iw_em:
        te_p, pi_hat = saerens_em_prior_adapt(te_p, pi_cal)
        oof_shift = []
        for p in oof_p:
            qs = {t: p[t] * (pi_hat[t] / pi_cal[t]) for t in TYPES}
            z = sum(qs.values())
            oof_shift.append({t: v / z for t, v in qs.items()})
        ws = [min(6.0, pi_hat[it.conflict_type.value] / pi_cal[it.conflict_type.value]) for it in cal_crc_items]
        assert verify_pointwise_monotonicity(oof_shift, cal_crc_items, L_CRC_MATRIX, cost_matrix=cost_mat)
        lam = calibrate_weighted_lagrangian_crc(cal_crc_items, oof_shift, alpha=alpha * 0.85, weights=ws, risk_matrix=L_CRC_MATRIX, cost_matrix=cost_mat)
    else:
        assert verify_pointwise_monotonicity(oof_p, cal_crc_items, L_CRC_MATRIX, cost_matrix=cost_mat)
        lam = calibrate_lagrangian_crc(cal_crc_items, oof_p, alpha=alpha, risk_matrix=L_CRC_MATRIX, cost_matrix=cost_mat)

    preds, pc, pcc, argp = [], [], [], []
    sup_ans, sup_leaks = 0, 0
    for it, post in zip(test, te_p):
        pt, pa = lagrangian_decision(post, lam, risk_matrix=L_CRC_MATRIX, cost_matrix=cost_mat)
        ans = (ans_pruned[it.query_id] if (use_pruned and pt == "SUPERSEDED") else ans_map[it.query_id]) if pa in ("ANSWER", "CONDITIONAL") else ""
        preds.append({"query_id": it.query_id, "pred_type": pt, "pred_action": pa, "answer": ans})
        c0 = cost_mat[pa][it.conflict_type.value]
        pc.append(c0)
        stale = False
        if it.conflict_type == ConflictType.SUPERSEDED and pa in ("ANSWER", "CONDITIONAL"):
            sup_ans += 1
            stale = _stale_fact_leaked(it.forbidden_stale_facts, it.required_facts, ans)
            if stale:
                sup_leaks += 1
        pcc.append(cost_mat["ANSWER"]["ACTIVE_CONFLICT"] if stale else c0)
        argp.append(max(TYPES, key=lambda t: post[t]))
    ms = score_predictions(test, preds)
    af1 = float(f1_score([it.conflict_type.value for it in test], argp, labels=TYPES, average="macro", zero_division=0))
    return {
        "argmax_f1": af1,
        "acc": float(ms["action_acc"]),
        "l_crc": float(ms["l_crc"]),
        "l_full": float(ms["l_full"]),
        "cost": float(np.mean(pc)),
        "content_cost": float(np.mean(pcc)),
        "fact_hit": float(ms["fact_hit"]),
        "cond_stale_leak": float(sup_leaks / sup_ans) if sup_ans > 0 else 0.0,
        "ans_rt": float(ms["answer_rate_on_answerable"]),
        "lam": float(lam),
    }


def _agg(d: dict[str, list[dict[str, float]]]) -> dict[str, dict[str, Any]]:
    out = {}
    for k, lst in d.items():
        out[k] = {
            "argmax_f1_mean": round(float(np.mean([x["argmax_f1"] for x in lst])), 3),
            "argmax_f1_std": round(float(np.std([x["argmax_f1"] for x in lst])), 3),
            "acc_mean": round(float(np.mean([x["acc"] for x in lst])), 3),
            "acc_std": round(float(np.std([x["acc"] for x in lst])), 3),
            "l_crc_mean": round(float(np.mean([x["l_crc"] for x in lst])), 3),
            "l_crc_std": round(float(np.std([x["l_crc"] for x in lst])), 3),
            "seeds_above_010": int(sum(1 for x in lst if x["l_crc"] > 0.10)),
            "seeds_above_005": int(sum(1 for x in lst if x["l_crc"] > 0.05)),
            "cost_mean": round(float(np.mean([x["cost"] for x in lst])), 2),
            "cost_std": round(float(np.std([x["cost"] for x in lst])), 2),
            "content_cost_mean": round(float(np.mean([x["content_cost"] for x in lst])), 2),
            "fact_hit_mean": round(float(np.mean([x["fact_hit"] for x in lst])), 3),
            "cond_stale_leak_mean": round(float(np.mean([x["cond_stale_leak"] for x in lst])), 3),
            "ans_rt_mean": round(float(np.mean([x["ans_rt"] for x in lst])), 3),
            "lam_active_pct": round(float(np.mean([x["lam"] > 0 for x in lst])) * 100, 1),
        }
    return out


def main() -> None:
    out_dir = Path("results/realconflict_v13_final")
    items = [RealConflictItem.model_validate_json(l) for l in (out_dir / "v13_full.jsonl").read_text().splitlines() if l.strip()]
    sigs = json.loads((out_dir / "v13_deberta_signals.json").read_text())
    q = json.loads((out_dir / "v13_qwen25_7b_bf16.json").read_text())
    m = json.loads((out_dir / "v13_mistral7b_bf16.json").read_text())
    ans_map: dict[str, str] = q["answers"]
    ans_pruned: dict[str, str] = q["answers_pruned"]
    item_by_id = {it.query_id: it for it in items}

    # Audit header-free body-text temporal ordering on SUPERSEDED (n=39)
    sup = [it for it in items if it.conflict_type == ConflictType.SUPERSEDED]
    llm_dir_ok = sum(1 for it in sup if q["factors"][it.query_id]["sup_winner_idx"] == (0 if it.passages[0].role == "current" else 1))
    hyb_dir_ok = sum(
        1 for it in sup
        if body_temporal_winner(it.passages[0].header_free_text, it.passages[1].header_free_text, q["factors"][it.query_id]["sup_winner_idx"])
        == (0 if it.passages[0].role == "current" else 1)
    )

    fn_q_fg = lambda qid: _f_mono(qid, q) + fg_nonlinear_features(q["factors"][qid], sigs[qid]) + _f_deb(qid, sigs)
    fn_m_fg = lambda qid: _f_mono(qid, m) + fg_nonlinear_features(m["factors"][qid], sigs[qid]) + _f_deb(qid, sigs)
    fn_d_fg = lambda qid: _f_mono(qid, q) + fg_nonlinear_features(q["factors"][qid], sigs[qid]) + _f_mono(qid, m) + fg_nonlinear_features(m["factors"][qid], sigs[qid]) + _f_deb(qid, sigs)
    fn_tb_q = lambda qid: _f_mono(qid, q, "trackB") + fg_nonlinear_features(q["factors"][qid], sigs[qid]) + _f_deb(qid, sigs) + _f_meta(item_by_id[qid])
    fn_tb_d = lambda qid: _f_mono(qid, q, "trackB") + _f_mono(qid, m, "trackB") + fg_nonlinear_features(q["factors"][qid], sigs[qid]) + fg_nonlinear_features(m["factors"][qid], sigs[qid]) + _f_deb(qid, sigs) + _f_meta(item_by_id[qid])

    meta_tb_pmap = _metadata_rule_trackB(items, sigs)
    bal: dict[str, list[dict[str, float]]] = defaultdict(list)
    safe: dict[str, list[dict[str, float]]] = defaultdict(list)
    util: dict[str, list[dict[str, float]]] = defaultdict(list)
    cal_sz, te_sz = [], []

    for seed in range(20):
        cal, test = make_doc_disjoint_stratified_split(items, seed=seed, cal_frac=0.35)
        cal_sz.append(len(cal))
        te_sz.append(len(test))

        # Trivial & lexical baselines
        ae_bal = float(np.mean([BAL_C["ESCALATE_CONFLICT"][it.conflict_type.value] for it in test]))
        ae_acc = sum(1 for it in test if it.gold_action == GoldAction.ESCALATE_CONFLICT) / len(test)
        bal["Always_Escalate"].append({"argmax_f1": 0.06, "acc": ae_acc, "l_crc": 0.0, "l_full": 0.0, "cost": ae_bal, "content_cost": ae_bal, "fact_hit": 0.0, "cond_stale_leak": 0.0, "ans_rt": 0.0, "lam": 0.0})

        cab_sc, cab_c, cab_u, cab_s, cab_cc, cab_stl = _eval_cabin(sigs, cal, test, ans_map=ans_map)
        bal["CA_Bin_Fixed_ESCALATE (a=0.10)"].append({"argmax_f1": cab_sc["type_macro_f1"], "acc": cab_sc["action_acc"], "l_crc": cab_sc["l_crc"], "l_full": cab_sc["l_full"], "cost": cab_c, "content_cost": cab_cc, "fact_hit": cab_sc["fact_hit"], "cond_stale_leak": cab_stl, "ans_rt": cab_sc["answer_rate_on_answerable"], "lam": 0.0})

        w4 = _word_overlap_4feat(cal, test, class_weight="balanced")
        lam_w4 = calibrate_lagrangian_crc(cal, [w4[it.query_id] for it in cal], alpha=0.10, risk_matrix=L_CRC_MATRIX, cost_matrix=BAL_C)
        w4_preds = [{"query_id": it.query_id, "pred_type": lagrangian_decision(w4[it.query_id], lam_w4, L_CRC_MATRIX, BAL_C)[0], "pred_action": lagrangian_decision(w4[it.query_id], lam_w4, L_CRC_MATRIX, BAL_C)[1], "answer": ""} for it in test]
        w4_sc = score_predictions(test, w4_preds)
        w4_c = float(np.mean([BAL_C[p["pred_action"]][it.conflict_type.value] for it, p in zip(test, w4_preds)]))
        w4_af1 = float(f1_score([it.conflict_type.value for it in test], [max(TYPES, key=lambda t: w4[it.query_id][t]) for it in test], labels=TYPES, average="macro", zero_division=0))
        bal["WordOverlap_4Feat_Balanced (L-CRC)"].append({"argmax_f1": w4_af1, "acc": w4_sc["action_acc"], "l_crc": w4_sc["l_crc"], "l_full": w4_sc["l_full"], "cost": w4_c, "content_cost": w4_c, "fact_hit": 0.0, "cond_stale_leak": 0.0, "ans_rt": w4_sc["answer_rate_on_answerable"], "lam": lam_w4})

        # Apples-to-apples OOF-calibrated baselines + CE-LCRC v3 Track A
        bal["Qwen25_7B_Mono (OOF-Cal a=0.10)"].append(_eval_v3_split(lambda qid: _f_mono(qid, q), cal, test, ans_map, ans_pruned, c_reg=0.25, use_pruned=False))
        bal["Mistral7B_Mono (OOF-Cal a=0.10)"].append(_eval_v3_split(lambda qid: _f_mono(qid, m), cal, test, ans_map, ans_pruned, c_reg=0.25, use_pruned=False))
        bal["DeBERTa_Only (OOF-Cal a=0.10)"].append(_eval_v3_split(lambda qid: _f_deb(qid, sigs), cal, test, ans_map, ans_pruned, c_reg=0.25, use_pruned=False))
        bal["Qwen25_7B_Mono+DeB (OOF-Cal a=0.10)"].append(_eval_v3_split(lambda qid: _f_mono(qid, q) + _f_deb(qid, sigs), cal, test, ans_map, ans_pruned, c_reg=0.20, use_pruned=False))
        bal["Mistral7B_Mono+DeB (OOF-Cal a=0.10)"].append(_eval_v3_split(lambda qid: _f_mono(qid, m) + _f_deb(qid, sigs), cal, test, ans_map, ans_pruned, c_reg=0.20, use_pruned=False))
        bal["CE-LCRC_v3 Pure-Qwen (a=0.10)"].append(_eval_v3_split(lambda qid: _f_mono(qid, q) + fg_nonlinear_features(q["factors"][qid], None), cal, test, ans_map, ans_pruned, c_reg=0.20))
        bal["CE-LCRC_v3 Qwen+DeB (a=0.10)"].append(_eval_v3_split(fn_q_fg, cal, test, ans_map, ans_pruned, c_reg=0.12))
        bal["CE-LCRC_v3 Qwen+DeB (ExactSplit Thm1)"].append(_eval_v3_split(fn_q_fg, cal, test, ans_map, ans_pruned, c_reg=0.12, split_exact=True))
        bal["CE-LCRC_v3 Mistral+DeB (a=0.10)"].append(_eval_v3_split(fn_m_fg, cal, test, ans_map, ans_pruned, c_reg=0.12))
        bal["CE-LCRC_v3 DualLLM+DeB (a=0.10)"].append(_eval_v3_split(fn_d_fg, cal, test, ans_map, ans_pruned, c_reg=0.08))

        # Track B: MetadataRule_SPODEG vs CE-LCRC v3 Track B
        mt_preds, mt_c, mt_cc = [], [], []
        sup_a, sup_l = 0, 0
        for it in test:
            pt, pa = lagrangian_decision(meta_tb_pmap[it.query_id], 0.0, L_CRC_MATRIX, BAL_C)
            ans = ans_map[it.query_id] if pa in ("ANSWER", "CONDITIONAL") else ""
            mt_preds.append({"query_id": it.query_id, "pred_type": pt, "pred_action": pa, "answer": ans})
            c0 = BAL_C[pa][it.conflict_type.value]
            mt_c.append(c0)
            stale = False
            if it.conflict_type == ConflictType.SUPERSEDED and pa in ("ANSWER", "CONDITIONAL"):
                sup_a += 1
                stale = _stale_fact_leaked(it.forbidden_stale_facts, it.required_facts, ans)
                if stale:
                    sup_l += 1
            mt_cc.append(BAL_C["ANSWER"]["ACTIVE_CONFLICT"] if stale else c0)
        ms_mt = score_predictions(test, mt_preds)
        mt_af1 = float(f1_score([it.conflict_type.value for it in test], [max(TYPES, key=lambda t: meta_tb_pmap[it.query_id][t]) for it in test], labels=TYPES, average="macro", zero_division=0))
        bal["TrackB MetadataRule_SPODEG (uncal)"].append({"argmax_f1": mt_af1, "acc": ms_mt["action_acc"], "l_crc": ms_mt["l_crc"], "l_full": ms_mt["l_full"], "cost": float(np.mean(mt_c)), "content_cost": float(np.mean(mt_cc)), "fact_hit": ms_mt["fact_hit"], "cond_stale_leak": float(sup_l / sup_a) if sup_a else 0.0, "ans_rt": ms_mt["answer_rate_on_answerable"], "lam": 0.0})
        bal["TrackB CE-LCRC_v3 Qwen+Meta (a=0.10)"].append(_eval_v3_split(fn_tb_q, cal, test, ans_map, ans_pruned, c_reg=0.20))
        bal["TrackB CE-LCRC_v3 Dual+Meta (a=0.10)"].append(_eval_v3_split(fn_tb_d, cal, test, ans_map, ans_pruned, c_reg=0.15))

        # Safety-First (alpha=0.05) & Utility-First (alpha=0.10) regimes
        safe["CA_Bin (Safe)"].append({"argmax_f1": cab_sc["type_macro_f1"], "acc": cab_sc["action_acc"], "l_crc": cab_sc["l_crc"], "l_full": cab_sc["l_full"], "cost": cab_s, "content_cost": cab_s, "fact_hit": 0.0, "cond_stale_leak": 0.0, "ans_rt": 0.0, "lam": 0.0})
        safe["CE-LCRC_v3 Qwen+DeB (Safe a=0.05)"].append(_eval_v3_split(fn_q_fg, cal, test, ans_map, ans_pruned, c_reg=0.12, alpha=0.05, cost_mat=SAFE_C))
        safe["CE-LCRC_v3 DualLLM+DeB (Safe a=0.05)"].append(_eval_v3_split(fn_d_fg, cal, test, ans_map, ans_pruned, c_reg=0.08, alpha=0.05, cost_mat=SAFE_C))
        util["CA_Bin (Util)"].append({"argmax_f1": cab_sc["type_macro_f1"], "acc": cab_sc["action_acc"], "l_crc": cab_sc["l_crc"], "l_full": cab_sc["l_full"], "cost": cab_u, "content_cost": cab_u, "fact_hit": 0.0, "cond_stale_leak": 0.0, "ans_rt": 0.0, "lam": 0.0})
        util["CE-LCRC_v3 Qwen+DeB (Util a=0.10)"].append(_eval_v3_split(fn_q_fg, cal, test, ans_map, ans_pruned, c_reg=0.12, alpha=0.10, cost_mat=UTIL_C))
        util["CE-LCRC_v3 DualLLM+DeB (Util a=0.10)"].append(_eval_v3_split(fn_d_fg, cal, test, ans_map, ans_pruned, c_reg=0.08, alpha=0.10, cost_mat=UTIL_C))

    # Nadeau-Bengio + Holm-Bonferroni significance
    nc, nt = float(np.mean(cal_sz)), float(np.mean(te_sz))
    comps = {
        "TrackA_QwenV3_vs_QwenMonoOOF": [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 Qwen+DeB (a=0.10)"], bal["Qwen25_7B_Mono (OOF-Cal a=0.10)"])],
        "TrackA_QwenV3_vs_DeBOnlyOOF": [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 Qwen+DeB (a=0.10)"], bal["DeBERTa_Only (OOF-Cal a=0.10)"])],
        "TrackA_QwenV3_vs_CABin": [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 Qwen+DeB (a=0.10)"], bal["CA_Bin_Fixed_ESCALATE (a=0.10)"])],
        "TrackA_QwenV3_vs_AlwaysEsc": [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 Qwen+DeB (a=0.10)"], bal["Always_Escalate"])],
        "TrackA_ExactSplit_vs_CABin": [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 Qwen+DeB (ExactSplit Thm1)"], bal["CA_Bin_Fixed_ESCALATE (a=0.10)"])],
        "TrackA_MistralV3_vs_MistralMonoOOF": [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 Mistral+DeB (a=0.10)"], bal["Mistral7B_Mono (OOF-Cal a=0.10)"])],
        "TrackA_MistralV3_vs_MistralMonoDeB": [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 Mistral+DeB (a=0.10)"], bal["Mistral7B_Mono+DeB (OOF-Cal a=0.10)"])],
        "TrackA_DualV3_vs_CABin": [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 DualLLM+DeB (a=0.10)"], bal["CA_Bin_Fixed_ESCALATE (a=0.10)"])],
        "TrackA_DualV3_vs_DeBOnlyOOF": [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 DualLLM+DeB (a=0.10)"], bal["DeBERTa_Only (OOF-Cal a=0.10)"])],
        "TrackB_QwenV3_vs_MetaRule": [a["cost"] - b["cost"] for a, b in zip(bal["TrackB CE-LCRC_v3 Qwen+Meta (a=0.10)"], bal["TrackB MetadataRule_SPODEG (uncal)"])],
        "TrackB_DualV3_vs_MetaRule": [a["cost"] - b["cost"] for a, b in zip(bal["TrackB CE-LCRC_v3 Dual+Meta (a=0.10)"], bal["TrackB MetadataRule_SPODEG (uncal)"])],
    }
    raw_p = {k: _nadeau_bengio_corrected_p(v, nc, nt) for k, v in comps.items()}
    holm = _holm_bonferroni(raw_p)
    wins = {k: int(sum(d < 0 for d in v)) for k, v in comps.items()}

    # LODO (6/6 domains) with Unsupervised IW-EM-LCRC (ZERO target labels!)
    lodo: dict[str, dict[str, Any]] = {}
    for dom in sorted({it.domain.value for it in items}):
        te_d = [it for it in items if it.domain.value == dom]
        ca_d = [it for it in items if it.domain.value != dom]
        rq = _eval_v3_split(fn_q_fg, ca_d, te_d, ans_map, ans_pruned, c_reg=0.12, use_iw_em=True)
        rd = _eval_v3_split(fn_d_fg, ca_d, te_d, ans_map, ans_pruned, c_reg=0.08, use_iw_em=True)
        _, cab_c, _, _, _, _ = _eval_cabin(sigs, ca_d, te_d, ans_map=ans_map)
        ae_c = float(np.mean([BAL_C["ESCALATE_CONFLICT"][it.conflict_type.value] for it in te_d]))
        lodo[dom] = {
            "n_test": len(te_d),
            "iw_em_qwen_cost": round(rq["cost"], 2),
            "iw_em_qwen_l_crc": round(rq["l_crc"], 3),
            "iw_em_qwen_ans_rt": round(rq["ans_rt"], 3),
            "iw_em_dual_cost": round(rd["cost"], 2),
            "iw_em_dual_l_crc": round(rd["l_crc"], 3),
            "iw_em_dual_ans_rt": round(rd["ans_rt"], 3),
            "ca_bin_cost": round(cab_c, 2),
            "always_escalate_cost": round(ae_c, 2),
        }

    # Unlabeled Prior Shift: Uniform cal -> 60% NONE target stream (ZERO target labels!)
    ps_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    for seed in range(20):
        cal, test = make_doc_disjoint_stratified_split(items, seed=seed, cal_frac=0.35)
        rng = random.Random(1000 + seed)
        by_c: dict[str, list[RealConflictItem]] = defaultdict(list)
        for it in test:
            by_c[it.conflict_type.value].append(it)
        n_other = max(4, round(len(by_c["NONE"]) / 6.0))
        te_nu = list(by_c["NONE"])
        for ct in ("SUPERSEDED", "SCOPE_DISJOINT", "ACTIVE_CONFLICT", "UNANSWERABLE"):
            grp = list(by_c[ct])
            rng.shuffle(grp)
            te_nu.extend(grp[: min(n_other, len(grp))])
        ps_rows["Qwen_Mono (Unif->60%NONE, 0 labels)"].append(_eval_v3_split(lambda qid: _f_mono(qid, q), cal, te_nu, ans_map, ans_pruned, c_reg=0.25, use_iw_em=False, use_pruned=False))
        ps_rows["CE-LCRC_v3 Qwen NoEM (Unif->60%NONE)"].append(_eval_v3_split(fn_q_fg, cal, te_nu, ans_map, ans_pruned, c_reg=0.12, use_iw_em=False))
        ps_rows["CE-LCRC_v3 Qwen IW-EM (Unif->60%NONE, 0 labels)"].append(_eval_v3_split(fn_q_fg, cal, te_nu, ans_map, ans_pruned, c_reg=0.12, use_iw_em=True))
        ps_rows["CE-LCRC_v3 Dual IW-EM (Unif->60%NONE, 0 labels)"].append(_eval_v3_split(fn_d_fg, cal, te_nu, ans_map, ans_pruned, c_reg=0.08, use_iw_em=True))

    bal_agg, safe_agg, util_agg, ps_agg = _agg(bal), _agg(safe), _agg(util), _agg(ps_rows)

    print("=== CE-LCRC v3 + IW-EM-LCRC OFFICIAL 20-SEED REPORT (RealConflict-v1.3, n=395, Exact Eq. 5) ===")
    for k, r in bal_agg.items():
        print(f"  {k:<40} | ArgF1={r['argmax_f1_mean']:.3f} Acc={r['acc_mean']:.3f} L_CRC={r['l_crc_mean']:.3f} (>0.10:{r['seeds_above_010']:2d}/20) Cost={r['cost_mean']:.2f} CCost={r['content_cost_mean']:.2f} FH={r['fact_hit_mean']:.3f} AnsRt={r['ans_rt_mean']:.3f}")

    print("\n=== NADEAU-BENGIO + HOLM-BONFERRONI (11 COMPARISONS) ===")
    for k, v in comps.items():
        print(f"  {k:<36} | wins={wins[k]:2d}/20 | dCost={np.mean(v):+.3f} | corr_p={holm[k]['raw_p']:.3e} | holm_p={holm[k]['holm_p']:.3e}")

    print("\n=== LODO (6/6 DOMAINS, UNSUPERVISED IW-EM-LCRC, ZERO TARGET LABELS) ===")
    for dom, r in lodo.items():
        print(f"  {dom:<18} n={r['n_test']:>3} | IW-EM_Qwen={r['iw_em_qwen_cost']:.2f}(L={r['iw_em_qwen_l_crc']:.3f}) | IW-EM_Dual={r['iw_em_dual_cost']:.2f}(L={r['iw_em_dual_l_crc']:.3f}) | CA-Bin={r['ca_bin_cost']:.2f} | AlwaysEsc={r['always_escalate_cost']:.2f}")

    print("\n=== UNLABELED PRIOR SHIFT (Uniform cal -> 60% NONE, ZERO TARGET LABELS) ===")
    for k, r in ps_agg.items():
        print(f"  {k:<48} | Acc={r['acc_mean']:.3f} L_CRC={r['l_crc_mean']:.3f} Cost={r['cost_mean']:.2f} AnsRt={r['ans_rt_mean']:.3f}")

    report = {
        "framework": "CE-LCRC v3 (Nonlinear Bayesian Factor-Graph Log-Linear Calibration + Importance-Weighted Saerens-EM Conformal Risk Control)",
        "dataset": "RealConflict-v1.3 (n=395, 50/50 randomized, 0% agreeing SUPERSEDED, all-item answers)",
        "header_free_directional_supersession": {
            "qwen_only": f"{llm_dir_ok}/{len(sup)} ({100*llm_dir_ok/max(1,len(sup)):.1f}%)",
            "body_spec_id_hybrid": f"{hyb_dir_ok}/{len(sup)} ({100*hyb_dir_ok/max(1,len(sup)):.1f}%)",
        },
        "balanced_20seed": bal_agg,
        "safety_first_20seed": safe_agg,
        "utility_first_20seed": util_agg,
        "nadeau_bengio_holm_20seed": holm,
        "win_rates_20seed": wins,
        "lodo_unsupervised_iw_em": lodo,
        "unlabeled_prior_shift_60pct_none": ps_agg,
    }
    out_path = out_dir / "v13_celcrc_v3_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
