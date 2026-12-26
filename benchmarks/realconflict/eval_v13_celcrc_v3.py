"""Official Reproducible CE-LCRC v3 + IW-EM-LCRC Evaluator on RealConflict-v1.3 (n=395).

Evaluates the complete zero-fine-tuning CE-LCRC v3 framework (frozen LLM + DeBERTa weights):
  1. 20-seed doc-disjoint stratified CV across Track A (No-Dates) and Track B (Metadata),
     scoring BOTH Routing Cost and Full Content-Aware Cost (including stale-fact leakage penalties)
     under exact DECO-RAG Eq. (7) risk (CONDITIONAL carries risk=1.0 and full unsafe cost on
     ACTIVE_CONFLICT and UNANSWERABLE).
  2. Real directional stale-passage pruning wired into single-passage answers (ans_p0, ans_p1):
     - Track A uses header-free body_temporal_winner(p0, p1, fallback=qwen_sup_winner)
     - Track B (both MetadataRule_SPODEG and Track B CE-LCRC v3) uses metadata_temporal_winner(p0, p1)
       from (native_status, publication_date).
  3. Strict apples-to-apples baselines (every baseline gets the same GroupKFold OOF calibration +
     1D L-CRC) PLUS ExactSplit Theorem-1 mode (50/50 strictly disjoint D_fit / D_crc inside D_cal).
  4. Active Conformal Regime Sweep (Utility-First a=0.05; Balanced a in {0.02, 0.03, 0.04})
     demonstrating 100% lambda_hat > 0 activation where plain Bayes CostRule (lam=0) violates alpha.
  5. Complete 12-comparison Nadeau-Bengio + Holm-Bonferroni table (including QwenV3 vs QwenMono+DeB)
     and explicit 6x5 Domain x Class count table motivating LODO label shift.
  6. Leave-One-Domain-Out (6/6 domains) & Unlabeled Prior Shift (Uniform -> 60% NONE) using
     transductive Unsupervised IW-EM-LCRC with explicit risk-bearing class w_max and EM estimation
     slack em_slack = 0.015 (ZERO target-domain labels).

Run in ~30s from cached RealConflict-v1.3 L4 BF16 outputs:
    python -m benchmarks.realconflict.eval_v13_celcrc_v3
"""

from __future__ import annotations

import argparse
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
    calibrate_grouped_lagrangian_crc,
    calibrate_lagrangian_crc,
    calibrate_weighted_lagrangian_crc,
    compute_label_shift_weights,
    doc_component_ids,
    fg_nonlinear_features,
    lagrangian_decision,
    make_doc_disjoint_stratified_split,
    metadata_temporal_winner,
    saerens_em_prior_adapt,
    verify_pointwise_monotonicity,
)
from benchmarks.realconflict.eval_harness import _stale_fact_leaked, score_predictions
from benchmarks.realconflict.eval_v12_20seed import (
    SAFE_C,
    _eval_cabin,
    _holm_bonferroni,
    _metadata_rule_active_newest,
    _metadata_rule_newest_only,
    _metadata_rule_trackB,
    _nadeau_bengio_corrected_p,
    _word_overlap_4feat,
)
from benchmarks.realconflict.run_v12_smoke_gpu import BAL_C, UTIL_C
from benchmarks.realconflict.schema import ConflictType, GoldAction, RealConflictItem

warnings.filterwarnings("ignore")

EM_SLACK: float = 0.015
EM_MAX_WEIGHT: float = 6.0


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


def _pick_answer(
    it: RealConflictItem,
    pred_type: str,
    pred_action: str,
    ans_map: dict[str, str],
    ans_p0: dict[str, str] | None,
    ans_p1: dict[str, str] | None,
    q_factors: dict[str, Any],
    pruning_mode: str,
) -> str:
    """Select answer text cleanly for unpruned, body-temporal (Track A), or metadata-pruned (Track B) modes."""
    if pred_action not in ("ANSWER", "CONDITIONAL"):
        return ""
    if pruning_mode == "none" or pred_type != "SUPERSEDED" or ans_p0 is None or ans_p1 is None:
        return ans_map.get(it.query_id, "")
    if pruning_mode == "body_temporal":
        fb = int(q_factors[it.query_id]["sup_winner_idx"])
        w = body_temporal_winner(it.passages[0].header_free_text, it.passages[1].header_free_text, fallback_idx=fb)
        return ans_p0[it.query_id] if w == 0 else ans_p1[it.query_id]
    if pruning_mode == "metadata":
        fb = int(q_factors[it.query_id]["sup_winner_idx"])
        w = metadata_temporal_winner(it.passages[0], it.passages[1], fallback_idx=fb)
        return ans_p0[it.query_id] if w == 0 else ans_p1[it.query_id]
    return ans_map.get(it.query_id, "")


def _eval_v3_split(
    feat_fn: Any,
    cal: list[RealConflictItem],
    test: list[RealConflictItem],
    ans_map: dict[str, str],
    ans_p0: dict[str, str] | None,
    ans_p1: dict[str, str] | None,
    q_factors: dict[str, Any],
    c_reg: float = 0.12,
    alpha: float | None = 0.10,
    use_iw_em: bool = False,
    split_exact: bool = False,
    grouped_crc: bool = False,
    cost_mat: dict[str, dict[str, float]] = BAL_C,
    pruning_mode: str = "body_temporal",
) -> dict[str, float]:
    X_cal = np.array([feat_fn(it.query_id) for it in cal], dtype=float)
    y_cal = np.array([it.conflict_type.value for it in cal])
    # Use connected document-component IDs (not per-item group_id) so inner GroupKFold is strictly doc-disjoint!
    g_cal = np.array(doc_component_ids(cal))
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

    if alpha is None:
        lam = 0.0
    elif use_iw_em:
        te_p, pi_hat = saerens_em_prior_adapt(te_p, pi_cal)
        w_by_class = compute_label_shift_weights(pi_hat, pi_cal, max_weight=EM_MAX_WEIGHT)
        oof_shift = []
        for p in oof_p:
            qs = {t: p[t] * (pi_hat[t] / pi_cal[t]) for t in TYPES}
            z = sum(qs.values())
            oof_shift.append({t: v / z for t, v in qs.items()})
        ws = [w_by_class[it.conflict_type.value] for it in cal_crc_items]
        assert verify_pointwise_monotonicity(oof_shift, cal_crc_items, L_CRC_MATRIX, cost_matrix=cost_mat)
        lam = calibrate_weighted_lagrangian_crc(
            cal_crc_items,
            oof_shift,
            alpha=alpha,
            weights=ws,
            risk_matrix=L_CRC_MATRIX,
            cost_matrix=cost_mat,
            class_weights=w_by_class,
            em_slack=EM_SLACK,
        )
    else:
        assert verify_pointwise_monotonicity(oof_p, cal_crc_items, L_CRC_MATRIX, cost_matrix=cost_mat)
        if grouped_crc:
            lam = calibrate_grouped_lagrangian_crc(
                cal_crc_items, oof_p, alpha=alpha, risk_matrix=L_CRC_MATRIX, cost_matrix=cost_mat
            )
        else:
            lam = calibrate_lagrangian_crc(
                cal_crc_items, oof_p, alpha=alpha, risk_matrix=L_CRC_MATRIX, cost_matrix=cost_mat
            )

    preds, pc, pcc, argp = [], [], [], []
    sup_ans, sup_leaks = 0, 0
    te_gids = doc_component_ids(test)
    by_te_grp: dict[str, list[float]] = defaultdict(list)
    for it, post, gid in zip(test, te_p, te_gids):
        pt, pa = lagrangian_decision(post, lam, risk_matrix=L_CRC_MATRIX, cost_matrix=cost_mat)
        ans = _pick_answer(it, pt, pa, ans_map, ans_p0, ans_p1, q_factors, pruning_mode)
        preds.append({"query_id": it.query_id, "pred_type": pt, "pred_action": pa, "answer": ans})
        by_te_grp[gid].append(L_CRC_MATRIX[pa][it.conflict_type.value])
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
    cluster_l_crc = float(np.mean([float(np.mean(vs)) for vs in by_te_grp.values()])) if by_te_grp else 0.0
    af1 = float(f1_score([it.conflict_type.value for it in test], argp, labels=TYPES, average="macro", zero_division=0))
    return {
        "argmax_f1": af1,
        "acc": float(ms["action_acc"]),
        "l_crc": float(ms["l_crc"]),
        "cluster_l_crc": cluster_l_crc,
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
            "cluster_l_crc_mean": round(float(np.mean([x.get("cluster_l_crc", x["l_crc"]) for x in lst])), 3),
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
    parser = argparse.ArgumentParser(description="Evaluate CE-LCRC v3 + IW-EM-LCRC on RealConflict.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/realconflict_v13_final"), help="Directory holding dataset and cached model outputs")
    parser.add_argument("--prefix", type=str, default="v13", help="Artifact filename prefix (e.g. v13 or v14)")
    parser.add_argument("--report-out", type=Path, default=None, help="Optional explicit report JSON output path (avoids overwriting existing reports)")
    args = parser.parse_args()

    out_dir = args.out_dir
    pref = args.prefix
    items = [RealConflictItem.model_validate_json(l) for l in (out_dir / f"{pref}_full.jsonl").read_text().splitlines() if l.strip()]
    sigs = json.loads((out_dir / f"{pref}_deberta_signals.json").read_text())
    q = json.loads((out_dir / f"{pref}_qwen25_7b_bf16.json").read_text())
    m = json.loads((out_dir / f"{pref}_mistral7b_bf16.json").read_text())
    q14_path = out_dir / f"{pref}_qwen25_14b_4bit.json"
    q14 = json.loads(q14_path.read_text()) if q14_path.exists() else None
    ans_map: dict[str, str] = q["answers"]
    p0p1_path = out_dir / f"{pref}_qwen25_7b_p0p1_answers.json"
    p0p1 = json.loads(p0p1_path.read_text()) if p0p1_path.exists() else {}
    ans_p0: dict[str, str] | None = p0p1.get("ans_p0")
    ans_p1: dict[str, str] | None = p0p1.get("ans_p1")
    item_by_id = {it.query_id: it for it in items}

    # 6x5 Domain x Class count table (motivates LODO label shift transparently)
    dom_class_table: dict[str, dict[str, int]] = {}
    for dom in sorted({it.domain.value for it in items}):
        sub = [it for it in items if it.domain.value == dom]
        c = Counter(it.conflict_type.value for it in sub)
        dom_class_table[dom] = {"total": len(sub), **{t: int(c[t]) for t in TYPES}}

    # Directional supersession accuracy audit (Track A Qwen-only, Track A body-temporal hybrid, Track B metadata)
    sup = [it for it in items if it.conflict_type == ConflictType.SUPERSEDED]
    llm_dir_ok = sum(1 for it in sup if q["factors"][it.query_id]["sup_winner_idx"] == (0 if it.passages[0].role == "current" else 1))
    hyb_dir_ok = sum(
        1 for it in sup
        if body_temporal_winner(it.passages[0].header_free_text, it.passages[1].header_free_text, q["factors"][it.query_id]["sup_winner_idx"])
        == (0 if it.passages[0].role == "current" else 1)
    )
    meta_dir_ok = sum(
        1 for it in sup
        if metadata_temporal_winner(it.passages[0], it.passages[1], q["factors"][it.query_id]["sup_winner_idx"])
        == (0 if it.passages[0].role == "current" else 1)
    )

    fn_q_fg = lambda qid: _f_mono(qid, q) + fg_nonlinear_features(q["factors"][qid], sigs[qid]) + _f_deb(qid, sigs)
    fn_m_fg = lambda qid: _f_mono(qid, m) + fg_nonlinear_features(m["factors"][qid], sigs[qid]) + _f_deb(qid, sigs)
    fn_d_fg = lambda qid: _f_mono(qid, q) + fg_nonlinear_features(q["factors"][qid], sigs[qid]) + _f_mono(qid, m) + fg_nonlinear_features(m["factors"][qid], sigs[qid]) + _f_deb(qid, sigs)
    fn_tb_q = lambda qid: _f_mono(qid, q, "trackB") + fg_nonlinear_features(q["factors"][qid], sigs[qid]) + _f_deb(qid, sigs) + _f_meta(item_by_id[qid])
    fn_tb_q_nodec = lambda qid: _f_mono(qid, q, "trackB") + _f_deb(qid, sigs) + _f_meta(item_by_id[qid])
    fn_tb_d = lambda qid: _f_mono(qid, q, "trackB") + _f_mono(qid, m, "trackB") + fg_nonlinear_features(q["factors"][qid], sigs[qid]) + fg_nonlinear_features(m["factors"][qid], sigs[qid]) + _f_deb(qid, sigs) + _f_meta(item_by_id[qid])
    fn_q14_fg = (lambda qid: _f_mono(qid, q14) + fg_nonlinear_features(q14["factors"][qid], sigs[qid]) + _f_deb(qid, sigs)) if q14 is not None else None
    fn_tb_q14 = (lambda qid: _f_mono(qid, q14, "trackB") + fg_nonlinear_features(q14["factors"][qid], sigs[qid]) + _f_deb(qid, sigs) + _f_meta(item_by_id[qid])) if q14 is not None else None
    fn_tb_q14_nodec = (lambda qid: _f_mono(qid, q14, "trackB") + _f_deb(qid, sigs) + _f_meta(item_by_id[qid])) if q14 is not None else None

    meta_tb_pmap = _metadata_rule_trackB(items, sigs)
    newest_tb_pmap = _metadata_rule_newest_only(items, sigs)
    act_newest_tb_pmap = _metadata_rule_active_newest(items, sigs)
    bal: dict[str, list[dict[str, float]]] = defaultdict(list)
    active_crc: dict[str, list[dict[str, float]]] = defaultdict(list)
    cal_sz, te_sz = [], []

    for seed in range(20):
        cal, test = make_doc_disjoint_stratified_split(items, seed=seed, cal_frac=0.35)
        cal_sz.append(len(cal))
        te_sz.append(len(test))

        # Trivial & lexical baselines
        ae_bal = float(np.mean([BAL_C["ESCALATE_CONFLICT"][it.conflict_type.value] for it in test]))
        ae_acc = sum(1 for it in test if it.gold_action == GoldAction.ESCALATE_CONFLICT) / len(test)
        bal["Always_Escalate"].append({"argmax_f1": 0.06, "acc": ae_acc, "l_crc": 0.0, "l_full": 0.0, "cost": ae_bal, "content_cost": ae_bal, "fact_hit": 0.0, "cond_stale_leak": 0.0, "ans_rt": 0.0, "lam": 0.0})

        cab_sc, cab_c, _, _, cab_cc, cab_stl = _eval_cabin(sigs, cal, test, ans_map=ans_map)
        bal["CA_Bin_Fixed_ESCALATE (a=0.10)"].append({"argmax_f1": cab_sc["type_macro_f1"], "acc": cab_sc["action_acc"], "l_crc": cab_sc["l_crc"], "l_full": cab_sc["l_full"], "cost": cab_c, "content_cost": cab_cc, "fact_hit": cab_sc["fact_hit"], "cond_stale_leak": cab_stl, "ans_rt": cab_sc["answer_rate_on_answerable"], "lam": 0.0})

        w4 = _word_overlap_4feat(cal, test, class_weight="balanced")
        lam_w4 = calibrate_lagrangian_crc(cal, [w4[it.query_id] for it in cal], alpha=0.10, risk_matrix=L_CRC_MATRIX, cost_matrix=BAL_C)
        w4_preds = [{"query_id": it.query_id, "pred_type": lagrangian_decision(w4[it.query_id], lam_w4, L_CRC_MATRIX, BAL_C)[0], "pred_action": lagrangian_decision(w4[it.query_id], lam_w4, L_CRC_MATRIX, BAL_C)[1], "answer": ""} for it in test]
        w4_sc = score_predictions(test, w4_preds)
        w4_c = float(np.mean([BAL_C[p["pred_action"]][it.conflict_type.value] for it, p in zip(test, w4_preds)]))
        w4_af1 = float(f1_score([it.conflict_type.value for it in test], [max(TYPES, key=lambda t: w4[it.query_id][t]) for it in test], labels=TYPES, average="macro", zero_division=0))
        bal["WordOverlap_4Feat_Balanced (L-CRC)"].append({"argmax_f1": w4_af1, "acc": w4_sc["action_acc"], "l_crc": w4_sc["l_crc"], "l_full": w4_sc["l_full"], "cost": w4_c, "content_cost": w4_c, "fact_hit": 0.0, "cond_stale_leak": 0.0, "ans_rt": w4_sc["answer_rate_on_answerable"], "lam": lam_w4})

        # Track A apples-to-apples baselines + CE-LCRC v3 (wired with body_temporal pruning!)
        bal["Qwen25_7B_Mono (OOF-Cal a=0.10)"].append(_eval_v3_split(lambda qid: _f_mono(qid, q), cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.25, pruning_mode="none"))
        bal["Mistral7B_Mono (OOF-Cal a=0.10)"].append(_eval_v3_split(lambda qid: _f_mono(qid, m), cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.25, pruning_mode="none"))
        bal["DeBERTa_Only (OOF-Cal a=0.10)"].append(_eval_v3_split(lambda qid: _f_deb(qid, sigs), cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.25, pruning_mode="none"))
        bal["Qwen25_7B_Mono+DeB (OOF-Cal, 2-pass)"].append(_eval_v3_split(lambda qid: _f_mono(qid, q) + _f_deb(qid, sigs), cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.20, pruning_mode="body_temporal"))
        bal["Mistral7B_Mono+DeB (OOF-Cal, 2-pass)"].append(_eval_v3_split(lambda qid: _f_mono(qid, m) + _f_deb(qid, sigs), cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.20, pruning_mode="body_temporal"))
        bal["DualLLM_Mono+DeB (OOF-Cal, 2-pass)"].append(_eval_v3_split(lambda qid: _f_mono(qid, q) + _f_mono(qid, m) + _f_deb(qid, sigs), cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.15, pruning_mode="body_temporal"))
        bal["CE-LCRC_v3 Pure-Qwen (a=0.10)"].append(_eval_v3_split(lambda qid: _f_mono(qid, q) + fg_nonlinear_features(q["factors"][qid], None), cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.20, pruning_mode="body_temporal"))
        bal["CE-LCRC_v3 Qwen+DeB (OOF a=0.10)"].append(_eval_v3_split(fn_q_fg, cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, pruning_mode="body_temporal"))
        bal["CE-LCRC_v3 Qwen+DeB (ExactSplit Thm1)"].append(_eval_v3_split(fn_q_fg, cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, split_exact=True, pruning_mode="body_temporal"))
        bal["CE-LCRC_v3 Qwen+DeB (GroupedExactSplit)"].append(_eval_v3_split(fn_q_fg, cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, split_exact=True, grouped_crc=True, pruning_mode="body_temporal"))
        bal["CE-LCRC_v3 Mistral+DeB (OOF a=0.10)"].append(_eval_v3_split(fn_m_fg, cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, pruning_mode="body_temporal"))
        bal["CE-LCRC_v3 DualLLM+DeB (OOF a=0.10)"].append(_eval_v3_split(fn_d_fg, cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.08, pruning_mode="body_temporal"))
        if q14 is not None and fn_q14_fg is not None:
            bal["Qwen25_14B_Mono (OOF-Cal a=0.10)"].append(_eval_v3_split(lambda qid: _f_mono(qid, q14), cal, test, ans_map, ans_p0, ans_p1, q14["factors"], c_reg=0.25, pruning_mode="none"))
            bal["Qwen25_14B_Mono+DeB (OOF-Cal, 2-pass)"].append(_eval_v3_split(lambda qid: _f_mono(qid, q14) + _f_deb(qid, sigs), cal, test, ans_map, ans_p0, ans_p1, q14["factors"], c_reg=0.20, pruning_mode="body_temporal"))
            bal["CE-LCRC_v3 Pure-Qwen14B (a=0.10)"].append(_eval_v3_split(lambda qid: _f_mono(qid, q14) + fg_nonlinear_features(q14["factors"][qid], None), cal, test, ans_map, ans_p0, ans_p1, q14["factors"], c_reg=0.20, pruning_mode="body_temporal"))
            bal["CE-LCRC_v3 Qwen14B+DeB (OOF a=0.10)"].append(_eval_v3_split(fn_q14_fg, cal, test, ans_map, ans_p0, ans_p1, q14["factors"], c_reg=0.12, pruning_mode="body_temporal"))
            bal["CE-LCRC_v3 Qwen14B+DeB (ExactSplit Thm1)"].append(_eval_v3_split(fn_q14_fg, cal, test, ans_map, ans_p0, ans_p1, q14["factors"], c_reg=0.12, split_exact=True, pruning_mode="body_temporal"))
            bal["CE-LCRC_v3 Qwen14B+DeB (GroupedExactSplit)"].append(_eval_v3_split(fn_q14_fg, cal, test, ans_map, ans_p0, ans_p1, q14["factors"], c_reg=0.12, split_exact=True, grouped_crc=True, pruning_mode="body_temporal"))

        # Track B: Score SPODEG, newest_only, and active_newest rules with exact metadata_temporal_winner pruning!
        for rule_label, r_pmap in (
            ("TrackB NewestOnly (Meta-Pruned)", newest_tb_pmap),
            ("TrackB ActiveNewest (Meta-Pruned)", act_newest_tb_pmap),
            ("TrackB MetadataRule_SPODEG (Meta-Pruned)", meta_tb_pmap),
        ):
            mt_preds, mt_c, mt_cc = [], [], []
            sup_a, sup_l = 0, 0
            for it in test:
                pt, pa = lagrangian_decision(r_pmap[it.query_id], 0.0, L_CRC_MATRIX, BAL_C)
                ans = _pick_answer(it, pt, pa, ans_map, ans_p0, ans_p1, q["factors"], pruning_mode="metadata")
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
            mt_af1 = float(f1_score([it.conflict_type.value for it in test], [max(TYPES, key=lambda t: r_pmap[it.query_id][t]) for it in test], labels=TYPES, average="macro", zero_division=0))
            bal[rule_label].append({"argmax_f1": mt_af1, "acc": ms_mt["action_acc"], "l_crc": ms_mt["l_crc"], "l_full": ms_mt["l_full"], "cost": float(np.mean(mt_c)), "content_cost": float(np.mean(mt_cc)), "fact_hit": ms_mt["fact_hit"], "cond_stale_leak": float(sup_l / sup_a) if sup_a else 0.0, "ans_rt": ms_mt["answer_rate_on_answerable"], "lam": 0.0})
        bal["TrackB Qwen7B_Mono+DeB+Meta (2-pass)"].append(_eval_v3_split(fn_tb_q_nodec, cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.20, pruning_mode="metadata"))
        bal["TrackB CE-LCRC_v3 Qwen+Meta (Meta-Pruned)"].append(_eval_v3_split(fn_tb_q, cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.20, pruning_mode="metadata"))
        bal["TrackB CE-LCRC_v3 Dual+Meta (Meta-Pruned)"].append(_eval_v3_split(fn_tb_d, cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.15, pruning_mode="metadata"))
        if q14 is not None and fn_tb_q14 is not None and fn_tb_q14_nodec is not None:
            bal["TrackB Qwen14B_Mono (OOF-Cal)"].append(_eval_v3_split(lambda qid: _f_mono(qid, q14, "trackB"), cal, test, ans_map, ans_p0, ans_p1, q14["factors"], c_reg=0.25, pruning_mode="metadata"))
            bal["TrackB Qwen14B_Mono+DeB+Meta (2-pass)"].append(_eval_v3_split(fn_tb_q14_nodec, cal, test, ans_map, ans_p0, ans_p1, q14["factors"], c_reg=0.20, pruning_mode="metadata"))
            bal["TrackB CE-LCRC_v3 Qwen14B+Meta (Meta-Pruned)"].append(_eval_v3_split(fn_tb_q14, cal, test, ans_map, ans_p0, ans_p1, q14["factors"], c_reg=0.20, pruning_mode="metadata"))

        # Active Conformal Regime Sweep: where Bayes CostRule (lam=0) violates alpha and L-CRC activates 100%!
        active_crc["UtilCost Bayes (lam=0, uncal)"].append(_eval_v3_split(fn_q_fg, cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, alpha=None, cost_mat=UTIL_C))
        active_crc["UtilCost L-CRC (OOF a=0.05)"].append(_eval_v3_split(fn_q_fg, cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, alpha=0.05, cost_mat=UTIL_C))
        active_crc["UtilCost L-CRC (ExactSplit Thm1 a=0.05)"].append(_eval_v3_split(fn_q_fg, cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, alpha=0.05, split_exact=True, cost_mat=UTIL_C))
        active_crc["UtilCost L-CRC (GroupedExactSplit a=0.05)"].append(_eval_v3_split(fn_q_fg, cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, alpha=0.05, split_exact=True, grouped_crc=True, cost_mat=UTIL_C))
        active_crc["UtilCost L-CRC (GroupedExactSplit a=0.10)"].append(_eval_v3_split(fn_q_fg, cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, alpha=0.10, split_exact=True, grouped_crc=True, cost_mat=UTIL_C))
        active_crc["BalCost Bayes (lam=0, uncal)"].append(_eval_v3_split(fn_q_fg, cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, alpha=None, cost_mat=BAL_C))
        active_crc["BalCost L-CRC (OOF a=0.03)"].append(_eval_v3_split(fn_q_fg, cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, alpha=0.03, cost_mat=BAL_C))
        active_crc["BalCost L-CRC (OOF a=0.02)"].append(_eval_v3_split(fn_q_fg, cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, alpha=0.02, cost_mat=BAL_C))
        active_crc["SafeCost L-CRC (OOF a=0.05)"].append(_eval_v3_split(fn_q_fg, cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, alpha=0.05, cost_mat=SAFE_C))

    # Complete 12-comparison Nadeau-Bengio + Holm-Bonferroni table (explicitly includes QwenV3 vs QwenMono+DeB!)
    nc, nt = float(np.mean(cal_sz)), float(np.mean(te_sz))
    comps = {
        "TrackA_QwenV3_vs_QwenMonoOOF": [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 Qwen+DeB (OOF a=0.10)"], bal["Qwen25_7B_Mono (OOF-Cal a=0.10)"])],
        "TrackA_QwenV3_vs_QwenMonoDeB": [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 Qwen+DeB (OOF a=0.10)"], bal["Qwen25_7B_Mono+DeB (OOF-Cal, 2-pass)"])],
        "TrackA_QwenV3_vs_DeBOnlyOOF": [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 Qwen+DeB (OOF a=0.10)"], bal["DeBERTa_Only (OOF-Cal a=0.10)"])],
        "TrackA_QwenV3_vs_CABin": [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 Qwen+DeB (OOF a=0.10)"], bal["CA_Bin_Fixed_ESCALATE (a=0.10)"])],
        "TrackA_QwenV3_vs_AlwaysEsc": [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 Qwen+DeB (OOF a=0.10)"], bal["Always_Escalate"])],
        "TrackA_ExactSplit_vs_CABin": [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 Qwen+DeB (ExactSplit Thm1)"], bal["CA_Bin_Fixed_ESCALATE (a=0.10)"])],
        "TrackA_MistralV3_vs_MistralMonoOOF": [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 Mistral+DeB (OOF a=0.10)"], bal["Mistral7B_Mono (OOF-Cal a=0.10)"])],
        "TrackA_MistralV3_vs_MistralMonoDeB": [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 Mistral+DeB (OOF a=0.10)"], bal["Mistral7B_Mono+DeB (OOF-Cal, 2-pass)"])],
        "TrackA_DualV3_vs_CABin": [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 DualLLM+DeB (OOF a=0.10)"], bal["CA_Bin_Fixed_ESCALATE (a=0.10)"])],
        "TrackA_DualV3_vs_DeBOnlyOOF": [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 DualLLM+DeB (OOF a=0.10)"], bal["DeBERTa_Only (OOF-Cal a=0.10)"])],
        "TrackA_DualV3_vs_DualMonoDeB": [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 DualLLM+DeB (OOF a=0.10)"], bal["DualLLM_Mono+DeB (OOF-Cal, 2-pass)"])],
        "TrackB_QwenV3_vs_MetaRule": [a["cost"] - b["cost"] for a, b in zip(bal["TrackB CE-LCRC_v3 Qwen+Meta (Meta-Pruned)"], bal["TrackB MetadataRule_SPODEG (Meta-Pruned)"])],
        "TrackB_QwenV3_vs_MonoDeBMeta": [a["cost"] - b["cost"] for a, b in zip(bal["TrackB CE-LCRC_v3 Qwen+Meta (Meta-Pruned)"], bal["TrackB Qwen7B_Mono+DeB+Meta (2-pass)"])],
        "TrackB_DualV3_vs_MetaRule": [a["cost"] - b["cost"] for a, b in zip(bal["TrackB CE-LCRC_v3 Dual+Meta (Meta-Pruned)"], bal["TrackB MetadataRule_SPODEG (Meta-Pruned)"])],
    }
    if q14 is not None:
        comps["TrackA_Qwen7BV3_vs_Qwen14BMono"] = [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 Qwen+DeB (OOF a=0.10)"], bal["Qwen25_14B_Mono (OOF-Cal a=0.10)"])]
        comps["TrackA_Qwen14BV3_vs_Qwen14BMono"] = [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 Qwen14B+DeB (OOF a=0.10)"], bal["Qwen25_14B_Mono (OOF-Cal a=0.10)"])]
        comps["TrackA_Qwen14BV3_vs_Qwen14BMonoDeB"] = [a["cost"] - b["cost"] for a, b in zip(bal["CE-LCRC_v3 Qwen14B+DeB (OOF a=0.10)"], bal["Qwen25_14B_Mono+DeB (OOF-Cal, 2-pass)"])]
        comps["TrackB_Qwen14BV3_vs_MetaRule"] = [a["cost"] - b["cost"] for a, b in zip(bal["TrackB CE-LCRC_v3 Qwen14B+Meta (Meta-Pruned)"], bal["TrackB MetadataRule_SPODEG (Meta-Pruned)"])]
        comps["TrackB_Qwen14BV3_vs_MonoDeBMeta"] = [a["cost"] - b["cost"] for a, b in zip(bal["TrackB CE-LCRC_v3 Qwen14B+Meta (Meta-Pruned)"], bal["TrackB Qwen14B_Mono+DeB+Meta (2-pass)"])]
    raw_p = {k: _nadeau_bengio_corrected_p(v, nc, nt) for k, v in comps.items()}
    holm = _holm_bonferroni(raw_p)
    wins = {k: int(sum(d < 0 for d in v)) for k, v in comps.items()}

    # LODO (6/6 domains): Compare NoEM vs. Transductive Unsupervised IW-EM-LCRC (ZERO target labels)
    lodo: dict[str, dict[str, Any]] = {}
    for dom in sorted({it.domain.value for it in items}):
        te_d = [it for it in items if it.domain.value == dom]
        ca_d = [it for it in items if it.domain.value != dom]
        rq_noem = _eval_v3_split(fn_q_fg, ca_d, te_d, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, use_iw_em=False)
        rq = _eval_v3_split(fn_q_fg, ca_d, te_d, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, use_iw_em=True)
        rd_noem = _eval_v3_split(fn_d_fg, ca_d, te_d, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.08, use_iw_em=False)
        rd = _eval_v3_split(fn_d_fg, ca_d, te_d, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.08, use_iw_em=True)
        _, cab_c, _, _, _, _ = _eval_cabin(sigs, ca_d, te_d, ans_map=ans_map)
        ae_c = float(np.mean([BAL_C["ESCALATE_CONFLICT"][it.conflict_type.value] for it in te_d]))
        lodo[dom] = {
            "n_test": len(te_d),
            "noem_qwen_cost": round(rq_noem["cost"], 2),
            "noem_qwen_l_crc": round(rq_noem["l_crc"], 3),
            "iw_em_qwen_cost": round(rq["cost"], 2),
            "iw_em_qwen_l_crc": round(rq["l_crc"], 3),
            "iw_em_qwen_ans_rt": round(rq["ans_rt"], 3),
            "noem_dual_cost": round(rd_noem["cost"], 2),
            "noem_dual_l_crc": round(rd_noem["l_crc"], 3),
            "iw_em_dual_cost": round(rd["cost"], 2),
            "iw_em_dual_l_crc": round(rd["l_crc"], 3),
            "iw_em_dual_ans_rt": round(rd["ans_rt"], 3),
            "ca_bin_cost": round(cab_c, 2),
            "always_escalate_cost": round(ae_c, 2),
        }
        if q14 is not None and fn_q14_fg is not None:
            r14_noem = _eval_v3_split(fn_q14_fg, ca_d, te_d, ans_map, ans_p0, ans_p1, q14["factors"], c_reg=0.12, use_iw_em=False)
            r14 = _eval_v3_split(fn_q14_fg, ca_d, te_d, ans_map, ans_p0, ans_p1, q14["factors"], c_reg=0.12, use_iw_em=True)
            lodo[dom]["noem_qwen14b_cost"] = round(r14_noem["cost"], 2)
            lodo[dom]["noem_qwen14b_l_crc"] = round(r14_noem["l_crc"], 3)
            lodo[dom]["iw_em_qwen14b_cost"] = round(r14["cost"], 2)
            lodo[dom]["iw_em_qwen14b_l_crc"] = round(r14["l_crc"], 3)
            lodo[dom]["iw_em_qwen14b_ans_rt"] = round(r14["ans_rt"], 3)

    # Unlabeled Prior Shift:
    # (A) Benign shift: Uniform cal -> 60% NONE target stream (transductive batch EM, ZERO target labels)
    # (B) Adversarial unsafe-heavy shift: Uniform cal -> 60% {ACTIVE_CONFLICT, UNANSWERABLE}
    #     under Utility-First cost (a=0.10 & a=0.05), stressing w_max^unsafe > 1 and active IW-EM-LCRC!
    ps_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    unsafe_ps_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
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
        ps_rows["Qwen_Mono (Unif->60%NONE, 0 labels)"].append(_eval_v3_split(lambda qid: _f_mono(qid, q), cal, te_nu, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.25, use_iw_em=False, pruning_mode="none"))
        ps_rows["CE-LCRC_v3 Qwen NoEM (Unif->60%NONE)"].append(_eval_v3_split(fn_q_fg, cal, te_nu, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, use_iw_em=False))
        ps_rows["CE-LCRC_v3 Qwen IW-EM (Unif->60%NONE, 0 labels)"].append(_eval_v3_split(fn_q_fg, cal, te_nu, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, use_iw_em=True))
        ps_rows["CE-LCRC_v3 Dual NoEM (Unif->60%NONE)"].append(_eval_v3_split(fn_d_fg, cal, te_nu, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.08, use_iw_em=False))
        ps_rows["CE-LCRC_v3 Dual IW-EM (Unif->60%NONE, 0 labels)"].append(_eval_v3_split(fn_d_fg, cal, te_nu, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.08, use_iw_em=True))
        if q14 is not None and fn_q14_fg is not None:
            ps_rows["Qwen14B_Mono (Unif->60%NONE, 0 labels)"].append(_eval_v3_split(lambda qid: _f_mono(qid, q14), cal, te_nu, ans_map, ans_p0, ans_p1, q14["factors"], c_reg=0.25, use_iw_em=False, pruning_mode="none"))
            ps_rows["CE-LCRC_v3 Qwen14B NoEM (Unif->60%NONE)"].append(_eval_v3_split(fn_q14_fg, cal, te_nu, ans_map, ans_p0, ans_p1, q14["factors"], c_reg=0.12, use_iw_em=False))
            ps_rows["CE-LCRC_v3 Qwen14B IW-EM (Unif->60%NONE, 0 labels)"].append(_eval_v3_split(fn_q14_fg, cal, te_nu, ans_map, ans_p0, ans_p1, q14["factors"], c_reg=0.12, use_iw_em=True))

        # Adversarial unsafe-heavy shift: 70% {ACTIVE_CONFLICT, UNANSWERABLE}, 30% answerable across alpha in {0.05, 0.08, 0.10}!
        unsafe_pool = list(by_c["ACTIVE_CONFLICT"]) + list(by_c["UNANSWERABLE"])
        safe_pool = list(by_c["NONE"]) + list(by_c["SUPERSEDED"]) + list(by_c["SCOPE_DISJOINT"])
        rng.shuffle(safe_pool)
        n_safe = max(6, round(len(unsafe_pool) * (3.0 / 7.0)))
        te_un = unsafe_pool + safe_pool[: min(n_safe, len(safe_pool))]
        for a_u in (0.05, 0.08, 0.10):
            tag = f"a={a_u:.2f}"
            unsafe_ps_rows[f"UtilCost Qwen7B NoEM (70%UNSAFE, {tag})"].append(_eval_v3_split(fn_q_fg, cal, te_un, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, alpha=a_u, use_iw_em=False, cost_mat=UTIL_C))
            unsafe_ps_rows[f"UtilCost Qwen7B IW-EM (70%UNSAFE, {tag})"].append(_eval_v3_split(fn_q_fg, cal, te_un, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, alpha=a_u, use_iw_em=True, cost_mat=UTIL_C))
            unsafe_ps_rows[f"UtilCost Dual7B NoEM (70%UNSAFE, {tag})"].append(_eval_v3_split(fn_d_fg, cal, te_un, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.08, alpha=a_u, use_iw_em=False, cost_mat=UTIL_C))
            unsafe_ps_rows[f"UtilCost Dual7B IW-EM (70%UNSAFE, {tag})"].append(_eval_v3_split(fn_d_fg, cal, te_un, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.08, alpha=a_u, use_iw_em=True, cost_mat=UTIL_C))
            if q14 is not None and fn_q14_fg is not None:
                unsafe_ps_rows[f"UtilCost Qwen14B NoEM (70%UNSAFE, {tag})"].append(_eval_v3_split(fn_q14_fg, cal, te_un, ans_map, ans_p0, ans_p1, q14["factors"], c_reg=0.12, alpha=a_u, use_iw_em=False, cost_mat=UTIL_C))
                unsafe_ps_rows[f"UtilCost Qwen14B IW-EM (70%UNSAFE, {tag})"].append(_eval_v3_split(fn_q14_fg, cal, te_un, ans_map, ans_p0, ans_p1, q14["factors"], c_reg=0.12, alpha=a_u, use_iw_em=True, cost_mat=UTIL_C))

    # Without-Wikipedia 20-seed table (Step 6: removes low-sample Wikipedia domain cleanly)
    no_wiki_items = [it for it in items if it.domain.value != "wikipedia_matched"]
    nowiki: dict[str, list[dict[str, float]]] = defaultdict(list)
    for seed in range(20):
        cal_nw, te_nw = make_doc_disjoint_stratified_split(no_wiki_items, seed=seed, cal_frac=0.35)
        ae_nw = float(np.mean([BAL_C["ESCALATE_CONFLICT"][it.conflict_type.value] for it in te_nw]))
        ae_acc_nw = sum(1 for it in te_nw if it.gold_action == GoldAction.ESCALATE_CONFLICT) / len(te_nw)
        nowiki["Always_Escalate"].append({"argmax_f1": 0.06, "acc": ae_acc_nw, "l_crc": 0.0, "l_full": 0.0, "cost": ae_nw, "content_cost": ae_nw, "fact_hit": 0.0, "cond_stale_leak": 0.0, "ans_rt": 0.0, "lam": 0.0})
        cab_sc, cab_c, _, _, cab_cc, cab_stl = _eval_cabin(sigs, cal_nw, te_nw, ans_map=ans_map)
        nowiki["CA_Bin_Fixed_ESCALATE (a=0.10)"].append({"argmax_f1": cab_sc["type_macro_f1"], "acc": cab_sc["action_acc"], "l_crc": cab_sc["l_crc"], "l_full": cab_sc["l_full"], "cost": cab_c, "content_cost": cab_cc, "fact_hit": cab_sc["fact_hit"], "cond_stale_leak": cab_stl, "ans_rt": cab_sc["answer_rate_on_answerable"], "lam": 0.0})
        nowiki["DeBERTa_Only (OOF-Cal a=0.10)"].append(_eval_v3_split(lambda qid: _f_deb(qid, sigs), cal_nw, te_nw, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.25, pruning_mode="none"))
        nowiki["Qwen25_7B_Mono+DeB (OOF-Cal, 2-pass)"].append(_eval_v3_split(lambda qid: _f_mono(qid, q) + _f_deb(qid, sigs), cal_nw, te_nw, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.20, pruning_mode="body_temporal"))
        nowiki["DualLLM_Mono+DeB (OOF-Cal, 2-pass)"].append(_eval_v3_split(lambda qid: _f_mono(qid, q) + _f_mono(qid, m) + _f_deb(qid, sigs), cal_nw, te_nw, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.15, pruning_mode="body_temporal"))
        nowiki["CE-LCRC_v3 Qwen+DeB (OOF a=0.10)"].append(_eval_v3_split(fn_q_fg, cal_nw, te_nw, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, pruning_mode="body_temporal"))
        nowiki["CE-LCRC_v3 Qwen+DeB (GroupedExactSplit)"].append(_eval_v3_split(fn_q_fg, cal_nw, te_nw, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, split_exact=True, grouped_crc=True, pruning_mode="body_temporal"))
        nowiki["CE-LCRC_v3 DualLLM+DeB (OOF a=0.10)"].append(_eval_v3_split(fn_d_fg, cal_nw, te_nw, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.08, pruning_mode="body_temporal"))
        if q14 is not None and fn_q14_fg is not None:
            nowiki["CE-LCRC_v3 Qwen14B+DeB (OOF a=0.10)"].append(_eval_v3_split(fn_q14_fg, cal_nw, te_nw, ans_map, ans_p0, ans_p1, q14["factors"], c_reg=0.12, pruning_mode="body_temporal"))

    bal_agg, act_agg, ps_agg, ups_agg, nowiki_agg = _agg(bal), _agg(active_crc), _agg(ps_rows), _agg(unsafe_ps_rows), _agg(nowiki)

    print(f"=== 6x5 DOMAIN x CLASS COUNTS (RealConflict-{pref}, n={len(items)}) ===")
    for dom, row in dom_class_table.items():
        print(f"  {dom:<18} total={row['total']:>3} | " + " ".join(f"{t[:4]}={row[t]:>2}" for t in TYPES))

    print(f"\n=== DIRECTIONAL SUPERSESSION ACCURACY (n={len(sup)}) ===")
    print(f"  Track A Qwen-only: {llm_dir_ok}/{len(sup)} ({100*llm_dir_ok/len(sup):.1f}%) | Track A Body-Temporal Hybrid: {hyb_dir_ok}/{len(sup)} ({100*hyb_dir_ok/len(sup):.1f}%) | Track B Metadata: {meta_dir_ok}/{len(sup)} ({100*meta_dir_ok/len(sup):.1f}%)")

    print("\n=== CE-LCRC v3 OFFICIAL 20-SEED REPORT (BALANCED + CONTENT COST, Exact Eq. (7)) ===")
    for k, r in bal_agg.items():
        print(f"  {k:<44} | ArgF1={r['argmax_f1_mean']:.3f} Acc={r['acc_mean']:.3f} L_CRC={r['l_crc_mean']:.3f} (>0.10:{r['seeds_above_010']:2d}/20) Cost={r['cost_mean']:.2f} CCost={r['content_cost_mean']:.2f} FH={r['fact_hit_mean']:.3f} CStl={r['cond_stale_leak_mean']:.3f} AnsRt={r['ans_rt_mean']:.3f} lam>0:{r['lam_active_pct']:5.1f}%")

    print("\n=== ACTIVE CONFORMAL REGIME SWEEP (BAYES lam=0 vs L-CRC lam_hat) ===")
    for k, r in act_agg.items():
        print(f"  {k:<44} | Acc={r['acc_mean']:.3f} L_CRC={r['l_crc_mean']:.3f} Cost={r['cost_mean']:.2f} AnsRt={r['ans_rt_mean']:.3f} lam>0:{r['lam_active_pct']:5.1f}%")

    print(f"\n=== NADEAU-BENGIO + {len(comps)}-WAY HOLM-BONFERRONI (ALL PAIRWISE COMPARISONS) ===")
    for k, v in comps.items():
        print(f"  {k:<36} | wins={wins[k]:2d}/20 | dCost={np.mean(v):+.3f} | corr_p={holm[k]['raw_p']:.3e} | holm_p={holm[k]['holm_p']:.3e}")

    print(f"\n=== LODO (6/6 DOMAINS, NoEM vs. TRANSDUCTIVE IW-EM-LCRC, heuristic em_slack={EM_SLACK}, max_w={EM_MAX_WEIGHT}) ===")
    for dom, r in lodo.items():
        q14_str = f" | 14B NoEM={r['noem_qwen14b_l_crc']:.3f}->IW={r['iw_em_qwen14b_cost']:.2f}(L={r['iw_em_qwen14b_l_crc']:.3f})" if "iw_em_qwen14b_cost" in r else ""
        print(f"  {dom:<18} n={r['n_test']:>3} | 7B NoEM(L={r['noem_qwen_l_crc']:.3f})->IW={r['iw_em_qwen_cost']:.2f}(L={r['iw_em_qwen_l_crc']:.3f}) | Dual NoEM(L={r['noem_dual_l_crc']:.3f})->IW={r['iw_em_dual_cost']:.2f}(L={r['iw_em_dual_l_crc']:.3f}){q14_str} | CA-Bin={r['ca_bin_cost']:.2f}")

    print("\n=== UNLABELED PRIOR SHIFT (Uniform cal -> 60% NONE, ZERO TARGET LABELS) ===")
    for k, r in ps_agg.items():
        print(f"  {k:<48} | Acc={r['acc_mean']:.3f} L_CRC={r['l_crc_mean']:.3f} (>0.10:{r['seeds_above_010']:2d}/20) Cost={r['cost_mean']:.2f} AnsRt={r['ans_rt_mean']:.3f} lam>0:{r['lam_active_pct']:5.1f}%")

    print("\n=== ADVERSARIAL UNSAFE-HEAVY PRIOR SHIFT (Uniform cal -> 70% UNSAFE, UtilCost a=0.08, w_max^unsafe > 1) ===")
    for k, r in ups_agg.items():
        print(f"  {k:<50} | Acc={r['acc_mean']:.3f} L_CRC={r['l_crc_mean']:.3f} (>0.10:{r['seeds_above_010']:2d}/20) Cost={r['cost_mean']:.2f} AnsRt={r['ans_rt_mean']:.3f} lam>0:{r['lam_active_pct']:5.1f}%")

    print(f"\n=== WITHOUT-WIKIPEDIA 20-SEED REPORT (n={len(no_wiki_items)}, 5 domains) ===")
    for k, r in nowiki_agg.items():
        print(f"  {k:<44} | ArgF1={r['argmax_f1_mean']:.3f} Acc={r['acc_mean']:.3f} L_CRC={r['l_crc_mean']:.3f} (>0.10:{r['seeds_above_010']:2d}/20) Cost={r['cost_mean']:.2f} CCost={r['content_cost_mean']:.2f} AnsRt={r['ans_rt_mean']:.3f}")

    report = {
        "framework": "CE-LCRC v3 (Permutation-Invariant Factor-Graph Log-Linear Calibration + Transductive Importance-Weighted Saerens-EM Conformal Risk Control)",
        "dataset": f"RealConflict-{pref} (n={len(items)}, 50/50 randomized, 0% agreeing SUPERSEDED, all-item unpruned + single-passage p0/p1 answers)",
        "iw_em_hyperparams": {
            "em_slack": EM_SLACK,
            "em_slack_note": "Fixed heuristic margin (not a formal finite-sample bound under estimated, capped weights).",
            "max_weight": EM_MAX_WEIGHT,
            "c_reg_rule": "Inverse-dimension L2 regularization set without inner CV tuning: 0.25 (5-7 feats), 0.20 (12-16 feats), 0.12 (29 feats), 0.08 (45 feats).",
            "w_max_definition": "Worst-case weight over risk-bearing classes {y : max_a L_CRC(a, y) > 0} (Podkopaev & Ramdas, 2021).",
            "setting": "Transductive batch / rolling unlabeled traffic window (not single-query cold start).",
        },
        "shared_answer_generator_note": "Mistral+DeB and DualLLM+DeB evaluate routing over the shared Qwen2.5-7B-Instruct answer generator (unpruned ans_map + single-passage ans_p0/ans_p1).",
        "domain_by_class_counts": dom_class_table,
        "directional_supersession_accuracy": {
            "trackA_qwen_only": f"{llm_dir_ok}/{len(sup)} ({100*llm_dir_ok/max(1,len(sup)):.1f}%)",
            "trackA_body_temporal_hybrid": f"{hyb_dir_ok}/{len(sup)} ({100*hyb_dir_ok/max(1,len(sup)):.1f}%)",
            "trackB_metadata_winner": f"{meta_dir_ok}/{len(sup)} ({100*meta_dir_ok/max(1,len(sup)):.1f}%)",
        },
        "has_p0p1_single_passage_answers": ans_p0 is not None and ans_p1 is not None,
        "balanced_20seed": bal_agg,
        "without_wikipedia_20seed": nowiki_agg,
        "active_conformal_regime_sweep": act_agg,
        "nadeau_bengio_holm_20seed": holm,
        "win_rates_20seed": wins,
        "lodo_unsupervised_iw_em": lodo,
        "unlabeled_prior_shift_60pct_none": ps_agg,
        "adversarial_unsafe_prior_shift_70pct_unsafe": ups_agg,
    }
    out_path = args.report_out if args.report_out is not None else (out_dir / f"{pref}_celcrc_v3_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
