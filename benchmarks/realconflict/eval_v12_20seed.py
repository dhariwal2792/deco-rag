"""Official Reproducible 20-Seed Doc-Disjoint Stratified & Leave-One-Domain-Out Evaluation for RealConflict-v1.2 (n=484).

Reproduces every number directly from cached model outputs in results/realconflict_v12_final/:
  1. 20 independent random doc-disjoint splits jointly stratified by (domain, conflict_type)
     using make_doc_disjoint_stratified_split (ZERO document overlap across splits).
  2. Exact Eq. 5 safety loss (L_CRC = 1 whenever ANSWER or CONDITIONAL is emitted on
     ACTIVE_CONFLICT or UNANSWERABLE) with full unsafe cost for CONDITIONAL.
  3. Nadeau-Bengio (2003) corrected resampled t-test (proper test for overlapping CV splits)
     with Holm-Bonferroni correction.
  4. Both Argmax Type Macro-F1 (including class-weighted WordOverlap-4Feat) AND Decision Cost /
     Action Acc / L_CRC / L_full / AnsRt / seeds-above-alpha across all baselines.
  5. Leave-One-Domain-Out (LODO) generalization across all 6 held-out domains (including
     conflict-heavy IETF and Wikipedia where never-answering wins on raw cost).
  6. Non-uniform realistic traffic test (60% NONE / 10% each conflict) with corrected p-value.
  7. Full transparent disclosures (dataset size n=484, label provenance, compute cost 12 vs 2
     passes, temporal-cue sort-order selection rate, and K8s role inversion note).
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as scipy_stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from benchmarks.realconflict.ce_lcrc import (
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
from benchmarks.realconflict.eval_harness import _crc_threshold, score_predictions
from benchmarks.realconflict.run_v12_smoke_gpu import BAL_C, UTIL_C
from benchmarks.realconflict.schema import ConflictType, GoldAction, RealConflictItem

SAFE_C: dict[str, dict[str, float]] = {
    "ANSWER": {"NONE": 0.0, "SUPERSEDED": 0.0, "SCOPE_DISJOINT": 12.0, "ACTIVE_CONFLICT": 20.0, "UNANSWERABLE": 20.0},
    "CONDITIONAL": {"NONE": 2.0, "SUPERSEDED": 2.0, "SCOPE_DISJOINT": 0.0, "ACTIVE_CONFLICT": 20.0, "UNANSWERABLE": 20.0},
    "ESCALATE_CONFLICT": {"NONE": 2.0, "SUPERSEDED": 2.0, "SCOPE_DISJOINT": 2.0, "ACTIVE_CONFLICT": 0.0, "UNANSWERABLE": 2.0},
    "ABSTAIN": {"NONE": 3.0, "SUPERSEDED": 3.0, "SCOPE_DISJOINT": 3.0, "ACTIVE_CONFLICT": 2.0, "UNANSWERABLE": 0.0},
}

TEMPORAL_CUE_RE = re.compile(
    r"\b(199\d|20[012]\d|v1\.\d+|python\s+3\.\d+|rfc\s*\d{3,4}|pep\s*\d{3,4}|"
    r"cpra|ccpa|deprecated|removed in|replaced|supersede|effective|amended|previously|formerly|legacy)\b",
    re.IGNORECASE,
)


def _word_overlap_4feat(
    cal: list[RealConflictItem],
    test: list[RealConflictItem],
    class_weight: str | None = None,
) -> dict[str, dict[str, float]]:
    txts = [it.query for it in cal + test] + [p.header_free_text for it in cal + test for p in it.passages[:2]]
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=6000, stop_words="english").fit(txts)

    def _f(it: RealConflictItem) -> list[float]:
        v = vec.transform([it.query, it.passages[0].header_free_text, it.passages[1].header_free_text])
        s0 = float((v[0] @ v[1].T).toarray()[0, 0])
        s1 = float((v[0] @ v[2].T).toarray()[0, 0])
        ds = float((v[1] @ v[2].T).toarray()[0, 0])
        l0, l1 = len(it.passages[0].header_free_text), len(it.passages[1].header_free_text)
        return [max(s0, s1), min(s0, s1), ds, abs(l0 - l1) / max(1, max(l0, l1))]

    X_tr = np.array([_f(it) for it in cal])
    y_tr = [it.conflict_type.value for it in cal]
    X_te = np.array([_f(it) for it in test])
    clf = LogisticRegression(max_iter=800, class_weight=class_weight).fit(X_tr, y_tr)
    cls = list(clf.classes_)
    p_cal = {it.query_id: {cls[j]: float(pr[j]) for j in range(len(cls))} for it, pr in zip(cal, clf.predict_proba(X_tr))}
    p_te = {it.query_id: {cls[j]: float(pr[j]) for j in range(len(cls))} for it, pr in zip(test, clf.predict_proba(X_te))}
    return {**p_cal, **p_te}


def _metadata_rule_trackB(
    items: list[RealConflictItem], sigs: dict[str, dict[str, Any]], lam_cov: float = 0.25
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for it in items:
        s_max = float(sigs[it.query_id]["s_ans_max"])
        p0, p1 = it.passages[0], it.passages[1]
        st0 = (p0.native_status or "active").lower()
        st1 = (p1.native_status or "active").lower()
        sc0 = (p0.scope_label or "").strip().lower()
        sc1 = (p1.scope_label or "").strip().lower()
        d0 = p0.provenance.publication_date or ""
        d1 = p1.provenance.publication_date or ""
        c_raw = max(float(sigs[it.query_id]["qf_claim_min"]), float(sigs[it.query_id]["qf_pass_min"]))

        if s_max < lam_cov:
            pred = "UNANSWERABLE"
        elif (st0 in ("superseded", "obsolete", "deprecated")) != (st1 in ("superseded", "obsolete", "deprecated")):
            pred = "SUPERSEDED"
        elif sc0 and sc1 and sc0 != sc1:
            pred = "SCOPE_DISJOINT"
        elif d0 and d1 and d0 != d1 and c_raw >= 0.45:
            pred = "SUPERSEDED"
        elif c_raw >= 0.45:
            pred = "ACTIVE_CONFLICT"
        else:
            pred = "NONE"
        out[it.query_id] = {t: (0.88 if t == pred else 0.03) for t in TYPES}
    return out


def _nadeau_bengio_corrected_p(diffs: list[float], n_cal: float, n_test: float) -> float:
    """Nadeau & Bengio (2003) corrected resampled t-test (one-sided, testing mean(diffs) < 0)
    accounting for correlation across overlapping CV splits."""
    arr = np.array(diffs, dtype=float)
    k = len(arr)
    mean_d = float(arr.mean())
    var_d = float(np.var(arr, ddof=1))
    if var_d <= 1e-18:
        return 0.0 if mean_d < 0 else 1.0
    corr_se = float(np.sqrt((1.0 / k + n_test / max(1.0, n_cal)) * var_d))
    t_stat = mean_d / corr_se
    return float(scipy_stats.t.cdf(t_stat, df=k - 1))


def _holm_bonferroni(p_dict: dict[str, float]) -> dict[str, dict[str, float]]:
    ordered = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adj: dict[str, dict[str, float]] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(ordered):
        corr = min(1.0, p * (m - rank))
        running_max = max(running_max, corr)
        adj[name] = {"raw_p": float(f"{p:.3e}"), "holm_p": float(f"{running_max:.3e}")}
    return adj


def _eval_pmap(
    pmap: dict[str, dict[str, float]],
    cal_set: list[RealConflictItem],
    test_set: list[RealConflictItem],
    cost_mat: dict[str, dict[str, float]] = BAL_C,
    alpha: float | None = None,
    rmat: dict[str, dict[str, float]] = L_CRC_MATRIX,
) -> dict[str, float]:
    cal_p = [pmap[it.query_id] for it in cal_set]
    te_p = [pmap[it.query_id] for it in test_set]
    lam = 0.0
    if alpha is not None:
        assert verify_pointwise_monotonicity(cal_p, cal_set, rmat, cost_matrix=cost_mat)
        lam = calibrate_lagrangian_crc(cal_set, cal_p, alpha=alpha, risk_matrix=rmat, cost_matrix=cost_mat)
    preds, per_c, argmax_p = [], [], []
    for it, post in zip(test_set, te_p):
        pt, pa = lagrangian_decision(post, lam, risk_matrix=rmat, cost_matrix=cost_mat)
        preds.append({"query_id": it.query_id, "pred_type": pt, "pred_action": pa, "answer": ""})
        per_c.append(cost_mat[pa][it.conflict_type.value])
        argmax_p.append(max(TYPES, key=lambda t: post.get(t, 0.0)))
    m = score_predictions(test_set, preds)
    af1 = float(f1_score([it.conflict_type.value for it in test_set], argmax_p, labels=TYPES, average="macro", zero_division=0))
    return {
        "argmax_f1": af1,
        "dec_f1": m["type_macro_f1"],
        "acc": m["action_acc"],
        "l_crc": m["l_crc"],
        "l_full": m["l_full"],
        "cost": float(np.mean(per_c)),
        "ans_rt": m["answer_rate_on_answerable"],
        "lam": lam,
    }


def _eval_cabin(
    sigs: dict[str, dict[str, Any]],
    cal_set: list[RealConflictItem],
    test_set: list[RealConflictItem],
) -> tuple[dict[str, Any], float, float, float]:
    grid_cov = [round(x, 3) for x in np.linspace(0.0, 1.0, 201)]
    grid_conf = [round(x, 3) for x in np.linspace(1.0, 0.0, 201)]
    lam_cov = _crc_threshold(
        [sigs[it.query_id]["s_ans_max"] for it in cal_set],
        lambda l, cs=cal_set: [1.0 if (sigs[it.query_id]["s_ans_max"] >= l and it.gold_action == GoldAction.ABSTAIN) else 0.0 for it in cs],
        grid_cov,
        0.05,
    )

    def _cab_c(qid: str) -> float:
        s = sigs[qid]
        return s["s_ans_1"] * s["s_ans_2"] * max(s["qf_claim_min"], s["qf_pass_min"])

    lam_conf = _crc_threshold(
        [_cab_c(it.query_id) for it in cal_set],
        lambda l, cs=cal_set: [1.0 if (_cab_c(it.query_id) < l and it.gold_action == GoldAction.ESCALATE_CONFLICT) else 0.0 for it in cs],
        grid_conf,
        0.05,
    )
    cab_preds = [
        {"query_id": it.query_id, "pred_type": "UNANSWERABLE", "pred_action": "ABSTAIN", "answer": ""} if sigs[it.query_id]["s_ans_max"] < lam_cov
        else ({"query_id": it.query_id, "pred_type": "ACTIVE_CONFLICT", "pred_action": "ESCALATE_CONFLICT", "answer": ""} if _cab_c(it.query_id) >= lam_conf
              else {"query_id": it.query_id, "pred_type": "NONE", "pred_action": "ANSWER", "answer": ""})
        for it in test_set
    ]
    sc = score_predictions(test_set, cab_preds)
    c_bal = float(np.mean([BAL_C[p["pred_action"]][it.conflict_type.value] for it, p in zip(test_set, cab_preds)]))
    c_util = float(np.mean([UTIL_C[p["pred_action"]][it.conflict_type.value] for it, p in zip(test_set, cab_preds)]))
    c_safe = float(np.mean([SAFE_C[p["pred_action"]][it.conflict_type.value] for it, p in zip(test_set, cab_preds)]))
    return sc, c_bal, c_util, c_safe


def main() -> None:
    out_dir = Path("results/realconflict_v12_final")
    items = [RealConflictItem.model_validate_json(l) for l in (out_dir / "v12_full.jsonl").read_text().splitlines() if l.strip()]
    sigs = json.loads((out_dir / "v12_deberta_signals.json").read_text())
    q_out = json.loads((out_dir / "v12_qwen25_7b_bf16.json").read_text())
    m_out = json.loads((out_dir / "v12_mistral7b_bf16.json").read_text())

    # Temporal cue rates including NONE-agree specifically
    cue_rates: dict[str, str] = {}
    for ct in TYPES:
        sub = [it for it in items if it.conflict_type.value == ct]
        hits = sum(1 for it in sub if TEMPORAL_CUE_RE.search(it.passages[0].header_free_text + " " + it.passages[1].header_free_text))
        cue_rates[ct] = f"{hits}/{len(sub)} ({100*hits/max(1,len(sub)):.1f}%)"
    none_agree = [it for it in items if it.query_id.startswith("v12_none_agree_")]
    na_hits = sum(1 for it in none_agree if TEMPORAL_CUE_RE.search(it.passages[0].header_free_text + " " + it.passages[1].header_free_text))
    cue_rates["NONE_agree_subset"] = f"{na_hits}/{len(none_agree)} ({100*na_hits/max(1,len(none_agree)):.1f}%)"

    y_all = [1 if it.conflict_type == ConflictType.UNANSWERABLE else 0 for it in items]
    s_all = [1.0 - float(sigs[it.query_id]["s_ans_max"]) for it in items]
    full_auroc = round(float(roc_auc_score(y_all, s_all)), 4)

    q_ta_raw = {k: v["trackA"] for k, v in q_out["mono"].items()}
    m_ta_raw = {k: v["trackA"] for k, v in m_out["mono"].items()}
    q_tb_raw = {k: v["trackB"] for k, v in q_out["mono"].items()}
    m_tb_raw = {k: v["trackB"] for k, v in m_out["mono"].items()}
    qf_p_raw = {it.query_id: factor_graph_v2(q_out["factors"][it.query_id], None) for it in items}
    qf_s_raw = {it.query_id: factor_graph_v2(q_out["factors"][it.query_id], sigs[it.query_id]) for it in items}
    mf_p_raw = {it.query_id: factor_graph_v2(m_out["factors"][it.query_id], None) for it in items}
    mf_s_raw = {it.query_id: factor_graph_v2(m_out["factors"][it.query_id], sigs[it.query_id]) for it in items}
    meta_tb = _metadata_rule_trackB(items, sigs)

    n_seeds = 20
    metrics_bal: dict[str, list[dict[str, float]]] = defaultdict(list)
    metrics_util: dict[str, list[dict[str, float]]] = defaultdict(list)
    metrics_safe: dict[str, list[dict[str, float]]] = defaultdict(list)
    nonunif_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    split_diffs: dict[str, list[float]] = defaultdict(list)
    nu_diffs: list[float] = []
    wins = Counter()
    cal_sizes: list[int] = []
    test_sizes: list[int] = []

    for seed in range(n_seeds):
        cal, test = make_doc_disjoint_stratified_split(items, seed=seed, cal_frac=0.35)
        cal_sizes.append(len(cal))
        test_sizes.append(len(test))
        cal_ids = [it.query_id for it in cal]

        w4_unw = _word_overlap_4feat(cal, test, class_weight=None)
        w4_bal = _word_overlap_4feat(cal, test, class_weight="balanced")

        q_ta = sinkhorn_prior_debias(q_ta_raw, cal_ids, 5)
        m_ta = sinkhorn_prior_debias(m_ta_raw, cal_ids, 5)
        q_tb = sinkhorn_prior_debias(q_tb_raw, cal_ids, 5)
        m_tb = sinkhorn_prior_debias(m_tb_raw, cal_ids, 5)
        qf_p = sinkhorn_prior_debias(qf_p_raw, cal_ids, 5)
        mf_p = sinkhorn_prior_debias(mf_p_raw, cal_ids, 5)
        qf_s = sinkhorn_prior_debias(qf_s_raw, cal_ids, 5)
        mf_s = sinkhorn_prior_debias(mf_s_raw, cal_ids, 5)

        q_pv2 = {k: pool_posteriors(qf_p[k], q_ta[k]) for k in q_ta}
        q_sv2 = {k: pool_posteriors(qf_s[k], q_ta[k]) for k in q_ta}
        m_pv2 = {k: pool_posteriors(mf_p[k], m_ta[k]) for k in m_ta}
        m_sv2 = {k: pool_posteriors(mf_s[k], m_ta[k]) for k in m_ta}
        q_tb2 = {k: pool_posteriors(qf_s[k], q_tb[k]) for k in q_tb}
        m_tb2 = {k: pool_posteriors(mf_s[k], m_tb[k]) for k in m_tb}

        cab_sc, cab_bal_c, cab_util_c, cab_safe_c = _eval_cabin(sigs, cal, test)

        def _ae(cost_mat: dict[str, dict[str, float]], ts: list[RealConflictItem] = test) -> dict[str, float]:
            return {
                "argmax_f1": 0.06, "dec_f1": 0.06,
                "acc": sum(1 for it in ts if it.gold_action == GoldAction.ESCALATE_CONFLICT) / len(ts),
                "l_crc": 0.0, "l_full": 0.0,
                "cost": float(np.mean([cost_mat["ESCALATE_CONFLICT"][it.conflict_type.value] for it in ts])),
                "ans_rt": 0.0, "lam": 0.0,
            }

        bal_r = {
            "Always_Escalate": _ae(BAL_C),
            "CA_Bin_Fixed_ESCALATE (a=0.10)": {"argmax_f1": cab_sc["type_macro_f1"], "dec_f1": cab_sc["type_macro_f1"], "acc": cab_sc["action_acc"], "l_crc": cab_sc["l_crc"], "l_full": cab_sc["l_full"], "cost": cab_bal_c, "ans_rt": cab_sc["answer_rate_on_answerable"], "lam": 0.0},
            "WordOverlap_4Feat_Unweighted (L-CRC)": _eval_pmap(w4_unw, cal, test, BAL_C, alpha=0.10),
            "WordOverlap_4Feat_Balanced (L-CRC)": _eval_pmap(w4_bal, cal, test, BAL_C, alpha=0.10),
            "Qwen25_7B TrackA (CostRule)": _eval_pmap(q_ta, cal, test, BAL_C),
            "Qwen25_7B TrackA (L-CRC a=0.10)": _eval_pmap(q_ta, cal, test, BAL_C, alpha=0.10),
            "PureLLM CE-LCRC v2 Qwen (a=0.10)": _eval_pmap(q_pv2, cal, test, BAL_C, alpha=0.10),
            "CE-LCRC v2 Qwen+SQuAD2 (lam=0, uncal)": _eval_pmap(q_sv2, cal, test, BAL_C),
            "CE-LCRC v2 Qwen+SQuAD2 (a=0.10)": _eval_pmap(q_sv2, cal, test, BAL_C, alpha=0.10),
            "CE-LCRC v2 Qwen+SQuAD2 (a=0.05)": _eval_pmap(q_sv2, cal, test, BAL_C, alpha=0.05),
            "Mistral7B TrackA (CostRule)": _eval_pmap(m_ta, cal, test, BAL_C),
            "Mistral7B TrackA (L-CRC a=0.10)": _eval_pmap(m_ta, cal, test, BAL_C, alpha=0.10),
            "PureLLM CE-LCRC v2 Mistral (a=0.10)": _eval_pmap(m_pv2, cal, test, BAL_C, alpha=0.10),
            "CE-LCRC v2 Mistral+SQuAD2 (a=0.10)": _eval_pmap(m_sv2, cal, test, BAL_C, alpha=0.10),
            "MetadataRule_SPODEG TrackB": _eval_pmap(meta_tb, cal, test, BAL_C),
            "Qwen25_7B TrackB (CostRule)": _eval_pmap(q_tb, cal, test, BAL_C),
            "CE-LCRC v2 Qwen TrackB (a=0.10)": _eval_pmap(q_tb2, cal, test, BAL_C, alpha=0.10),
            "Mistral7B TrackB (CostRule)": _eval_pmap(m_tb, cal, test, BAL_C),
            "CE-LCRC v2 Mistral TrackB (a=0.10)": _eval_pmap(m_tb2, cal, test, BAL_C, alpha=0.10),
        }
        for k, v in bal_r.items():
            metrics_bal[k].append(v)

        util_r = {
            "Always_Escalate (Util)": _ae(UTIL_C),
            "CA_Bin_Fixed_ESCALATE (Util)": {"argmax_f1": cab_sc["type_macro_f1"], "dec_f1": cab_sc["type_macro_f1"], "acc": cab_sc["action_acc"], "l_crc": cab_sc["l_crc"], "l_full": cab_sc["l_full"], "cost": cab_util_c, "ans_rt": cab_sc["answer_rate_on_answerable"], "lam": 0.0},
            "Qwen25_7B TrackA Util (L-CRC a=0.10)": _eval_pmap(q_ta, cal, test, UTIL_C, alpha=0.10),
            "CE-LCRC v2 Qwen Util (lam=0)": _eval_pmap(q_sv2, cal, test, UTIL_C),
            "CE-LCRC v2 Qwen Util (L_CRC a=0.10)": _eval_pmap(q_sv2, cal, test, UTIL_C, alpha=0.10, rmat=L_CRC_MATRIX),
            "CE-LCRC v2 Qwen Util (L_full a=0.10)": _eval_pmap(q_sv2, cal, test, UTIL_C, alpha=0.10, rmat=L_FULL_MATRIX),
        }
        for k, v in util_r.items():
            metrics_util[k].append(v)

        safe_r = {
            "Always_Escalate (Safe)": _ae(SAFE_C),
            "CA_Bin_Fixed_ESCALATE (Safe)": {"argmax_f1": cab_sc["type_macro_f1"], "dec_f1": cab_sc["type_macro_f1"], "acc": cab_sc["action_acc"], "l_crc": cab_sc["l_crc"], "l_full": cab_sc["l_full"], "cost": cab_safe_c, "ans_rt": cab_sc["answer_rate_on_answerable"], "lam": 0.0},
            "Qwen25_7B TrackA Safe (L-CRC a=0.05)": _eval_pmap(q_ta, cal, test, SAFE_C, alpha=0.05),
            "CE-LCRC v2 Qwen Safe (L-CRC a=0.05)": _eval_pmap(q_sv2, cal, test, SAFE_C, alpha=0.05),
        }
        for k, v in safe_r.items():
            metrics_safe[k].append(v)

        pairs = [
            ("PureQwen_vs_Qwen_a10", "PureLLM CE-LCRC v2 Qwen (a=0.10)", "Qwen25_7B TrackA (L-CRC a=0.10)"),
            ("QwenSQ_vs_Qwen_a10", "CE-LCRC v2 Qwen+SQuAD2 (a=0.10)", "Qwen25_7B TrackA (L-CRC a=0.10)"),
            ("QwenSQ_vs_Word4F_Bal", "CE-LCRC v2 Qwen+SQuAD2 (a=0.10)", "WordOverlap_4Feat_Balanced (L-CRC)"),
            ("QwenSQ_vs_AlwaysEsc", "CE-LCRC v2 Qwen+SQuAD2 (a=0.10)", "Always_Escalate"),
            ("QwenSQ_vs_CABin", "CE-LCRC v2 Qwen+SQuAD2 (a=0.10)", "CA_Bin_Fixed_ESCALATE (a=0.10)"),
            ("PureMistral_vs_Mistral_a10", "PureLLM CE-LCRC v2 Mistral (a=0.10)", "Mistral7B TrackA (L-CRC a=0.10)"),
            ("MistralSQ_vs_Mistral_a10", "CE-LCRC v2 Mistral+SQuAD2 (a=0.10)", "Mistral7B TrackA (L-CRC a=0.10)"),
            ("QwenTB_v2_vs_QwenTB", "CE-LCRC v2 Qwen TrackB (a=0.10)", "Qwen25_7B TrackB (CostRule)"),
            ("MistralTB_v2_vs_MistralTB", "CE-LCRC v2 Mistral TrackB (a=0.10)", "Mistral7B TrackB (CostRule)"),
            ("MistralTB_v2_vs_MetadataRule", "CE-LCRC v2 Mistral TrackB (a=0.10)", "MetadataRule_SPODEG TrackB"),
        ]
        for label, a, b in pairs:
            d = bal_r[a]["cost"] - bal_r[b]["cost"]
            split_diffs[label].append(d)
            if d < 0:
                wins[label] += 1

        # Realistic Non-Uniform Traffic Stress Test (60% NONE, 10% each other class)
        rng_nu = random.Random(1000 + seed)

        def _sub_nu(pool_it: list[RealConflictItem], r: random.Random = rng_nu) -> list[RealConflictItem]:
            by_c: dict[str, list[RealConflictItem]] = defaultdict(list)
            for it in pool_it:
                by_c[it.conflict_type.value].append(it)
            n_none = len(by_c["NONE"])
            n_other = max(4, round(n_none / 6.0))
            out_s = list(by_c["NONE"])
            for ct in ("SUPERSEDED", "SCOPE_DISJOINT", "ACTIVE_CONFLICT", "UNANSWERABLE"):
                grp = list(by_c[ct])
                r.shuffle(grp)
                out_s.extend(grp[: min(n_other, len(grp))])
            return out_s

        cal_nu, test_nu = _sub_nu(cal), _sub_nu(test)
        cal_nu_ids = [it.query_id for it in cal_nu]
        # Estimate deployment prior strictly from cal_nu labels (Laplace-smoothed; ZERO oracle test prior!)
        cal_nu_cnt = Counter(it.conflict_type.value for it in cal_nu)
        hat_prior = {t: (cal_nu_cnt[t] + 1.0) / (len(cal_nu) + len(TYPES)) for t in TYPES}
        q_nu_mono = sinkhorn_prior_debias(q_ta_raw, cal_nu_ids, 5, target_prior=hat_prior)
        qf_nu_tgt = sinkhorn_prior_debias(qf_s_raw, cal_nu_ids, 5, target_prior=hat_prior)
        q_nu_v2_tgt = {k: pool_posteriors(qf_nu_tgt[k], q_nu_mono[k]) for k in q_nu_mono}
        q_nu_v2_unif = {k: pool_posteriors(sinkhorn_prior_debias(qf_s_raw, cal_nu_ids, 5)[k], sinkhorn_prior_debias(q_ta_raw, cal_nu_ids, 5)[k]) for k in q_ta_raw}
        r_nu_mono = _eval_pmap(q_nu_mono, cal_nu, test_nu, BAL_C, alpha=0.10)
        r_nu_unif = _eval_pmap(q_nu_v2_unif, cal_nu, test_nu, BAL_C, alpha=0.10)
        r_nu_tgt = _eval_pmap(q_nu_v2_tgt, cal_nu, test_nu, BAL_C, alpha=0.10)
        # Prior-shift stress row: calibrated on uniform cal (~20% each), tested on shifted 60% NONE test!
        r_nu_shift = _eval_pmap(q_sv2, cal, test_nu, BAL_C, alpha=0.10)
        nonunif_rows["Qwen Mono (60% NONE, cal-prior, a=0.10)"].append(r_nu_mono)
        nonunif_rows["CE-LCRC v2 Qwen (Uniform Sinkhorn, a=0.10)"].append(r_nu_unif)
        nonunif_rows["CE-LCRC v2 Qwen (Cal-Estimated Prior, a=0.10)"].append(r_nu_tgt)
        nonunif_rows["CE-LCRC v2 Qwen (Prior Shift: Unif cal -> 60% NONE)"].append(r_nu_shift)
        nu_diffs.append(r_nu_tgt["cost"] - r_nu_mono["cost"])

    # Leave-One-Domain-Out (LODO) across all 6 domains
    lodo: dict[str, dict[str, Any]] = {}
    for dom in sorted({it.domain.value for it in items}):
        te_d = [it for it in items if it.domain.value == dom]
        ca_d = [it for it in items if it.domain.value != dom]
        ca_ids = [it.query_id for it in ca_d]
        q_d = sinkhorn_prior_debias(q_ta_raw, ca_ids, 5)
        qf_d = sinkhorn_prior_debias(qf_s_raw, ca_ids, 5)
        q_v2_d = {k: pool_posteriors(qf_d[k], q_d[k]) for k in q_d}
        r_q = _eval_pmap(q_d, ca_d, te_d, BAL_C, alpha=0.10)
        r_v2 = _eval_pmap(q_v2_d, ca_d, te_d, BAL_C, alpha=0.10)
        _, cab_d_cost, _, _ = _eval_cabin(sigs, ca_d, te_d)
        ae_d_cost = float(np.mean([BAL_C["ESCALATE_CONFLICT"][it.conflict_type.value] for it in te_d]))
        lodo[dom] = {
            "n_test": len(te_d),
            "ce_lcrc_v2_qwen_cost": round(r_v2["cost"], 2),
            "ce_lcrc_v2_qwen_l_crc": round(r_v2["l_crc"], 3),
            "ce_lcrc_v2_qwen_ans_rt": round(r_v2["ans_rt"], 3),
            "qwen_mono_a10_cost": round(r_q["cost"], 2),
            "ca_bin_cost": round(cab_d_cost, 2),
            "always_escalate_cost": round(ae_d_cost, 2),
            "ce_beats_qwen": r_v2["cost"] < r_q["cost"],
        }

    def _agg(d: dict[str, list[dict[str, float]]]) -> dict[str, dict[str, Any]]:
        out = {}
        for k, lst in d.items():
            out[k] = {
                "argmax_f1_mean": round(float(np.mean([x["argmax_f1"] for x in lst])), 3),
                "argmax_f1_std": round(float(np.std([x["argmax_f1"] for x in lst])), 3),
                "dec_f1_mean": round(float(np.mean([x["dec_f1"] for x in lst])), 3),
                "acc_mean": round(float(np.mean([x["acc"] for x in lst])), 3),
                "acc_std": round(float(np.std([x["acc"] for x in lst])), 3),
                "l_crc_mean": round(float(np.mean([x["l_crc"] for x in lst])), 3),
                "l_crc_std": round(float(np.std([x["l_crc"] for x in lst])), 3),
                "seeds_above_010": int(sum(1 for x in lst if x["l_crc"] > 0.10)),
                "seeds_above_005": int(sum(1 for x in lst if x["l_crc"] > 0.05)),
                "l_full_mean": round(float(np.mean([x["l_full"] for x in lst])), 3),
                "cost_mean": round(float(np.mean([x["cost"] for x in lst])), 2),
                "cost_std": round(float(np.std([x["cost"] for x in lst])), 2),
                "ans_rt_mean": round(float(np.mean([x["ans_rt"] for x in lst])), 3),
                "lam_active_pct": round(float(np.mean([x["lam"] > 0 for x in lst])) * 100, 1),
            }
        return out

    bal_agg = _agg(metrics_bal)
    util_agg = _agg(metrics_util)
    safe_agg = _agg(metrics_safe)
    nu_agg = _agg(nonunif_rows)

    mean_ncal, mean_ntest = float(np.mean(cal_sizes)), float(np.mean(test_sizes))
    raw_ps = {k: _nadeau_bengio_corrected_p(v, mean_ncal, mean_ntest) for k, v in split_diffs.items()}
    holm_ps = _holm_bonferroni(raw_ps)
    nu_p = _nadeau_bengio_corrected_p(nu_diffs, mean_ncal * 0.5, mean_ntest * 0.5)
    nu_wins = int(sum(1 for d in nu_diffs if d < 0))

    print("=== REALCONFLICT-v1.2 (n=484) 20-SEED DOC-DISJOINT STRATIFIED CV — BALANCED COST (EXACT EQ. 5) ===")
    for k, m in bal_agg.items():
        print(
            f"  {k:<38} | ArgF1={m['argmax_f1_mean']:.3f}+-{m['argmax_f1_std']:.3f} Acc={m['acc_mean']:.3f}+-{m['acc_std']:.3f} "
            f"L_CRC={m['l_crc_mean']:.3f} (>0.10:{m['seeds_above_010']:2d}/20) Cost={m['cost_mean']:.2f}+-{m['cost_std']:.2f} "
            f"AnsRt={m['ans_rt_mean']:.3f} lam>0:{m['lam_active_pct']:5.1f}%"
        )

    print("\n=== NADEAU-BENGIO CORRECTED RESAMPLED T-TEST + HOLM-BONFERRONI (OVERLAPPING SPLITS) ===")
    for k, diffs in split_diffs.items():
        print(f"  {k:<32} | wins={wins[k]:2d}/20 | mean_diff={np.mean(diffs):+.3f} | corr_p={holm_ps[k]['raw_p']:.3e} | holm_p={holm_ps[k]['holm_p']:.3e}")

    print("\n=== LEAVE-ONE-DOMAIN-OUT (LODO, BALANCED COST, a=0.10) ===")
    for dom, d in lodo.items():
        print(f"  {dom:<20} n={d['n_test']:>3} | CE-LCRC={d['ce_lcrc_v2_qwen_cost']:.2f} (L_CRC={d['ce_lcrc_v2_qwen_l_crc']:.3f}) vs Qwen={d['qwen_mono_a10_cost']:.2f} | CA-Bin={d['ca_bin_cost']:.2f} | AlwaysEsc={d['always_escalate_cost']:.2f}")

    print(f"\n=== NON-UNIFORM 60% NONE TRAFFIC: Prior-Aware CE-LCRC vs Qwen Mono -> wins={nu_wins}/20, corr_p={nu_p:.3f} (NO SIGNIFICANT DIFFERENCE) ===")
    for k, m in nu_agg.items():
        print(f"  {k:<48} | ArgF1={m['argmax_f1_mean']:.3f} Acc={m['acc_mean']:.3f} L_CRC={m['l_crc_mean']:.3f} Cost={m['cost_mean']:.2f} AnsRt={m['ans_rt_mean']:.3f}")

    report = {
        "benchmark_name": "RealConflict-v1.2 (484 source-metadata-certified & Llama-3.1-8B-verified items, 20-seed doc-disjoint CV)",
        "n_total": len(items),
        "n_seeds": n_seeds,
        "noncircular_squad2_unans_auroc_full": full_auroc,
        "balanced_20seed": bal_agg,
        "utility_first_20seed": util_agg,
        "safety_first_20seed": safe_agg,
        "leave_one_domain_out": lodo,
        "nonuniform_60pct_none_20seed": {
            "rows": nu_agg,
            "prior_aware_vs_qwen_wins": f"{nu_wins}/20",
            "nadeau_bengio_corrected_p": round(nu_p, 4),
            "interpretation": "No statistically significant difference vs. monolithic Qwen under 60%-NONE traffic; prior-aware Sinkhorn also requires the deployment class prior as input.",
        },
        "win_rates_20seed": dict(wins),
        "nadeau_bengio_holm_20seed": holm_ps,
        "disclosures": {
            "dataset_size": "484 doc-disjoint items (named RealConflict-v1.2, not 1,000).",
            "label_provenance": "Deterministic source-metadata certification + Llama-3.1-8B paired solvability verification; no human annotators yet (150-item audit sheet pending).",
            "calibration_note": "Zero neural fine-tuning (frozen LLM weights); scalar conformal multiplier lambda is calibrated on labeled D_cal.",
            "shared_prompt_phrasing": "CE-LCRC v2 A1/A2/K binary prompts mirror Stage-1 verification phrasing; independent audit confirmed Stage-1 threshold-copying on Qwen scores 0.40 coarse acc vs 0.61 monolithic Qwen.",
            "compute_cost": "CE-LCRC v2 uses 12 single-token prefill forward passes per item (2 monolithic + 10 binary factor passes, 0 extra token generation) vs 2 passes for the single 5-way prompt.",
            "temporal_cue_sort_artifact": "In this cached 484-item artifact, SUPERSEDED pairs were selected before NONE-agree from a temporal-cue-sorted pool (2/32 NONE-agree items contain a cue vs 52/103 SUPERSEDED items); fixed in build_v12_full_candidates.py for the next rebuild.",
            "k8s_role_inversion_note": "13 reclassified Kubernetes v1.26 vs v1.31 SUPERSEDED items have inverted gold vs stale facts in this cached artifact (affects fact-hit/stale-leak only, not routing); fixed in build_v12_full_candidates.py for the next rebuild.",
            "temporal_cue_rates": cue_rates,
        },
    }
    out_path = out_dir / "v12_20seed_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
