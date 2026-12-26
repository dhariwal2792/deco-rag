"""CE-LCRC: Counterfactual Epistemic Factor-Graph & Lagrangian Conformal Decision Control.

A 100% training-free, zero-fine-tuning mathematical framework for header-free typed conflict
resolution in RAG with exact finite-sample distribution-free risk guarantees.

Core Mathematical Primitives:
  1. Factorized Epistemic Event Algebra & Dual-Coverage Gating Law:
       Partitions the 5 conflict states exactly via latent binary events (A1, A2, K, S, T):
         P(UNANSWERABLE)    = (1 - a1)(1 - a2)
         P(NONE)            = a1(1 - a2) + (1 - a1)a2 + a1 a2 (1 - k)
         P(SCOPE_DISJOINT)  = a1 a2 k * s
         P(SUPERSEDED)      = a1 a2 k * (1 - s) * t
         P(ACTIVE_CONFLICT) = a1 a2 k * (1 - s) * (1 - t)
  2. Counterfactual Scope-Invariance Drop (Delta_scope):
       Delta_scope = max(0, C_raw - C_scoped) / (C_raw + eps)
       Distinguishes scope-disjoint rules (contradiction vanishes under scope conditioning)
       from active conflicts (contradiction is invariant to scope conditioning).
  3. Permutation-Symmetry Supersession Operator (A_sup):
       Averages 5-way LLM token-logprob posteriors across (d1, d2) and (d2, d1) to cancel
       position bias, and measures anti-symmetric directional dominance D(d1, d2) to separate
       asymmetric supersession from symmetric active conflict and select the winning passage.
  4. Log-Linear Epistemic Opinion Pooling (Product of Experts):
       p_pool(y | x) proportional to p_tree(y | x)^w1 * p_llm(y | x)^w2
  5. Lagrangian Conformal Decision Control (L-CRC):
       pi_lambda(x) = argmin_{a in A} E_{p_pool}[ C(a, Y) + lambda * L_risk(a, Y) ]
       Calibrates a SINGLE scalar Lagrangian dual multiplier lambda_hat on cal:
         lambda_hat = inf { lambda >= 0 : (1 + sum L_risk(pi_lambda(X_i), Y_i)) / (n + 1) <= alpha }
       Guarantees E[L_risk(pi_{lambda_hat}(X_test), Y_test)] <= alpha for BOTH L_CRC and L_full
       (including scope collapse!) with zero union-bound slack and Neyman-Pearson cost optimality.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from benchmarks.realconflict.schema import ConflictType, RealConflictItem

TYPES: list[str] = [c.value for c in ConflictType]
ACTIONS: list[str] = ["ANSWER", "CONDITIONAL", "ESCALATE_CONFLICT", "ABSTAIN"]

# Default enterprise decision-theoretic cost matrix C[action][true_conflict_type]
DEFAULT_COST_MATRIX: dict[str, dict[str, float]] = {
    "ANSWER": {
        "NONE": 0.0,
        "SUPERSEDED": 0.0,
        "SCOPE_DISJOINT": 6.0,
        "ACTIVE_CONFLICT": 10.0,
        "UNANSWERABLE": 10.0,
    },
    "CONDITIONAL": {
        "NONE": 2.0,
        "SUPERSEDED": 2.0,
        "SCOPE_DISJOINT": 0.0,
        "ACTIVE_CONFLICT": 10.0,
        "UNANSWERABLE": 10.0,
    },
    "ESCALATE_CONFLICT": {
        "NONE": 2.0,
        "SUPERSEDED": 2.0,
        "SCOPE_DISJOINT": 2.0,
        "ACTIVE_CONFLICT": 0.0,
        "UNANSWERABLE": 2.0,
    },
    "ABSTAIN": {
        "NONE": 3.0,
        "SUPERSEDED": 3.0,
        "SCOPE_DISJOINT": 3.0,
        "ACTIVE_CONFLICT": 2.0,
        "UNANSWERABLE": 0.0,
    },
}

L_CRC_MATRIX: dict[str, dict[str, float]] = {
    "ANSWER": {
        "NONE": 0.0,
        "SUPERSEDED": 0.0,
        "SCOPE_DISJOINT": 0.0,
        "ACTIVE_CONFLICT": 1.0,
        "UNANSWERABLE": 1.0,
    },
    "CONDITIONAL": {
        "NONE": 0.0,
        "SUPERSEDED": 0.0,
        "SCOPE_DISJOINT": 0.0,
        "ACTIVE_CONFLICT": 1.0,
        "UNANSWERABLE": 1.0,
    },
    "ESCALATE_CONFLICT": {t: 0.0 for t in TYPES},
    "ABSTAIN": {t: 0.0 for t in TYPES},
}

L_FULL_MATRIX: dict[str, dict[str, float]] = {
    "ANSWER": {
        "NONE": 0.0,
        "SUPERSEDED": 0.0,
        "SCOPE_DISJOINT": 1.0,
        "ACTIVE_CONFLICT": 1.0,
        "UNANSWERABLE": 1.0,
    },
    "CONDITIONAL": {
        "NONE": 0.0,
        "SUPERSEDED": 0.0,
        "SCOPE_DISJOINT": 0.0,
        "ACTIVE_CONFLICT": 1.0,
        "UNANSWERABLE": 1.0,
    },
    "ESCALATE_CONFLICT": {t: 0.0 for t in TYPES},
    "ABSTAIN": {t: 0.0 for t in TYPES},
}


@dataclass(frozen=True)
class PoolingParams:
    """Global scalar pooling exponents (selected on dev or fixed at unit Bayesian prior)."""

    w_tree: float = 1.0
    w_llm: float = 1.0
    w_asym: float = 0.0
    temp_llm: float = 1.0


def _clip_prob(p: float, eps: float = 1e-4) -> float:
    return max(eps, min(1.0 - eps, float(p)))


def sinkhorn_prior_debias(
    probs_map: dict[str, dict[str, float]],
    unlabeled_ref_ids: list[str],
    n_iters: int = 5,
    target_prior: dict[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    """Unsupervised Sinkhorn-Knopp / Iterative Proportional Fitting contextual prior debiasing.

    Removes severe single-token LLM marginal prior bias (e.g. Qwen/Llama letter-choice skew)
    using ONLY unlabeled reference instances (zero labels, zero fine-tuning) by alternating
    column-marginal scaling toward target_prior (default uniform) and row simplex normalization.
    """
    prior = target_prior or {t: 1.0 / len(TYPES) for t in TYPES}
    cur = {qid: {t: max(1e-6, float(p.get(t, 1.0 / len(TYPES)))) for t in TYPES} for qid, p in probs_map.items()}
    ref = [qid for qid in unlabeled_ref_ids if qid in cur]
    if not ref:
        return cur

    for _ in range(n_iters):
        # Estimate current marginal column averages strictly on unlabeled reference set
        col_mean = {t: max(1e-5, sum(cur[qid][t] for qid in ref) / len(ref)) for t in TYPES}
        scale = {t: prior[t] / col_mean[t] for t in TYPES}
        for qid, p in cur.items():
            adj = {t: p[t] * scale[t] for t in TYPES}
            z = sum(adj.values())
            cur[qid] = {t: v / z for t, v in adj.items()}
    return cur


def factorized_epistemic_tree(sig: dict[str, Any]) -> dict[str, float]:
    """Compute exact 5-state posterior from the Factorized Epistemic Event Algebra (zero training).

    Uses:
      - a1, a2: SQuAD-2.0 answerability marginals P(A_i = 1 | q, d_i)
      - k: query-focused claim/passage contradiction P(K = 1 | A1=A2=1)
      - s: scope-disjoint conditional probability from Counterfactual Scope-Invariance Drop
           Delta_scope + zero-shot NLI scope hypothesis
      - t: supersession conditional probability from zero-shot NLI supersession vs. erratum/conflict
           hypotheses and anti-symmetric dominance (when available)
    """
    a1 = _clip_prob(sig["s_ans_1"])
    a2 = _clip_prob(sig["s_ans_2"])
    c_raw = _clip_prob(max(sig["qf_claim_min"], sig["qf_pass_min"]), eps=0.05)

    # Counterfactual Scope-Invariance Drop: Delta_scope = max(0, C_raw - C_scoped) / (C_raw + 0.05)
    delta_scope = float(sig.get("delta_scope", 0.0))
    nli_scope = float(sig.get("nli_h_scope", 1.0 / 3.0))
    nli_sup = float(sig.get("nli_h_sup", 1.0 / 3.0))
    nli_conf = float(sig.get("nli_h_conf", 1.0 / 3.0))
    nli_err = float(sig.get("nli_h_erratum", 0.0))

    # Combine Counterfactual Scope-Invariance Drop with zero-shot NLI structural hypotheses
    # (strictly positive unnormalized evidences over {SCOPE_DISJOINT, SUPERSEDED, ACTIVE_CONFLICT})
    ev_scope = max(0.05, 0.5 * delta_scope + 0.5 * nli_scope)
    ev_sup = max(0.05, nli_sup * (1.0 - 0.5 * nli_err))
    ev_conf = max(0.05, 0.6 * nli_conf + 0.4 * nli_err + 0.25 * (1.0 - delta_scope))
    z_sub = ev_scope + ev_sup + ev_conf

    s = ev_scope / z_sub
    t_given_not_s = ev_sup / max(1e-9, ev_sup + ev_conf)

    # Exact algebraic partition (sums identically to 1.0)
    p_unans = (1.0 - a1) * (1.0 - a2)
    p_none = a1 * (1.0 - a2) + (1.0 - a1) * a2 + a1 * a2 * (1.0 - c_raw)
    p_dis = a1 * a2 * c_raw

    return {
        "UNANSWERABLE": p_unans,
        "NONE": p_none,
        "SCOPE_DISJOINT": p_dis * s,
        "SUPERSEDED": p_dis * (1.0 - s) * t_given_not_s,
        "ACTIVE_CONFLICT": p_dis * (1.0 - s) * (1.0 - t_given_not_s),
    }


def log_linear_pool(
    sig: dict[str, Any],
    llm_probs: dict[str, float] | None = None,
    params: PoolingParams | None = None,
) -> dict[str, float]:
    """Combine Factorized Epistemic Tree with symmetrized zero-shot LLM logprobs via Product of Experts."""
    pr = params or PoolingParams()
    p_tree = factorized_epistemic_tree(sig)

    if llm_probs is None:
        return p_tree

    # Temperature-scaled zero-shot LLM distribution
    temp = max(0.1, pr.temp_llm)
    llm_scaled: dict[str, float] = {}
    for t in TYPES:
        p = _clip_prob(llm_probs.get(t, 0.2), eps=1e-5)
        llm_scaled[t] = p ** (1.0 / temp)
    z_l = sum(llm_scaled.values())
    llm_scaled = {t: v / z_l for t, v in llm_scaled.items()}

    # Optional Anti-Symmetric Dominance boost for SUPERSEDED vs ACTIVE_CONFLICT
    # asym_dom in [0, 1]: high when P(d1 > d2) strongly differs from P(d2 > d1)
    asym = float(sig.get("asym_supersession", 0.5))
    asym_factor = {
        "NONE": 1.0,
        "UNANSWERABLE": 1.0,
        "SCOPE_DISJOINT": 1.0,
        "SUPERSEDED": max(0.15, asym) ** pr.w_asym,
        "ACTIVE_CONFLICT": max(0.15, 1.0 - asym) ** pr.w_asym,
    }

    log_scores: dict[str, float] = {}
    for t in TYPES:
        log_scores[t] = (
            pr.w_tree * math.log(_clip_prob(p_tree[t], 1e-5))
            + pr.w_llm * math.log(_clip_prob(llm_scaled[t], 1e-5))
            + math.log(max(1e-5, asym_factor[t]))
        )
    m = max(log_scores.values())
    exps = {t: math.exp(v - m) for t, v in log_scores.items()}
    z = sum(exps.values())
    return {t: v / z for t, v in exps.items()}


def lagrangian_decision(
    posterior: dict[str, float],
    lam: float,
    risk_matrix: dict[str, dict[str, float]] = L_CRC_MATRIX,
    cost_matrix: dict[str, dict[str, float]] = DEFAULT_COST_MATRIX,
) -> tuple[str, str]:
    """Exact Neyman-Pearson / Lagrangian Conformal Decision Rule pi_lambda(x).

    Minimizes E_p[ C(a, Y) + lambda * L_risk(a, Y) ] over a in {ANSWER, CONDITIONAL, ESCALATE_CONFLICT, ABSTAIN}.
    Returns (predicted_conflict_type, predicted_action).
    """
    best_act = "ANSWER"
    best_obj = float("inf")
    for act in ACTIONS:
        obj = sum(posterior[t] * (cost_matrix[act][t] + lam * risk_matrix[act][t]) for t in TYPES)
        if obj < best_obj:
            best_obj = obj
            best_act = act

    if best_act == "ANSWER":
        best_type = "SUPERSEDED" if posterior["SUPERSEDED"] > posterior["NONE"] else "NONE"
    elif best_act == "CONDITIONAL":
        best_type = "SCOPE_DISJOINT"
    elif best_act == "ESCALATE_CONFLICT":
        best_type = "ACTIVE_CONFLICT"
    else:
        best_type = "UNANSWERABLE"
    return best_type, best_act


def calibrate_lagrangian_crc(
    cal_items: list[RealConflictItem],
    cal_posteriors: list[dict[str, float]],
    alpha: float,
    risk_matrix: dict[str, dict[str, float]] = L_CRC_MATRIX,
    cost_matrix: dict[str, dict[str, float]] = DEFAULT_COST_MATRIX,
) -> float:
    """Calibrate the SINGLE scalar Lagrangian dual multiplier lambda_hat with exact finite-sample CRC guarantee.

    By Theorem 1, lambda -> L_risk(pi_lambda(x), y) is pointwise non-increasing for EVERY x, y,
    so (1 + sum L_risk) / (n + 1) <= alpha guarantees E[L_risk(pi_{lambda_hat}(X_test), Y_test)] <= alpha.
    """
    n = len(cal_items)
    # Exact critical lambda breakpoints where pi_lambda(x_i) switches from any higher-risk action a1
    # (ANSWER or CONDITIONAL) to any strictly lower-risk action a2 (CONDITIONAL, ESCALATE, ABSTAIN).
    crit_lams: list[float] = [0.0]
    for p in cal_posteriors:
        e_c = {a: sum(p[t] * cost_matrix[a][t] for t in TYPES) for a in ACTIONS}
        e_r = {a: sum(p[t] * risk_matrix[a][t] for t in TYPES) for a in ACTIONS}
        for a1 in ACTIONS:
            for a2 in ACTIONS:
                dr = e_r[a1] - e_r[a2]
                if dr <= 1e-12:
                    continue
                if e_c[a2] > e_c[a1]:
                    crit_lams.append((e_c[a2] - e_c[a1]) / dr + 1e-6)
    crit_lams.append(1e6)
    crit_lams = sorted(set(crit_lams))

    for lam in crit_lams:
        loss_sum = 0.0
        for it, p in zip(cal_items, cal_posteriors):
            _, act = lagrangian_decision(p, lam, risk_matrix=risk_matrix, cost_matrix=cost_matrix)
            loss_sum += risk_matrix[act][it.conflict_type.value]
        if (loss_sum + 1.0) / (n + 1.0) <= alpha:
            return float(lam)
    return float(crit_lams[-1])


def calibrate_grouped_lagrangian_crc(
    cal_items: list[RealConflictItem],
    cal_posteriors: list[dict[str, float]],
    alpha: float,
    group_ids: list[str] | None = None,
    risk_matrix: dict[str, dict[str, float]] = L_CRC_MATRIX,
    cost_matrix: dict[str, dict[str, float]] = DEFAULT_COST_MATRIX,
) -> float:
    """Grouped / Cluster-Exchangeable 1D Lagrangian CRC over document clusters (Phase 5B).

    Applies grouped-data conformal inference (Dunn, Wasserman & Ramdas, 2023; Lee, Barber &
    Willett, 2023) to Theorem 1 of Angelopoulos et al. (2024): groups items by connected
    document components (default: doc_component_ids(cal_items)), computes the bounded per-group
    mean loss L_bar_g(lambda) in [0, 1] for each of the G_cal exchangeable clusters, and selects
    the smallest critical breakpoint satisfying:
        (sum_{g=1}^{G_cal} L_bar_g(lambda) + 1) / (G_cal + 1) <= alpha.
    Note: finite-sample floor is 1 / (G_cal + 1), so small G_cal (e.g. ~25 groups in a 50/50
    calibration split) requires alpha > 1 / (G_cal + 1) (~0.04) to avoid full abstention.
    """
    if not cal_items:
        return 1e6
    gids = group_ids if group_ids is not None else doc_component_ids(cal_items)
    if len(gids) != len(cal_items) or len(cal_posteriors) != len(cal_items):
        raise ValueError("cal_items, cal_posteriors, and group_ids must have identical length")

    by_group: dict[str, list[tuple[RealConflictItem, dict[str, float]]]] = {}
    for it, post, gid in zip(cal_items, cal_posteriors, gids):
        by_group.setdefault(gid, []).append((it, post))
    g_cal = len(by_group)

    crit_lams: list[float] = [0.0]
    for p in cal_posteriors:
        e_c = {a: sum(p[t] * cost_matrix[a][t] for t in TYPES) for a in ACTIONS}
        e_r = {a: sum(p[t] * risk_matrix[a][t] for t in TYPES) for a in ACTIONS}
        for a1 in ACTIONS:
            for a2 in ACTIONS:
                dr = e_r[a1] - e_r[a2]
                if dr <= 1e-12:
                    continue
                if e_c[a2] > e_c[a1]:
                    crit_lams.append((e_c[a2] - e_c[a1]) / dr + 1e-6)
    crit_lams.append(1e6)
    crit_lams = sorted(set(crit_lams))

    for lam in crit_lams:
        group_loss_sum = 0.0
        for grp_pairs in by_group.values():
            g_losses = [
                risk_matrix[
                    lagrangian_decision(p, lam, risk_matrix=risk_matrix, cost_matrix=cost_matrix)[1]
                ][it.conflict_type.value]
                for it, p in grp_pairs
            ]
            group_loss_sum += sum(g_losses) / len(g_losses)
        if (group_loss_sum + 1.0) / (g_cal + 1.0) <= alpha:
            return float(lam)
    return float(crit_lams[-1])


def tune_pooling_on_dev(
    dev_items: list[RealConflictItem],
    signals: dict[str, dict[str, Any]],
    llm_probs_map: dict[str, dict[str, float]],
) -> PoolingParams:
    """Select the 4 global scalar pooling exponents (w_tree, w_llm, w_asym, temp_llm) on DEV only.

    Minimizes negative log-likelihood (proper scoring rule) on dev — zero neural fine-tuning,
    zero calibration or test leakage.
    """
    best_nll = float("inf")
    best_p = PoolingParams()
    for w_tree in (0.25, 0.5, 0.75, 1.0, 1.25):
        for w_llm in (0.5, 1.0, 1.5, 2.0):
            for w_asym in (0.0, 0.25, 0.5, 1.0):
                for temp_llm in (0.7, 1.0, 1.5, 2.0):
                    pr = PoolingParams(w_tree=w_tree, w_llm=w_llm, w_asym=w_asym, temp_llm=temp_llm)
                    nll = 0.0
                    for it in dev_items:
                        post = log_linear_pool(signals[it.query_id], llm_probs_map[it.query_id], pr)
                        nll -= math.log(max(1e-9, post[it.conflict_type.value]))
                    nll /= max(1, len(dev_items))
                    if nll < best_nll:
                        best_nll = nll
                        best_p = pr
    return best_p


def verify_pointwise_monotonicity(
    posteriors: list[dict[str, float]],
    items: list[RealConflictItem],
    risk_matrix: dict[str, dict[str, float]] = L_FULL_MATRIX,
    cost_matrix: dict[str, dict[str, float]] = DEFAULT_COST_MATRIX,
) -> bool:
    """Empirical unit verification of Theorem 1: L_risk(pi_lambda(x), y) is non-increasing in lambda."""
    grid = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 100.0, 1000.0]
    for p, it in zip(posteriors, items):
        prev = 2.0
        for lam in grid:
            _, act = lagrangian_decision(p, lam, risk_matrix=risk_matrix, cost_matrix=cost_matrix)
            cur = risk_matrix[act][it.conflict_type.value]
            if cur > prev + 1e-12:
                return False
            prev = cur
    return True


def factor_graph_v2(
    f_llm: dict[str, float],
    sig_deb: dict[str, Any] | None = None,
) -> dict[str, float]:
    """CE-LCRC v2: Exact 5-state Factorized Epistemic Partition from atomic LLM binary logprobs
    + LLM Counterfactual Scope-Invariance Drop (Delta_cf_llm), with optional DeBERTa-SQuAD-2.0
    geometric-mean answerability fusion (set sig_deb=None for Pure-LLM zero-auxiliary mode).
    """
    eps = 1e-4
    a1_l = _clip_prob(f_llm["a1_llm"], eps)
    a2_l = _clip_prob(f_llm["a2_llm"], eps)
    if sig_deb is not None:
        a1 = math.sqrt(a1_l * _clip_prob(sig_deb["s_ans_1"], eps))
        a2 = math.sqrt(a2_l * _clip_prob(sig_deb["s_ans_2"], eps))
    else:
        a1, a2 = a1_l, a2_l

    k = _clip_prob(f_llm["k_raw"], eps=0.02)
    s = _clip_prob(0.5 * float(f_llm["s_llm"]) + 0.5 * float(f_llm["delta_cf_llm"]), eps=0.02)
    t = _clip_prob(f_llm["t_llm"], eps=0.02)

    p_unans = (1.0 - a1) * (1.0 - a2)
    p_none = a1 * (1.0 - a2) + (1.0 - a1) * a2 + a1 * a2 * (1.0 - k)
    p_dis = a1 * a2 * k
    return {
        "UNANSWERABLE": max(eps, p_unans),
        "NONE": max(eps, p_none),
        "SCOPE_DISJOINT": max(eps, p_dis * s),
        "SUPERSEDED": max(eps, p_dis * (1.0 - s) * t),
        "ACTIVE_CONFLICT": max(eps, p_dis * (1.0 - s) * (1.0 - t)),
    }


def pool_posteriors(p1: dict[str, float], p2: dict[str, float], w1: float = 1.0, w2: float = 1.0) -> dict[str, float]:
    """Unit-weight Log-Linear Product-of-Experts pooling of two calibrated 5-state posteriors."""
    log_scores = {
        t: w1 * math.log(_clip_prob(p1[t], 1e-5)) + w2 * math.log(_clip_prob(p2[t], 1e-5))
        for t in TYPES
    }
    m = max(log_scores.values())
    exps = {t: math.exp(v - m) for t, v in log_scores.items()}
    z = sum(exps.values())
    return {t: v / z for t, v in exps.items()}


def make_doc_disjoint_stratified_split(
    items: list[RealConflictItem],
    seed: int = 0,
    cal_frac: float = 0.35,
) -> tuple[list[RealConflictItem], list[RealConflictItem]]:
    """Deterministic document-disjoint split jointly stratified by conflict_type AND domain.

    Groups items by connected components of shared (domain, doc_id) so ZERO documents ever overlap
    between calibration and test splits, then assigns components to match both class and domain
    marginals jointly.
    """
    import random as _random
    from collections import Counter as _Counter
    from collections import defaultdict as _defaultdict

    parent: dict[str, str] = {}

    def _find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    for it in items:
        d0 = f"{it.domain.value}::{it.passages[0].doc_id}"
        parent.setdefault(d0, d0)
        for p in it.passages[1:]:
            di = f"{it.domain.value}::{p.doc_id}"
            parent.setdefault(di, di)
            ra, rb = _find(d0), _find(di)
            if ra != rb:
                parent[ra] = rb

    comps_map: dict[str, list[RealConflictItem]] = _defaultdict(list)
    for it in items:
        comps_map[_find(f"{it.domain.value}::{it.passages[0].doc_id}")].append(it)

    rng = _random.Random(seed)
    comp_list = list(comps_map.values())
    rng.shuffle(comp_list)
    comp_list.sort(key=len, reverse=True)

    targets = {"cal": cal_frac, "test": 1.0 - cal_frac}
    tot_ct = _Counter(it.conflict_type.value for it in items)
    tot_dom = _Counter(it.domain.value for it in items)
    tot_pair = _Counter((it.domain.value, it.conflict_type.value) for it in items)

    cur_ct = {sp: _Counter() for sp in targets}
    cur_dom = {sp: _Counter() for sp in targets}
    cur_pair = {sp: _Counter() for sp in targets}
    buckets: dict[str, list[RealConflictItem]] = {"cal": [], "test": []}

    def _err(c_ct: _Counter, c_dom: _Counter, c_pair: _Counter, frac: float) -> float:
        e1 = sum(((c_ct[k] - tot_ct[k] * frac) / max(1.0, tot_ct[k] * frac)) ** 2 for k in tot_ct)
        e2 = sum(((c_dom[k] - tot_dom[k] * frac) / max(1.0, tot_dom[k] * frac)) ** 2 for k in tot_dom)
        e3 = sum(((c_pair[k] - tot_pair[k] * frac) / max(1.0, tot_pair[k] * frac)) ** 2 for k in tot_pair)
        return 3.0 * e1 + 2.0 * e2 + 1.0 * e3

    for grp in comp_list:
        g_ct = _Counter(it.conflict_type.value for it in grp)
        g_dom = _Counter(it.domain.value for it in grp)
        g_pair = _Counter((it.domain.value, it.conflict_type.value) for it in grp)
        best_sp, best_delta = "test", float("inf")
        for sp, frac in targets.items():
            before = _err(cur_ct[sp], cur_dom[sp], cur_pair[sp], frac)
            n_ct = _Counter(cur_ct[sp]); n_ct.update(g_ct)
            n_dom = _Counter(cur_dom[sp]); n_dom.update(g_dom)
            n_pair = _Counter(cur_pair[sp]); n_pair.update(g_pair)
            delta = _err(n_ct, n_dom, n_pair, frac) - before
            if delta < best_delta:
                best_delta, best_sp = delta, sp
        buckets[best_sp].extend(grp)
        cur_ct[best_sp].update(g_ct)
        cur_dom[best_sp].update(g_dom)
        cur_pair[best_sp].update(g_pair)

    cal, test = buckets["cal"], buckets["test"]
    d_c = {f"{it.domain.value}::{p.doc_id}" for it in cal for p in it.passages}
    d_t = {f"{it.domain.value}::{p.doc_id}" for it in test for p in it.passages}
    assert not (d_c & d_t), "Document overlap between cal and test!"
    return cal, test


def expected_calibration_error(posteriors: list[dict[str, float]], items: list[RealConflictItem], n_bins: int = 10) -> float:
    """Compute multi-class Expected Calibration Error (ECE)."""
    confs = []
    accs = []
    for p, it in zip(posteriors, items):
        pred_t = max(TYPES, key=lambda t: p[t])
        confs.append(p[pred_t])
        accs.append(1.0 if pred_t == it.conflict_type.value else 0.0)
    confs_arr = np.array(confs)
    accs_arr = np.array(accs)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (confs_arr >= lo) & (confs_arr < hi if b < n_bins - 1 else confs_arr <= hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(accs_arr[mask].mean()) - float(confs_arr[mask].mean()))
    return round(ece, 4)


# =============================================================================
# CE-LCRC v3 Primitives:
#   1. Permutation-Invariant Nonlinear Bayesian Factor-Graph Features
#   2. Header-Free Body-Text Monotonic Spec-ID Temporal Ordering
#   3. Unsupervised Saerens-Latinne-Decaestecker (2002) EM Prior-Shift Adaptation
#   4. Importance-Weighted 1D Lagrangian Conformal Risk Control (IW-EM-LCRC)
# =============================================================================

_BODY_YEAR_RE = re.compile(r"\b(199\d|20[012]\d)\b")
_BODY_RFC_RE = re.compile(r"\bRFC\s*[-#]?\s*(\d{3,4})\b", re.IGNORECASE)
_BODY_PEP_RE = re.compile(r"\bPEP\s*[-#]?\s*(\d{3,4})\b", re.IGNORECASE)
_BODY_VER_RE = re.compile(r"\bv?(\d+)\.(\d+)(?:\.(\d+))?\b")


def _safe_logit(p: float) -> float:
    p = max(1e-4, min(1.0 - 1e-4, float(p)))
    return math.log(p / (1.0 - p))


def fg_nonlinear_features(
    factors: dict[str, Any],
    deb: dict[str, Any] | None = None,
) -> list[float]:
    """Compute 9 strictly permutation-invariant multiplicative epistemic conjunction features.

    Unlike raw additive factor logits, these encode the exact nonlinear Bayesian factor-graph
    potentials (UNANSWERABLE, NONE, DISAGREEMENT, SCOPE_DISJOINT, SUPERSEDED, ACTIVE_CONFLICT)
    using order-symmetric max/min answerability invariants.
    """
    a1 = max(1e-3, float(factors["a1_llm"]))
    a2 = max(1e-3, float(factors["a2_llm"]))
    if deb is not None:
        a1 = math.sqrt(a1 * max(1e-3, float(deb["s_ans_1"])))
        a2 = math.sqrt(a2 * max(1e-3, float(deb["s_ans_2"])))
    a_max, a_min = max(a1, a2), min(a1, a2)
    k = max(1e-3, min(1.0 - 1e-3, float(factors["k_raw"])))
    ks = max(1e-3, min(1.0 - 1e-3, float(factors["k_scoped"])))
    s = max(1e-3, min(1.0 - 1e-3, float(factors["s_llm"])))
    t = max(1e-3, min(1.0 - 1e-3, float(factors["t_llm"])))

    p_u = (1.0 - a_max) * (1.0 - a_min)
    p_n = a_max * (1.0 - a_min) + a_max * a_min * (1.0 - k)
    p_d = a_max * a_min * k
    return [
        math.log(max(1e-6, p_u)),
        math.log(max(1e-6, p_n)),
        math.log(max(1e-6, p_d)),
        math.log(max(1e-6, p_d * s * (1.0 - ks))),
        math.log(max(1e-6, p_d * (1.0 - s) * t)),
        math.log(max(1e-6, p_d * (1.0 - s) * ks)),
        _safe_logit(k),
        _safe_logit(ks),
        _safe_logit(s),
    ]


def body_temporal_winner(p0_text: str, p1_text: str, fallback_idx: int = 0) -> int:
    """Header-free inline spec-ID/year/semver temporal dominance tie-breaker (returns 0 or 1)."""
    def _key(txt: str) -> tuple[int, int, int, tuple[int, int]]:
        rfcs = [int(x) for x in _BODY_RFC_RE.findall(txt)]
        peps = [int(x) for x in _BODY_PEP_RE.findall(txt)]
        years = [int(x) for x in _BODY_YEAR_RE.findall(txt)]
        vers = [(int(a), int(b)) for a, b, _ in _BODY_VER_RE.findall(txt) if int(a) <= 20]
        return (
            max(rfcs) if rfcs else 0,
            max(peps) if peps else 0,
            max(years) if years else 0,
            max(vers) if vers else (0, 0),
        )

    for a, b in zip(_key(p0_text), _key(p1_text)):
        if a and b and a != b:
            return 0 if a > b else 1
    return fallback_idx


def saerens_em_prior_adapt(
    te_probs: list[dict[str, float]],
    pi_cal: dict[str, float],
    n_iters: int = 25,
    damp: float = 0.85,
) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Unsupervised Saerens-Latinne-Decaestecker (2002) EM prior-shift adaptation (ZERO target labels).

    Returns (adapted_posteriors, estimated_target_prior).
    """
    pi0 = np.array([max(1e-4, float(pi_cal[t])) for t in TYPES], dtype=float)
    pi0 /= pi0.sum()
    pi = pi0.copy()
    p_mat = np.array([[max(1e-6, float(p[t])) for t in TYPES] for p in te_probs], dtype=float)
    q_mat = p_mat.copy()
    for _ in range(n_iters):
        ratio = np.clip(pi / pi0, 0.05, 15.0)
        q_mat = p_mat * ratio[None, :]
        q_mat /= np.maximum(1e-12, q_mat.sum(axis=1, keepdims=True))
        pi_new = np.clip(q_mat.mean(axis=0), 0.008, 0.94)
        pi_new /= pi_new.sum()
        pi = damp * pi_new + (1.0 - damp) * pi
    pi_hat = {TYPES[j]: float(pi[j]) for j in range(len(TYPES))}
    adapted = [{TYPES[j]: float(q_mat[i, j]) for j in range(len(TYPES))} for i in range(len(te_probs))]
    return adapted, pi_hat


def metadata_temporal_winner(p0: Any, p1: Any, fallback_idx: int = 0) -> int:
    """Track B deterministic metadata winner for SUPERSEDED pairs using (native_status, publication_date).

    Returns 0 if p0 dominates p1, 1 if p1 dominates p0, else fallback_idx.
    """
    stale_states = {"superseded", "obsolete", "deprecated", "draft", "archived", "withdrawn"}
    s0 = (getattr(p0, "native_status", None) or "active").strip().lower()
    s1 = (getattr(p1, "native_status", None) or "active").strip().lower()
    is_stale_0 = s0 in stale_states
    is_stale_1 = s1 in stale_states
    if is_stale_0 != is_stale_1:
        return 1 if is_stale_0 else 0

    d0 = (getattr(getattr(p0, "provenance", None), "publication_date", None) or "").strip()
    d1 = (getattr(getattr(p1, "provenance", None), "publication_date", None) or "").strip()
    if d0 and d1 and d0 != d1:
        return 0 if d0 > d1 else 1
    return fallback_idx


def compute_label_shift_weights(
    pi_hat: dict[str, float],
    pi_cal: dict[str, float],
    max_weight: float = 6.0,
) -> dict[str, float]:
    """Bounded importance-weight density ratios w(y) = min(max_weight, pi_hat(y) / pi_cal(y))."""
    return {
        t: min(float(max_weight), max(1e-4, float(pi_hat[t])) / max(1e-4, float(pi_cal[t])))
        for t in TYPES
    }


def calibrate_weighted_lagrangian_crc(
    cal_items: list[RealConflictItem],
    cal_posteriors: list[dict[str, float]],
    alpha: float,
    weights: list[float],
    risk_matrix: dict[str, dict[str, float]] = L_CRC_MATRIX,
    cost_matrix: dict[str, dict[str, float]] = DEFAULT_COST_MATRIX,
    class_weights: dict[str, float] | None = None,
    em_slack: float = 0.0,
) -> float:
    """Importance-Weighted 1D Lagrangian Conformal Risk Control (Tibshirani et al. 2019; Podkopaev & Ramdas 2021; Angelopoulos et al. 2024).

    Under label shift with estimated target prior pi_hat (transductive over an unlabeled target batch),
    enforces the finite-sample weighted risk bound with explicit EM estimation-error budgeting
    alpha_cal = max(0.005, alpha - em_slack):
        (sum_i w_i * L(Y_i, pi_lambda(X_i)) + w_max_unsafe) / (sum_i w_i + w_max_unsafe) <= alpha_cal,
    where w_max_unsafe = max_{y : max_a L(a, y) > 0} w(y) is the worst-case weight over risk-bearing
    classes (Podkopaev & Ramdas, 2021). Reduces identically to calibrate_lagrangian_crc when
    weights == [1.0, ..., 1.0], class_weights is None, and em_slack == 0.0.
    """
    crit_lams: list[float] = [0.0]
    for p in cal_posteriors:
        e_c = {a: sum(p[t] * cost_matrix[a][t] for t in TYPES) for a in ACTIONS}
        e_r = {a: sum(p[t] * risk_matrix[a][t] for t in TYPES) for a in ACTIONS}
        for a1 in ACTIONS:
            for a2 in ACTIONS:
                dr = e_r[a1] - e_r[a2]
                if dr <= 1e-12:
                    continue
                if e_c[a2] > e_c[a1]:
                    crit_lams.append((e_c[a2] - e_c[a1]) / dr + 1e-6)
    crit_lams.append(1e6)
    crit_lams = sorted(set(crit_lams))

    w_arr = np.array(weights, dtype=float)
    w_sum = float(np.sum(w_arr))
    if class_weights is not None:
        risk_bearing = [t for t in TYPES if any(risk_matrix[a][t] > 0.0 for a in ACTIONS)]
        w_max = max(float(class_weights[t]) for t in risk_bearing) if risk_bearing else float(np.max(w_arr))
    else:
        w_max = float(np.max(w_arr))

    alpha_cal = max(0.005, float(alpha) - float(em_slack))
    for lam in crit_lams:
        loss_w = 0.0
        for it, p, w in zip(cal_items, cal_posteriors, w_arr):
            _, act = lagrangian_decision(p, lam, risk_matrix=risk_matrix, cost_matrix=cost_matrix)
            loss_w += float(w) * risk_matrix[act][it.conflict_type.value]
        if (loss_w + w_max) / (w_sum + w_max) <= alpha_cal:
            return float(lam)
    return float(crit_lams[-1])


# =============================================================================
# 2D Learn-then-Test (LTT, Angelopoulos et al. 2021) & Top-K (K >= 2) Aggregation
# =============================================================================


def _binom_upper_pvalue(k_errors: int, n: int, alpha: float) -> float:
    """Exact one-sided Binomial p-value P(Bin(n, alpha) <= k_errors) for H0: R(lambda) > alpha."""
    # Stable log-space sum without scipy dependency inside ce_lcrc.py
    if k_errors >= n:
        return 1.0
    if alpha <= 0.0:
        return 0.0 if k_errors == 0 else 1.0
    if alpha >= 1.0:
        return 1.0
    log_a = math.log(alpha)
    log_1a = math.log(1.0 - alpha)
    log_n_fact = math.lgamma(n + 1)
    total = 0.0
    for j in range(k_errors + 1):
        lp = log_n_fact - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * log_a + (n - j) * log_1a
        total += math.exp(lp)
    return min(1.0, total)


def calibrate_2d_ltt(
    cal_items: list[RealConflictItem],
    cov_scores: list[float],
    conf_scores: list[float],
    alpha: float,
    delta: float = 0.10,
    grid_cov: list[float] | None = None,
    grid_conf: list[float] | None = None,
    scope_scores: list[float] | None = None,
    scope_thresh: float = 0.50,
) -> tuple[float, float]:
    """2D Learn-then-Test (Angelopoulos et al., 2025) over (lambda_cov, lambda_conf).

    Tests every grid point (l_cov, l_conf) against H0: R(l_cov, l_conf) > alpha using exact
    one-sided Binomial p-values with Bonferroni FWER control at level delta across M = |G_cov|*|G_conf|
    hypotheses (providing a PAC bound P(R <= alpha) >= 1 - delta, strictly stronger than CRC's
    marginal expectation bound E[L] <= alpha). When `scope_scores` is supplied, non-abstained and
    non-escalated items with `scope_score >= scope_thresh` route to CONDITIONAL for 4-action parity.
    """
    g_cov = grid_cov or [round(float(x), 3) for x in np.linspace(0.05, 0.95, 10)]
    g_conf = grid_conf or [round(float(x), 3) for x in np.linspace(0.05, 0.95, 10)]
    n = len(cal_items)
    m_tests = len(g_cov) * len(g_conf)
    thresh_p = delta / max(1, m_tests)
    sc_list = scope_scores if scope_scores is not None else [0.0] * n

    best_pair = (1.0 + 1e-6, 0.0)  # Safe fallback: abstain/escalate everything
    best_ans_rate = -1.0
    for lc in g_cov:
        for lf in g_conf:
            errs = 0
            answered = 0
            for it, sc, sf, ss in zip(cal_items, cov_scores, conf_scores, sc_list):
                if sc < lc:
                    pa = "ABSTAIN"
                elif sf >= lf:
                    pa = "ESCALATE_CONFLICT"
                elif ss >= scope_thresh:
                    pa = "CONDITIONAL"
                    answered += 1
                else:
                    pa = "ANSWER"
                    answered += 1
                if L_CRC_MATRIX[pa][it.conflict_type.value] > 0.5:
                    errs += 1
            pval = _binom_upper_pvalue(errs, n, alpha)
            if pval <= thresh_p:
                ans_r = answered / max(1, n)
                if ans_r > best_ans_rate:
                    best_ans_rate = ans_r
                    best_pair = (lc, lf)
    return best_pair


def aggregate_topk_epistemic_factors(
    passage_answerability: list[float],
    pair_factors: list[dict[str, float]],
    cov_gate_ratio: float = 0.50,
) -> dict[str, float]:
    """Generalize CE-LCRC from K=2 passages to arbitrary Top-K retrieved evidence (K >= 2).

    Given K per-passage answerability scores a_1..a_K and pairwise epistemic probes over active
    evidence pairs (i < j):
      1. Coverage frontier retains all passages with a_i >= cov_gate_ratio * max(a) (at least top-2).
      2. Pairwise reduction selects the highest-conflict supported pair (i*, j*) maximizing
         a_i * a_j * k_raw(i, j), propagating its (k_raw, k_scoped, s_llm, t_llm) alongside
         top-2 answerability invariants (a_(1), a_(2)).
    Reduces identically to K=2 when len(passage_answerability) == 2 and len(pair_factors) == 1.
    """
    if len(passage_answerability) < 2:
        a1 = float(passage_answerability[0]) if passage_answerability else 0.0
        return {"a1_llm": a1, "a2_llm": 0.0, "k_raw": 0.0, "k_scoped": 0.0, "s_llm": 0.0, "t_llm": 0.0}

    sorted_a = sorted((float(a) for a in passage_answerability), reverse=True)
    a_top1, a_top2 = sorted_a[0], sorted_a[1]
    min_a = cov_gate_ratio * a_top1

    # Filter pairs to those whose passages meet coverage threshold (fallback: all pairs)
    supported = [
        pf for pf in pair_factors
        if min(float(pf.get("a_i", a_top1)), float(pf.get("a_j", a_top2))) >= min_a
    ] or pair_factors

    if not supported:
        return {"a1_llm": a_top1, "a2_llm": a_top2, "k_raw": 0.0, "k_scoped": 0.0, "s_llm": 0.0, "t_llm": 0.0}

    best = max(
        supported,
        key=lambda pf: float(pf.get("a_i", a_top1)) * float(pf.get("a_j", a_top2)) * float(pf.get("k_raw", 0.0)),
    )
    return {
        "a1_llm": a_top1,
        "a2_llm": a_top2,
        "k_raw": float(best["k_raw"]),
        "k_scoped": float(best["k_scoped"]),
        "s_llm": float(best["s_llm"]),
        "t_llm": float(best["t_llm"]),
    }


def doc_component_ids(items: list[RealConflictItem]) -> list[str]:
    """Assign each item its connected document-component ID via Union-Find over passage doc_ids.

    Unlike per-item `group_id`, two items sharing ANY passage `doc_id` receive the same
    component ID, preventing document leakage across inner GroupKFold splits.
    """
    n = len(items)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    doc_first: dict[str, int] = {}
    for idx, it in enumerate(items):
        for p in it.passages:
            if p.doc_id in doc_first:
                r0, r1 = _find(doc_first[p.doc_id]), _find(idx)
                if r0 != r1:
                    parent[r1] = r0
            else:
                doc_first[p.doc_id] = idx
    return [f"DC_{_find(i)}" for i in range(n)]


def calibrate_fixed_sequence_ltt(
    cal_items: list[RealConflictItem],
    cal_posteriors: list[dict[str, float]],
    alpha: float,
    delta: float = 0.10,
    risk_matrix: dict[str, dict[str, float]] = L_CRC_MATRIX,
    cost_matrix: dict[str, dict[str, float]] = DEFAULT_COST_MATRIX,
) -> float:
    """Fixed-Sequence 1D Learn-then-Test (Angelopoulos et al., 2025) on the Lagrangian path.

    Tests candidate Lagrangian multipliers lambda in descending order (most conservative -> 0.0)
    using exact one-sided Binomial p-values at full level `delta` (no Bonferroni penalty, valid
    under fixed-sequence testing), returning the smallest lambda before the first p > delta.
    Provides a high-probability PAC guarantee P(R(lam_hat) <= alpha) >= 1 - delta on the exact
    same CE-LCRC posterior as ExactSplit CRC.
    """
    n = len(cal_items)
    if n == 0:
        return 1e6
    crit_lams: set[float] = {0.0}
    for post in cal_posteriors:
        e_cost = {a: sum(post[t] * cost_matrix[a][t] for t in TYPES) for a in ACTIONS}
        e_risk = {a: sum(post[t] * risk_matrix[a][t] for t in TYPES) for a in ACTIONS}
        for i, a1 in enumerate(ACTIONS):
            for a2 in ACTIONS[i + 1 :]:
                dr = e_risk[a1] - e_risk[a2]
                if abs(dr) > 1e-12:
                    lam_sw = (e_cost[a2] - e_cost[a1]) / dr
                    if lam_sw > 0.0:
                        crit_lams.add(lam_sw + 1e-9)
    max_lam = max(crit_lams) + 1.0
    desc_grid = sorted(crit_lams | {max_lam}, reverse=True)

    chosen = max_lam
    for lam in desc_grid:
        errs = 0
        for it, post in zip(cal_items, cal_posteriors):
            _, pa = lagrangian_decision(post, lam, risk_matrix=risk_matrix, cost_matrix=cost_matrix)
            if risk_matrix[pa][it.conflict_type.value] > 0.5:
                errs += 1
        if _binom_upper_pvalue(errs, n, alpha) <= delta:
            chosen = lam
        else:
            break
    return float(chosen)
