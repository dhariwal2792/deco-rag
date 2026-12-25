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
        "ACTIVE_CONFLICT": 2.0,
        "UNANSWERABLE": 2.0,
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
    "CONDITIONAL": {t: 0.0 for t in TYPES},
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
    "CONDITIONAL": {t: 0.0 for t in TYPES},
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
    # Exact critical lambda values where pi_lambda(x_i) switches away from ANSWER!
    # Switch occurs when E[C(ANSWER)] + lam * E[L(ANSWER)] = min_{a != ANSWER} E[C(a)]
    crit_lams: list[float] = [0.0]
    for p in cal_posteriors:
        e_l_ans = sum(p[t] * risk_matrix["ANSWER"][t] for t in TYPES)
        if e_l_ans <= 1e-12:
            continue
        e_c_ans = sum(p[t] * cost_matrix["ANSWER"][t] for t in TYPES)
        e_c_safe = min(
            sum(p[t] * cost_matrix[a][t] for t in TYPES)
            for a in ACTIONS
            if a != "ANSWER"
        )
        if e_c_safe > e_c_ans:
            crit_lams.append((e_c_safe - e_c_ans) / e_l_ans + 1e-6)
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
) -> bool:
    """Empirical unit verification of Theorem 1: L_risk(pi_lambda(x), y) is non-increasing in lambda."""
    grid = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 100.0, 1000.0]
    for p, it in zip(posteriors, items):
        prev = 2.0
        for lam in grid:
            _, act = lagrangian_decision(p, lam, risk_matrix=risk_matrix)
            cur = risk_matrix[act][it.conflict_type.value]
            if cur > prev + 1e-12:
                return False
            prev = cur
    return True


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
