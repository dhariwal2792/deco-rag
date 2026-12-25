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
