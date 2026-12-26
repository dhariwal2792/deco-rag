"""Conformal Risk Control (CRC) for 4-State DECO-RAG and Binary TRAQ-style baseline.

Implements Angelopoulos et al. (2024) finite-sample Conformal Risk Control:
    lambda_hat = inf { lambda in [0, 1] : (n / (n + 1)) * R_hat(lambda) + 1 / (n + 1) <= alpha }
guaranteeing E[L(Y_test, pi_{lambda_hat}(X_test))] <= alpha for monotone epistemic loss L.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from decorag.eval.metrics import crc_controlled_risk_loss
from decorag.schemas import EpistemicAction


@dataclass
class CalibrationPoint:
    query_id: str
    coverage_score: float
    conflict_score: float
    has_scope_split: bool
    expected_action: EpistemicAction


@dataclass
class FourStateCRCParams:
    alpha: float
    lambda_hat: float
    lambda_cov: float
    lambda_conf: float
    cal_empirical_risk: float
    cal_finite_sample_bound: float
    n_cal: int


def map_lambda_to_thresholds(lam: float) -> tuple[float, float]:
    """Monotone mapping from lambda in [0, 1] -> (lambda_cov, lambda_conf).

    Higher lambda is strictly more conservative:
    - lambda_cov increases linearly from 0.0 to 1.0 (requires stronger coverage to answer)
    - lambda_conf decreases linearly from 1.0 to 0.2 (triggers conflict escalation more readily)
    """
    lambda_cov = float(lam)
    lambda_conf = float(1.0 - 0.80 * lam)
    return lambda_cov, lambda_conf


def predict_4state_action(
    coverage_score: float,
    conflict_score: float,
    has_scope_split: bool,
    lambda_cov: float,
    lambda_conf: float,
) -> EpistemicAction:
    """4-state epistemic decision policy pi_lambda(q)."""
    if coverage_score < lambda_cov:
        return EpistemicAction.ABSTAIN
    if conflict_score >= lambda_conf:
        return EpistemicAction.ESCALATE_CONFLICT
    if has_scope_split:
        return EpistemicAction.CONDITIONAL
    return EpistemicAction.ANSWER


def calibrate_4state_crc(
    cal_points: list[CalibrationPoint],
    alpha: float = 0.10,
    grid_size: int = 201,
) -> FourStateCRCParams:
    """Calibrate lambda_hat strictly on calibration split D_cal via Conformal Risk Control."""
    n = len(cal_points)
    if n == 0:
        lam = 0.50
        lc, lf = map_lambda_to_thresholds(lam)
        return FourStateCRCParams(
            alpha=alpha,
            lambda_hat=lam,
            lambda_cov=lc,
            lambda_conf=lf,
            cal_empirical_risk=0.0,
            cal_finite_sample_bound=1.0,
            n_cal=0,
        )

    # Include 1.0 + 1e-6 boundary so edge s_cov == 1.0 satisfies L(lam_max) == 0 (Appendix A)
    grid = np.append(np.linspace(0.0, 1.0, grid_size), 1.0 + 1e-6)
    chosen_lam = float(grid[-1])
    chosen_emp = 0.0
    chosen_bound = 1.0

    for lam in grid:
        l_cov, l_conf = map_lambda_to_thresholds(float(lam))
        losses = [
            crc_controlled_risk_loss(
                pt.expected_action,
                predict_4state_action(
                    pt.coverage_score,
                    pt.conflict_score,
                    pt.has_scope_split,
                    l_cov,
                    l_conf,
                ),
            )
            for pt in cal_points
        ]
        emp_risk = float(np.mean(losses))
        crc_bound = (n / (n + 1.0)) * emp_risk + (1.0 / (n + 1.0))
        if crc_bound <= alpha:
            chosen_lam = float(lam)
            chosen_emp = emp_risk
            chosen_bound = crc_bound
            break
        chosen_lam = float(lam)
        chosen_emp = emp_risk
        chosen_bound = crc_bound

    lc, lf = map_lambda_to_thresholds(chosen_lam)
    return FourStateCRCParams(
        alpha=alpha,
        lambda_hat=chosen_lam,
        lambda_cov=lc,
        lambda_conf=lf,
        cal_empirical_risk=chosen_emp,
        cal_finite_sample_bound=chosen_bound,
        n_cal=n,
    )


def calibrate_cluster_4state_crc(
    cal_points: list[CalibrationPoint],
    cluster_ids: list[str],
    alpha: float = 0.10,
    grid_size: int = 201,
) -> FourStateCRCParams:
    """Cluster-Exchangeable 4-State CRC over document clusters c in {1, ..., G}.

    When queries share source documents, individual queries within a cluster are correlated while
    disjoint document clusters are exchangeable. Defining bounded cluster loss
        L_bar_c(lambda) = (1 / |c|) * sum_{q in c} L_CRC(q, lambda) in [0, 1]
    and applying Theorem 1 of Angelopoulos et al. (2024) at the cluster level:
        lambda_hat = inf { lambda : (G / (G + 1)) * R_hat_cluster(lambda) + 1 / (G + 1) <= alpha }
    guarantees E[L_bar_{c_test}(lambda_hat)] <= alpha over unseen document clusters.
    """
    if len(cal_points) != len(cluster_ids):
        raise ValueError("cal_points and cluster_ids must have identical length")
    if not cal_points:
        return calibrate_4state_crc([], alpha=alpha, grid_size=grid_size)

    by_cluster: dict[str, list[CalibrationPoint]] = {}
    for pt, cid in zip(cal_points, cluster_ids):
        by_cluster.setdefault(cid, []).append(pt)
    g_cal = len(by_cluster)

    grid = np.append(np.linspace(0.0, 1.0, grid_size), 1.0 + 1e-6)
    chosen_lam = float(grid[-1])
    chosen_emp = 0.0
    chosen_bound = 1.0

    for lam in grid:
        l_cov, l_conf = map_lambda_to_thresholds(float(lam))
        cluster_losses = [
            float(
                np.mean(
                    [
                        crc_controlled_risk_loss(
                            pt.expected_action,
                            predict_4state_action(
                                pt.coverage_score,
                                pt.conflict_score,
                                pt.has_scope_split,
                                l_cov,
                                l_conf,
                            ),
                        )
                        for pt in pts
                    ]
                )
            )
            for pts in by_cluster.values()
        ]
        emp_risk = float(np.mean(cluster_losses))
        crc_bound = (g_cal / (g_cal + 1.0)) * emp_risk + (1.0 / (g_cal + 1.0))
        chosen_lam = float(lam)
        chosen_emp = emp_risk
        chosen_bound = crc_bound
        if crc_bound <= alpha:
            break

    lc, lf = map_lambda_to_thresholds(chosen_lam)
    return FourStateCRCParams(
        alpha=alpha,
        lambda_hat=chosen_lam,
        lambda_cov=lc,
        lambda_conf=lf,
        cal_empirical_risk=chosen_emp,
        cal_finite_sample_bound=chosen_bound,
        n_cal=g_cal,
    )


def calibrate_decoupled_4state_crc(
    cal_points: list[CalibrationPoint],
    alpha: float = 0.10,
    abs_budget_share: float = 0.5,
) -> FourStateCRCParams:
    """Decoupled 4-State Conformal Risk Control with strictly fixed losses (Theorem 1).

    Splits total target risk budget a priori into alpha_abs = share * alpha and
    alpha_conf = (1 - share) * alpha (where `abs_budget_share` is fixed BEFORE seeing D_cal,
    e.g., 0.5 by default or estimated strictly on D_dev), and independently calibrates:
      1) lambda_cov on arbitrary-scale coverage scores to bound E[L_abs] <= alpha_abs.
      2) lambda_conf on contradiction intensity scores using the fixed upper-bound loss
         L_conf(t) = I[y == ESCALATE_CONFLICT and conflict_score < t] (strictly independent
         of lambda_cov, preserving exchangeability) to bound E[L_conf] <= alpha_conf.
    By Theorem 1 of Angelopoulos et al. (2024) and linearity of expectation:
        E[L_CRC(Y_test, pi(X_test))] <= E[L_abs] + E[L_conf] <= alpha_abs + alpha_conf = alpha.
    """
    n = len(cal_points)
    if n == 0:
        return FourStateCRCParams(
            alpha=alpha,
            lambda_hat=0.5,
            lambda_cov=0.5,
            lambda_conf=0.5,
            cal_empirical_risk=0.0,
            cal_finite_sample_bound=1.0,
            n_cal=0,
        )

    share_abs = float(max(0.0, min(1.0, abs_budget_share)))
    alpha_abs = alpha * share_abs
    alpha_conf = alpha * (1.0 - share_abs)

    # 1. Calibrate lambda_cov over exact empirical coverage quantiles (scale-invariant)
    cov_candidates = sorted({p.coverage_score for p in cal_points})
    cov_grid = (
        [cov_candidates[0] - 1e-6]
        + [0.5 * (cov_candidates[i] + cov_candidates[i + 1]) for i in range(len(cov_candidates) - 1)]
        + [cov_candidates[-1] + 1e-6]
    )

    chosen_cov = cov_grid[-1]
    if alpha_abs <= 0.0:
        chosen_cov = cov_grid[0]
    else:
        for thresh in cov_grid:
            abs_losses = [
                1.0 if (p.expected_action == EpistemicAction.ABSTAIN and p.coverage_score >= thresh) else 0.0
                for p in cal_points
            ]
            emp_abs = float(np.mean(abs_losses))
            bound_abs = (n / (n + 1.0)) * emp_abs + (1.0 / (n + 1.0))
            chosen_cov = float(thresh)
            if bound_abs <= alpha_abs:
                break

    # 2. Calibrate lambda_conf independently (NO dependence on chosen_cov -> preserves exchangeability!)
    conf_candidates = sorted({p.conflict_score for p in cal_points}, reverse=True)
    conf_grid = (
        [conf_candidates[0] + 1e-6]
        + [0.5 * (conf_candidates[i] + conf_candidates[i + 1]) for i in range(len(conf_candidates) - 1)]
        + [max(0.0, conf_candidates[-1] - 1e-6)]
    )

    chosen_conf = conf_grid[-1]
    if alpha_conf <= 0.0:
        chosen_conf = 1.01
    else:
        for thresh in conf_grid:
            conf_losses = [
                1.0
                if (p.expected_action == EpistemicAction.ESCALATE_CONFLICT and p.conflict_score < thresh)
                else 0.0
                for p in cal_points
            ]
            emp_conf = float(np.mean(conf_losses))
            bound_conf = (n / (n + 1.0)) * emp_conf + (1.0 / (n + 1.0))
            chosen_conf = float(thresh)
            if bound_conf <= alpha_conf:
                break

    total_losses = [
        crc_controlled_risk_loss(
            p.expected_action,
            predict_4state_action(p.coverage_score, p.conflict_score, p.has_scope_split, chosen_cov, chosen_conf),
        )
        for p in cal_points
    ]
    emp_total = float(np.mean(total_losses))
    bound_total = (n / (n + 1.0)) * emp_total + (1.0 / (n + 1.0))
    return FourStateCRCParams(
        alpha=alpha,
        lambda_hat=0.0,
        lambda_cov=chosen_cov,
        lambda_conf=chosen_conf,
        cal_empirical_risk=emp_total,
        cal_finite_sample_bound=bound_total,
        n_cal=n,
    )


def calibrate_binary_crc(
    cal_points: list[CalibrationPoint],
    alpha: float = 0.10,
    grid_size: int = 201,
    full_loss: bool = False,
) -> tuple[float, float]:
    """Calibrate binary {ANSWER, ABSTAIN} Conformal Risk Control on D_cal.

    When `full_loss=False` (abstention-only), calibrates only on ABSTAIN mis-answers (showing
    risk violation when conflicts are unmodeled). When `full_loss=True`, calibrates on the exact
    same `crc_controlled_risk_loss` as DECO-RAG, providing a matched-risk baseline for utility comparisons.
    """
    n = len(cal_points)
    if n == 0:
        return 0.50, 1.0

    cov_candidates = sorted({p.coverage_score for p in cal_points})
    grid = (
        [cov_candidates[0] - 1e-6]
        + [0.5 * (cov_candidates[i] + cov_candidates[i + 1]) for i in range(len(cov_candidates) - 1)]
        + [cov_candidates[-1] + 1e-6]
    )

    chosen_lam = grid[-1]
    chosen_bound = 1.0
    for lam in grid:
        losses = []
        for pt in cal_points:
            pred = EpistemicAction.ABSTAIN if pt.coverage_score < float(lam) else EpistemicAction.ANSWER
            if full_loss:
                loss = crc_controlled_risk_loss(pt.expected_action, pred)
            else:
                loss = 1.0 if (pt.expected_action == EpistemicAction.ABSTAIN and pred == EpistemicAction.ANSWER) else 0.0
            losses.append(loss)
        emp = float(np.mean(losses))
        bound = (n / (n + 1.0)) * emp + (1.0 / (n + 1.0))
        chosen_lam = float(lam)
        chosen_bound = bound
        if bound <= alpha:
            break
    return chosen_lam, chosen_bound
