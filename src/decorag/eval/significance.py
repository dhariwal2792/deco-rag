"""Publication-grade paired bootstrap confidence intervals and hypothesis tests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from decorag.schemas import EvalScorecard


@dataclass
class SignificanceResult:
    baseline_name: str
    metric_name: str
    deco_mean: float
    baseline_mean: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    significant_at_05: bool


def _extract_per_query_vector(scorecard: EvalScorecard, metric_name: str) -> np.ndarray:
    if metric_name == "action_accuracy":
        return np.array([1.0 if r.action_correct else 0.0 for r in scorecard.records], dtype=np.float64)
    if metric_name == "epistemic_risk":
        return np.array([r.epistemic_risk_loss for r in scorecard.records], dtype=np.float64)
    if metric_name == "forbidden_leak_rate":
        return np.array([1.0 if r.forbidden_leak else 0.0 for r in scorecard.records], dtype=np.float64)
    if metric_name == "ndcg_at_10":
        return np.array(
            [r.ndcg_at_10 for r in scorecard.records if r.relevant_doc_ids],
            dtype=np.float64,
        )
    raise ValueError(f"Unsupported metric for significance test: {metric_name}")


def paired_bootstrap_test(
    deco_sc: EvalScorecard,
    base_sc: EvalScorecard,
    metric_name: str,
    *,
    higher_is_better: bool = True,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> SignificanceResult:
    """Compute paired bootstrap 95% CI on (deco - baseline) and two-sided p-value."""
    a = _extract_per_query_vector(deco_sc, metric_name)
    b = _extract_per_query_vector(base_sc, metric_name)
    if len(a) != len(b):
        raise ValueError("Scorecards must have aligned per-query lengths for paired testing.")

    n = len(a)
    diffs = a - b
    obs_delta = float(np.mean(diffs))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_deltas = np.mean(diffs[idx], axis=1)
    ci_low = float(np.percentile(boot_deltas, 2.5))
    ci_high = float(np.percentile(boot_deltas, 97.5))

    # Paired sign-flip permutation test under H0: E[a_i - b_i] = 0
    signs = rng.choice([-1.0, 1.0], size=(n_bootstrap, n))
    perm_deltas = np.mean(signs * diffs[None, :], axis=1)
    if higher_is_better:
        p_val = float((np.sum(perm_deltas >= obs_delta) + 1.0) / (n_bootstrap + 1.0))
    else:
        p_val = float((np.sum(perm_deltas <= obs_delta) + 1.0) / (n_bootstrap + 1.0))

    return SignificanceResult(
        baseline_name=base_sc.pipeline_name,
        metric_name=metric_name,
        deco_mean=float(np.mean(a)),
        baseline_mean=float(np.mean(b)),
        delta=obs_delta,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_val,
        significant_at_05=p_val < 0.05,
    )
