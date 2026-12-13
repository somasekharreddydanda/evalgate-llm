"""Paired bootstrap confidence intervals for regression testing across candidate vs. baseline runs."""

import numpy as np
from evalgate.domain import RegressionComparison


def paired_bootstrap_diff(
    metric: str,
    baseline_scores: list[float],
    candidate_scores: list[float],
    higher_is_better: bool = True,
    max_allowed_drop: float = 0.03,
    n_resamples: int = 1000,
    seed: int = 42,
) -> RegressionComparison:
    """Compute 95% bootstrap CI on (candidate - baseline) and flag statistically meaningful regressions."""
    b = np.asarray(baseline_scores, dtype=np.float64)
    c = np.asarray(candidate_scores, dtype=np.float64)
    if len(b) != len(c) or len(b) == 0:
        raise ValueError("Baseline and candidate score vectors must be non-empty and equal length.")

    diffs = c - b
    rng = np.random.default_rng(seed)
    n = len(diffs)
    boot_means = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        boot_means[i] = float(np.mean(diffs[idx]))

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    delta = float(np.mean(diffs))

    if higher_is_better:
        regressed = (delta < -max_allowed_drop) and (ci_high < 0.0)
    else:
        regressed = (delta > max_allowed_drop) and (ci_low > 0.0)

    return RegressionComparison(
        metric=metric,
        baseline_mean=round(float(np.mean(b)), 4),
        candidate_mean=round(float(np.mean(c)), 4),
        delta=round(delta, 4),
        ci95_low=round(float(ci_low), 4),
        ci95_high=round(float(ci_high), 4),
        significant_regression=bool(regressed),
    )
