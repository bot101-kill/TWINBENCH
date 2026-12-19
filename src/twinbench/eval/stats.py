"""Statistical evaluation utilities: Wilson 95% CIs, paired bootstrap, Spearman rho, McNemar test."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest, spearmanr


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return (proportion, lower_95, upper_95) using Wilson score interval (valid for small n & p=0/1)."""
    if total <= 0:
        return (0.0, 0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    lo = 0.0 if successes == 0 else float(max(0.0, center - half))
    hi = 1.0 if successes == total else float(min(1.0, center + half))
    return (float(p), lo, hi)


def paired_bootstrap_diff(
    a_outcomes: np.ndarray,
    b_outcomes: np.ndarray,
    n_boot: int = 4000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap CI for mean(A - B) across matched random seeds."""
    diff = np.asarray(a_outcomes, dtype=np.float64) - np.asarray(b_outcomes, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    # Exact paired McNemar test if inputs are binary
    b_only = int(np.sum((a_outcomes == 0) & (b_outcomes == 1)))
    a_only = int(np.sum((a_outcomes == 1) & (b_outcomes == 0)))
    disc = a_only + b_only
    p_mcnemar = float(binomtest(a_only, disc, 0.5).pvalue) if disc > 0 else 1.0
    return {
        "mean_diff": round(float(diff.mean()), 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "a_only_wins": a_only,
        "b_only_wins": b_only,
        "mcnemar_p_value": round(p_mcnemar, 5),
    }


def sim_predictivity_metrics(sim_scores: np.ndarray, real_scores: np.ndarray) -> dict[str, float]:
    """Quantify how well a simulator predicts physical-twin policy ranking and success rates."""
    sim_arr = np.asarray(sim_scores, dtype=np.float64)
    real_arr = np.asarray(real_scores, dtype=np.float64)
    abs_gap = float(np.mean(sim_arr - real_arr))
    mae = float(np.mean(np.abs(sim_arr - real_arr)))
    brier = float(np.mean((sim_arr - real_arr) ** 2))
    if np.std(sim_arr) < 1e-8 or np.std(real_arr) < 1e-8:
        rho = 0.0
    else:
        r_val = spearmanr(sim_arr, real_arr).statistic
        rho = float(0.0 if np.isnan(r_val) else r_val)
    return {
        "mean_sim_minus_real": round(abs_gap, 4),
        "mae": round(mae, 4),
        "brier_score": round(brier, 4),
        "spearman_rho": round(rho, 4),
    }
