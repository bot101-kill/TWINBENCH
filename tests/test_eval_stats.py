import numpy as np

from twinbench.eval.stats import paired_bootstrap_diff, sim_predictivity_metrics, wilson_ci


def test_wilson_ci_bounds():
    p, lo, hi = wilson_ci(0, 10)
    assert p == 0.0 and lo == 0.0 and 0.0 < hi < 0.4
    p2, lo2, hi2 = wilson_ci(10, 10)
    assert p2 == 1.0 and 0.6 < lo2 < 1.0 and hi2 == 1.0


def test_paired_bootstrap_and_spearman():
    a = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 1])
    b = np.array([0, 0, 1, 0, 0, 1, 0, 0, 0, 0])
    diff = paired_bootstrap_diff(a, b, n_boot=1000, seed=0)
    assert diff["mean_diff"] > 0.5
    assert diff["mcnemar_p_value"] < 0.05

    pred = sim_predictivity_metrics(np.array([0.2, 0.5, 0.8, 0.9]), np.array([0.1, 0.4, 0.7, 0.85]))
    assert pred["spearman_rho"] == 1.0
    assert pred["mean_sim_minus_real"] > 0.0
