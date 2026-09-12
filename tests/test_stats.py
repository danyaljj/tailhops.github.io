"""Offline tests for the multi-axis popularity regression (pure NumPy OLS)."""

import numpy as np
import pandas as pd

from comptail.analysis.stats import ols, popularity_regression


def test_ols_recovers_known_coefficients():
    rng = np.random.RandomState(0)
    x1 = rng.normal(size=500)
    x2 = rng.normal(size=500)
    y = 2.0 + 3.0 * x1 - 1.5 * x2 + rng.normal(scale=0.01, size=500)
    X = np.column_stack([np.ones(500), x1, x2])
    res = ols(y, X, ["const", "x1", "x2"])
    assert np.isclose(res.term("const")["coef"], 2.0, atol=0.05)
    assert np.isclose(res.term("x1")["coef"], 3.0, atol=0.05)
    assert np.isclose(res.term("x2")["coef"], -1.5, atol=0.05)
    assert res.r2 > 0.99
    assert abs(res.term("x1")["t"]) > 10  # strong signal -> large t


def test_popularity_regression_isolates_answer_axis():
    # Outcome depends ONLY on log pv_answer, so the regression must load the effect there
    # rather than onto the correlated-by-chance noise axes.
    rng = np.random.RandomState(1)
    n = 1000
    df = pd.DataFrame({
        "pv_head": 10.0 ** rng.uniform(1, 7, n),
        "pv_bridge": 10.0 ** rng.uniform(1, 7, n),
        "pv_answer": 10.0 ** rng.uniform(1, 7, n),
    })
    log_ans = np.log10(df.pv_answer.to_numpy())
    # accuracy rises with answer popularity (clip to a valid 0/1-ish rate)
    df["correct_full"] = (0.1 * log_ans + rng.normal(scale=0.05, size=n)).clip(0, 1)

    res = popularity_regression(df, outcome="correct_full")
    answer_t = res.term("log_pv_answer")["t"]
    head_t = res.term("log_pv_head")["t"]
    bridge_t = res.term("log_pv_bridge")["t"]
    assert res.term("log_pv_answer")["coef"] > 0
    assert answer_t > 10  # answer axis is the strong, real effect
    assert abs(head_t) < 4 and abs(bridge_t) < 4  # noise axes stay insignificant


def test_ols_singular_design_falls_back_to_pinv():
    # x2 == x1 (perfect collinearity) must not raise; pinv splits the effect.
    x1 = np.linspace(0, 1, 50)
    y = 1.0 + 2.0 * x1
    X = np.column_stack([np.ones(50), x1, x1])
    res = ols(y, X, ["const", "x1", "x1_dup"])
    # fitted values still recover y despite the singular normal matrix
    fitted = X @ res.coef
    assert np.allclose(fitted, y, atol=1e-6)


def test_plots_reads_the_binning_from_here():
    """The binning moved into this module so `analysis/curves.py` can bin without matplotlib; the
    figures must go on calling the SAME functions rather than keeping a copy.
    """
    from comptail.analysis import plots, stats

    assert plots.log_bins is stats.log_bins
    assert plots.decade_bins is stats.decade_bins
    assert plots.binned_rate is stats.binned_rate
