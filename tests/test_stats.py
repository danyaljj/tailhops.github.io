"""The Wilson interval."""

import math

from comptail.analysis.stats import wilson


def test_the_interval_brackets_the_share_and_stays_in_bounds():
    p, lo, hi = wilson(3, 10)
    assert p == 0.3 and 0 < lo < p < hi < 1
    assert wilson(0, 5)[1] == 0.0 and wilson(5, 5)[2] == 1.0


def test_no_trials_gives_no_estimate():
    assert all(math.isnan(v) for v in wilson(0, 0))
