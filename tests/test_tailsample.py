"""Offline tests for the tail-sample design: percentile trim, decade buckets, and inverse-bucket-
size sampling.
"""

import numpy as np
import pandas as pd

from comptail.analysis.tailsample import (
    bucket,
    sample_inverse_bucket,
    trim_percentiles,
)


def _pop(sizes: dict[int, int]) -> pd.DataFrame:
    """One decade's worth of rows at a fixed pv_geomean inside that decade, `decade -> count`."""
    rows = []
    for decade, n in sizes.items():
        rows += [
            {"item_id": f"d{decade}-{i}", "pv_geomean": 10.0**decade * 1.5} for i in range(n)
        ]
    return pd.DataFrame(rows)


def test_bucket_floors_at_one_and_takes_the_log10_decade():
    df = pd.DataFrame({"item_id": ["a", "b", "c"], "pv_geomean": [0.0, 5.0, 2000.0]})
    out = bucket(df).set_index("item_id")
    assert out.loc["a", "decade"] == 0
    assert out.loc["b", "decade"] == 0
    assert out.loc["c", "decade"] == 3


def test_trim_percentiles_drops_both_tails_of_the_populations_own_distribution():
    df = pd.DataFrame({"item_id": range(100), "pv_geomean": np.arange(1, 101, dtype=float)})
    out = trim_percentiles(df, 2.0, 98.0)
    assert out.pv_geomean.min() > 1.0
    assert out.pv_geomean.max() < 100.0
    assert len(out) < len(df)


def test_trim_percentiles_is_a_noop_on_an_empty_population():
    df = pd.DataFrame(columns=["item_id", "pv_geomean"])
    assert trim_percentiles(df, 2.0, 98.0).empty


def test_sample_inverse_bucket_favors_the_thin_decade_over_the_dense_one():
    # 200 items in the thin decade, 10,000 in the dense one: the 1/size weight makes the thin
    # decade the FAVORED one, the opposite of a size-proportional draw (which would be ~98% dense).
    df = bucket(_pop({2: 200, 6: 10_000}))
    drawn = sample_inverse_bucket(df, 200, seed=0)
    counts = drawn.assign(decade=bucket(drawn).decade).decade.value_counts()
    assert counts.get(2, 0) > counts.get(6, 0) > 0


def test_sample_inverse_bucket_never_draws_more_than_a_thin_decade_holds():
    df = bucket(_pop({2: 3, 6: 10_000}))
    drawn = sample_inverse_bucket(df, 200, seed=0)
    counts = drawn.assign(decade=bucket(drawn).decade).decade.value_counts()
    assert counts[2] == 3


def test_sample_inverse_bucket_is_without_replacement_and_reproducible():
    df = bucket(_pop({3: 50, 4: 50}))
    a = sample_inverse_bucket(df, 60, seed=0)
    assert a.item_id.is_unique
    b = sample_inverse_bucket(df, 60, seed=0)
    assert list(a.item_id) == list(b.item_id)
    c = sample_inverse_bucket(df, 60, seed=1)
    assert list(a.item_id) != list(c.item_id)


def test_sample_inverse_bucket_caps_at_the_whole_populations_size():
    df = bucket(_pop({3: 5, 4: 5}))
    drawn = sample_inverse_bucket(df, 1000, seed=0)
    assert len(drawn) == 10


def test_sample_inverse_bucket_empty_population_yields_nothing():
    df = pd.DataFrame(columns=["item_id", "pv_geomean", "decade"])
    assert sample_inverse_bucket(df, 100, seed=0).empty


def test_sample_inverse_bucket_single_decade_is_a_plain_random_draw():
    df = bucket(_pop({4: 100}))
    drawn = sample_inverse_bucket(df, 30, seed=0)
    assert len(drawn) == 30
    assert drawn.item_id.is_unique
