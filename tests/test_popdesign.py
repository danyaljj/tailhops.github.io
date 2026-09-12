"""Offline tests for the popularity-stratified design: allocation, strata, draws and estimators."""

import math

import pandas as pd
import pytest

from comptail.analysis.popdesign import (
    ZERO,
    allocate,
    cell_accuracy,
    common_decades,
    draw_split,
    select_splits,
    split_balanced,
    standardized,
    stratify,
)


def test_allocate_is_even_capped_and_passes_the_surplus_up():
    assert allocate({"a": 100, "b": 100, "c": 100}, 30) == {"a": 10, "b": 10, "c": 10}
    got = allocate({"thin": 3, "mid": 50, "fat": 500}, 60)
    assert got["thin"] == 3 and sum(got.values()) == 60
    assert abs(got["mid"] - got["fat"]) <= 1


def test_allocate_never_draws_more_than_exists():
    assert allocate({"a": 2, "b": 5}, 100) == {"a": 2, "b": 5}
    assert allocate({}, 10) == {}


def test_stratify_floors_at_one_and_splits_off_uncounted_heads():
    freq = pd.DataFrame({
        "item_id": ["x", "y", "z"],
        "pv_node0": [0.0, 5.0, 2000.0],
        "pv_node1": [100.0, 0.0, 2000.0],
    })
    out = stratify(freq).set_index("item_id")
    assert out.loc["x", "stratum"] == ZERO
    # sqrt(5 * 1) floors the zero node at 1, landing in decade 0 rather than dropping out.
    assert out.loc["y", "stratum"] == "d0"
    assert out.loc["z", "stratum"] == "d3"


def _pool(sizes):
    rows = []
    for stratum, n in sizes.items():
        decade = -1 if stratum == ZERO else int(stratum[1:])
        rows += [{"item_id": f"{stratum}-{i}", "stratum": stratum, "decade": decade}
                 for i in range(n)]
    return pd.DataFrame(rows)


def test_draw_split_is_flat_over_strata_with_matching_inclusion_probabilities():
    pool = _pool({"d2": 20, "d4": 400, "d5": 900, ZERO: 50})
    drawn = draw_split("s", pool, 80, seed=0)
    assert drawn.stratum.value_counts().to_dict() == {"d2": 20, "d4": 20, "d5": 20, ZERO: 20}
    row = drawn[drawn.stratum == "d5"].iloc[0]
    assert math.isclose(row.pi_item, 20 / 900) and row.pool_n == len(pool)


def test_draw_split_is_reproducible_and_seeded_per_split():
    pool = _pool({"d3": 300, "d4": 300})
    a, b = draw_split("s", pool, 50, 0), draw_split("s", pool, 50, 0)
    assert list(a.item_id) == list(b.item_id)
    assert list(a.item_id) != list(draw_split("t", pool, 50, 0).item_id)


def test_select_splits_takes_a_census_when_few_and_draws_when_many():
    counts = {2: {"a": 500, "b": 90, "c": 300}, 7: {f"p{i}": 1000 for i in range(80)}}
    plans = {p.hops: p for p in select_splits(counts, seed=0, splits_per_hop=50, min_items=100)}
    assert plans[2].chosen == ["a", "c"] and plans[2].census
    assert len(plans[7].chosen) == 50 and math.isclose(plans[7].pi_split, 50 / 80)
    again = {p.hops: p for p in select_splits(counts, seed=0, splits_per_hop=50, min_items=100)}
    assert again[7].chosen == plans[7].chosen


def _scored(split, pool_n, cells):
    """Rows for one split: `cells` maps decade -> (pool count, drawn, correct among drawn)."""
    rows = []
    for decade, (n, k, hits) in cells.items():
        rows += [{
            "split": split, "hops": 2, "stratum": f"d{decade}", "decade": decade,
            "pool_n": pool_n, "pi_item": k / n, "correct_full": i < hits,
        } for i in range(k)]
    return rows


def test_weights_recover_the_pool_accuracy_a_flat_draw_distorts():
    # 90% of the pool sits in a decade the model always misses, 10% in one it always gets.
    df = pd.DataFrame(_scored("s", 1000, {3: (900, 10, 0), 6: (100, 10, 10)}))
    assert df.correct_full.mean() == 0.5
    bal, _, k = split_balanced(df)
    assert k == 1 and math.isclose(bal, 0.1)


def test_split_balanced_weighs_every_split_equally_whatever_its_pool_size():
    df = pd.DataFrame(
        _scored("big", 100_000, {4: (100_000, 10, 10)})
        + _scored("small", 200, {4: (200, 90, 0)})
    )
    bal, se, k = split_balanced(df)
    assert k == 2 and math.isclose(bal, 0.5) and math.isclose(se, 0.5)


def test_cell_accuracy_weights_splits_by_their_share_of_the_cell():
    # Split a puts half its pool in decade 4, split b a tenth, so a counts five times as much.
    df = pd.DataFrame(
        _scored("a", 1000, {4: (500, 10, 10)}) + _scored("b", 1000, {4: (100, 10, 0)})
    )
    assert math.isclose(cell_accuracy(df), 5 / 6)


def test_standardized_compares_hops_at_one_popularity_mix():
    shallow = pd.DataFrame(_scored("s", 1000, {3: (800, 40, 4), 5: (200, 40, 20)}))
    deep = pd.DataFrame(_scored("t", 1000, {3: (100, 40, 4), 5: (900, 40, 20)}))
    shares = {3: 0.5, 5: 0.5}
    # Same accuracy in each decade, so at a matched mix the two hops read identically.
    assert math.isclose(standardized(shallow, shares, [3, 5]), standardized(deep, shares, [3, 5]))
    assert not math.isclose(split_balanced(shallow)[0], split_balanced(deep)[0])


@pytest.mark.parametrize("min_cell, expected", [(30, [3, 5]), (41, [])])
def test_common_decades_needs_every_hop_to_clear_the_floor(min_cell, expected):
    a = pd.DataFrame(_scored("s", 1000, {3: (800, 40, 0), 5: (200, 40, 0)}))
    b = pd.DataFrame(_scored("t", 1000, {3: (800, 40, 0), 5: (200, 40, 0), 6: (10, 10, 0)}))
    b["hops"] = 7
    assert common_decades(pd.concat([a, b]), min_cell) == expected
