"""Offline tests for the 2x2x2 factorial scenario stratification (pure, no I/O)."""

import numpy as np
import pandas as pd

from comptail.analysis.stratification import (
    all_scenarios,
    assign_scenarios,
    axis_correlations,
    in_design,
    quantile_bounds,
    scenario_counts,
    split_levels,
    stratified_sample,
)


def _pool(n=800, seed=0):
    """A pool where the three axes vary independently -> all 8 cells populated."""
    rng = np.random.RandomState(seed)
    return pd.DataFrame({
        "item_id": range(n),
        "pv_head": 10.0 ** rng.uniform(1, 7, n),
        "pv_bridge": 10.0 ** rng.uniform(1, 7, n),
        "pv_answer": 10.0 ** rng.uniform(1, 7, n),
    })


def test_split_levels_is_never_a_median_split():
    # The whole point of the cut: a quarter of the pool is long-tail, not half of it.
    lv = split_levels(np.arange(1, 101, dtype=float))
    assert (lv == "tail").sum() == 25 and (lv == "dense").sum() == 75


def test_split_levels_keeps_every_item_by_default():
    # `dense` is the remainder, not a mirrored quartile, so nothing falls out of the design.
    lv = split_levels(np.arange(1, 10, dtype=float))
    assert "mid" not in set(lv)
    assert list(lv) == ["tail"] * 3 + ["dense"] * 6


def test_split_levels_explicit_bounds_can_drop_the_middle():
    # Separating the two cuts is how the optional extreme-quartile design is asked for.
    lv = split_levels(np.array([5, 50, 500.0]), bounds=(10.0, 100.0))
    assert list(lv) == ["tail", "mid", "dense"]


def test_quantile_bounds_default_to_one_shared_cut():
    lo, hi = quantile_bounds(np.arange(1, 101, dtype=float))
    assert lo == hi == 25.75


def test_all_scenarios_are_eight_distinct_codes():
    codes = all_scenarios()
    assert len(codes) == 8 and len(set(codes)) == 8
    assert codes[0] == "ttt" and codes[-1] == "ddd"
    assert all(len(c) == 3 and set(c) <= {"t", "d"} for c in codes)


def test_assign_scenarios_tags_levels_and_cell():
    df = assign_scenarios(_pool())
    assert {"lvl_head", "lvl_bridge", "lvl_answer", "scenario"} <= set(df.columns)
    # scenario code is the concatenation of the three level initials, in h,b,a order
    row = df.iloc[0]
    expected = row.lvl_head[0] + row.lvl_bridge[0] + row.lvl_answer[0]
    assert row.scenario == expected


def test_every_row_is_in_the_design_by_default():
    df = assign_scenarios(_pool())
    assert in_design(df).all()
    assert set(df.scenario) <= set(all_scenarios())


def test_mid_range_rows_are_outside_the_design():
    df = _pool()
    bounds = {ax: quantile_bounds(df[ax].to_numpy(), (0.25, 0.75)) for ax in df.columns[1:]}
    tagged = assign_scenarios(df, thresholds=bounds)
    # An 'm' on any axis means the row sits in neither quartile there, so it has no cell.
    assert (~in_design(tagged)).any()
    assert all("m" in code for code in tagged.loc[~in_design(tagged), "scenario"])
    # Three independent axes, each keeping its outer half -> about an eighth of the pool.
    assert 0.05 < in_design(tagged).mean() < 0.20


def test_independent_axes_populate_all_cells():
    df = assign_scenarios(_pool())
    counts = scenario_counts(df[in_design(df)])
    assert set(counts) == set(all_scenarios())
    assert all(c > 0 for c in counts.values())  # every corner of the cube is hit


def test_correlated_axes_starve_off_diagonal_cells():
    # answer perfectly tracks head -> the mixed cells (head tail, answer dense) die.
    n = 400
    head = 10.0 ** np.linspace(1, 7, n)
    df = pd.DataFrame({
        "item_id": range(n), "pv_head": head, "pv_answer": head,
        "pv_bridge": 10.0 ** np.random.RandomState(0).uniform(1, 7, n),
    })
    counts = scenario_counts(assign_scenarios(df))
    # head-tail + answer-dense (codes starting 't', ending 'd') should be empty
    assert counts["ttd"] == 0 and counts["tdd"] == 0
    corr = axis_correlations(df)
    assert corr.loc["pv_head", "pv_answer"] > 0.99


def test_stratified_sample_equalizes_cells():
    df = _pool(n=6000)
    kept = stratified_sample(df, per_cell=20, seed=0)
    counts = scenario_counts(kept)
    assert max(counts.values()) <= 20
    # with an even pool every cell should reach the cap
    assert min(counts.values()) == 20


def test_stratified_sample_keeps_only_design_rows():
    kept = stratified_sample(_pool(n=6000), per_cell=20, seed=0)
    assert set(kept.scenario) <= set(all_scenarios())


def test_stratified_sample_is_deterministic():
    df = _pool(n=6000)
    a = stratified_sample(df, per_cell=15, seed=42)
    b = stratified_sample(df, per_cell=15, seed=42)
    assert list(a.item_id) == list(b.item_id)


def test_stratified_sample_target_splits_over_eight_cells():
    df = _pool(n=6000)
    kept = stratified_sample(df, target=80, seed=0)  # 80 // 8 = 10 per cell
    assert scenario_counts(kept) and max(scenario_counts(kept).values()) <= 10
