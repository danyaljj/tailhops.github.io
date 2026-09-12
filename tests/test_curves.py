"""Offline tests for the generalized-mean axis and the freq/eval join behind the curves page."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from comptail.analysis import curves
from comptail.analysis.stats import binned_counts, binned_rate, decade_bins
from comptail.eval.depth import slice_result
from comptail.eval.runner import ItemResult
from comptail.freq.pvtable import geomean_freq, power_mean_freq

NODES = ["pv_head", "pv_bridge", "pv_answer"]


def _frame(rows: list[list[float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=NODES)


# --- the generalized mean ------------------------------------------------------


def test_p_zero_is_the_geometric_mean():
    df = _frame([[10, 1000, 100000], [1, 5, 9], [700, 700, 700]])
    assert np.allclose(power_mean_freq(df, 0.0), geomean_freq(df))


def test_p_one_is_the_arithmetic_mean_and_p_two_the_quadratic():
    df = _frame([[10, 1000, 100000], [1, 5, 9]])
    vals = df.to_numpy(float)
    assert np.allclose(power_mean_freq(df, 1.0), vals.mean(axis=1))
    assert np.allclose(power_mean_freq(df, 2.0), np.sqrt((vals**2).mean(axis=1)))


def test_the_infinite_ends_are_the_min_and_the_max():
    """p -> -inf is `min_path_freq` and p -> +inf the max, which is why the slider stops there."""
    df = _frame([[10, 1000, 100000], [1, 5, 9], [700, 700, 700]])
    assert np.allclose(power_mean_freq(df, -math.inf), df.min(axis=1))
    assert np.allclose(power_mean_freq(df, math.inf), df.max(axis=1))
    # A large finite p approaches its limit from inside, so the slider's interior meets its ends
    # (only approaches: the mean carries a 1/N**(1/p) factor that never quite reaches 1).
    assert np.allclose(power_mean_freq(df, 60.0) / df.max(axis=1), 1.0, atol=0.02)
    assert np.allclose(power_mean_freq(df, -60.0) / df.min(axis=1), 1.0, atol=0.02)


def test_the_mean_is_monotone_in_p():
    """The power-mean inequality, which is what makes the slider a single ordered family."""
    rng = np.random.default_rng(0)
    df = _frame(10.0 ** rng.uniform(0, 8, size=(200, 3)))
    previous = power_mean_freq(df, -math.inf).to_numpy(float)
    for p in (-40, -3, -1, -0.5, 0.0, 0.5, 1, 3, 40, math.inf):
        current = power_mean_freq(df, p).to_numpy(float)
        assert (current >= previous - 1e-6).all(), f"not monotone at p={p}"
        previous = current


def test_a_big_exponent_does_not_overflow_on_real_pageviews():
    """The max-shift is what keeps `1e8 ** 40` off the intermediate, so every rung stays finite."""
    df = _frame([[1e8, 1e8, 1e8], [1, 1e8, 5]])
    for p in (-300, -40, 40, 300):
        assert np.isfinite(power_mean_freq(df, p)).all(), p


def test_a_zero_node_floors_at_one_rather_than_zeroing_the_path():
    """A zero means the article postdates the pageview window; without the floor a negative p
    would divide by it.
    """
    df = _frame([[0, 1000, 100000]])
    # The zero reads as 1, i.e. log10 0, so the geometric mean is 10 ** ((0 + 3 + 5) / 3).
    assert power_mean_freq(df, 0.0).iloc[0] == pytest.approx(10 ** (8 / 3))
    for p in (-3.0, -1.0, 0.0, 1.0, 3.0):
        value = power_mean_freq(df, p).iloc[0]
        assert math.isfinite(value) and value >= 1.0


def test_the_axis_reads_an_n_hop_table_the_same_way():
    """`path_axes` covers both table shapes, so one expression serves 2-hop and N-hop pools."""
    df = pd.DataFrame([[10, 1000, 100000, 7]],
                      columns=["pv_node0", "pv_node1", "pv_node2", "pv_node3"])
    assert np.allclose(power_mean_freq(df, 1.0), df.mean(axis=1))


def test_a_table_with_no_node_columns_is_an_error():
    with pytest.raises(ValueError, match="no pv_"):
        power_mean_freq(pd.DataFrame({"item_id": ["a"]}), 1.0)


# --- the binning ---------------------------------------------------------------


def test_binned_counts_and_binned_rate_agree():
    x = np.array([1.0, 5, 50, 60, 500, 5000])
    ok = np.array([0, 1, 1, 0, 0, 1])
    bins = decade_bins(x)
    centers, n, k = binned_counts(x, ok, bins)
    cx, rate, _, _, counts = binned_rate(x, ok, bins)
    assert np.allclose(centers, cx)
    assert (n == counts).all()
    assert np.allclose(k / n, rate)


# --- the y-axis menu -----------------------------------------------------------


def test_the_measure_menu_covers_the_composed_question_every_hop_and_every_depth():
    menu = curves.measures_for("work_author_school_year")
    assert [m["key"] for m in menu] == ["full", "hop1", "hop2", "hop3", "depth2"]
    assert menu[1]["label"] == "hop 1: work → author"


def test_the_measure_menu_reads_an_unregistered_slug_off_its_own_name():
    """The slug IS the chain, so a pool nobody registered still labels its hops."""
    menu = curves.measures_for("alpha_beta_gamma_delta")
    assert [m["label"] for m in menu if m["kind"] == "hop"] == [
        "hop 1: alpha → beta", "hop 2: beta → gamma", "hop 3: gamma → delta"]


def test_the_depth_map_agrees_with_the_depth_ladder():
    """`measure_mask` must read the same column `eval/depth.py::slice_result` reads, or the page
    silently plots the wrong rung of the ladder.
    """
    result = ItemResult(
        item_id="x", dataset="work_author_school_year", condition="cot", correct_full=True,
        correct_hops=(True, False, True), correct_prefixes=(False,),
    )
    res = pd.DataFrame([{"correct_full": result.correct_full,
                         "correct_hops": list(result.correct_hops),
                         "correct_prefixes": list(result.correct_prefixes)}])
    by_key = {m["key"]: m for m in curves.measures_for("work_author_school_year")}
    for depth in (1, 2, 3):
        key = "full" if depth == 3 else ("hop1" if depth == 1 else f"depth{depth}")
        assert bool(curves.measure_mask(res, by_key[key])[0]) is slice_result(result, depth)


def test_a_run_without_prefixes_says_so_rather_than_drawing_nothing():
    res = pd.DataFrame([{"correct_full": True, "correct_hops": [True, True, True],
                         "correct_prefixes": []}])
    depth2 = {"key": "depth2", "kind": "prefix", "index": 0}
    with pytest.raises(ValueError, match="correct_prefixes"):
        curves.measure_mask(res, depth2)


# --- discovery and the curve ---------------------------------------------------


def _pool(root, split: str, hops: int, rows: list[dict], efforts: dict[str, list[dict]]) -> None:
    """A pool on disk: a freq table plus one results file per rung, under `root`."""
    pool = root / f"{hops}-hop" / split
    pool.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(pool / "freq_table.csv", index=False)
    for effort, results in efforts.items():
        run = root / "results" / "m" / f"{hops}-hop" / split / "closed-book" / effort
        run.mkdir(parents=True)
        (run / f"results_{split}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in results))


def _fixture(root):
    rows, results = [], []
    # Two decades of popularity, ten items each, with the low decade twice as often right.
    for i in range(20):
        pv = 100 if i < 10 else 10000
        rows.append({"item_id": f"d-{i}", "pv_head": pv, "pv_bridge": pv,
                     "pv_answer": 0 if i == 0 else pv})
        results.append({"item_id": f"d-{i}", "correct_full": i % 2 == 0 if i < 10 else i % 4 == 0,
                        "correct_hops": [True, i % 3 == 0], "correct_prefixes": []})
    _pool(root, "work_author_birthplace", 2, rows, {"none": results, "low": results[:12]})
    return rows, results


def test_available_runs_needs_both_instruments(tmp_path):
    _fixture(tmp_path)
    # A sweep with no pageview table cannot be joined, so it is not offered.
    orphan = tmp_path / "results" / "m" / "2-hop" / "film_director_birthplace" / "closed-book"
    (orphan / "none").mkdir(parents=True)
    (orphan / "none" / "results_film_director_birthplace.jsonl").write_text('{"item_id": "a"}\n')
    # An empty file is a rung that never produced anything, not a rung to draw.
    empty = tmp_path / "results" / "m" / "2-hop" / "work_author_birthplace" / "closed-book" / "high"
    empty.mkdir(parents=True)
    (empty / "results_work_author_birthplace.jsonl").write_text("")

    runs = curves.available_runs(tmp_path)
    assert [r["split"] for r in runs] == ["work_author_birthplace"]
    assert runs[0]["conditions"] == {"closed-book": ["none", "low"]}  # ladder order, not alphabetic


def test_the_curve_counts_what_is_in_each_bin(tmp_path):
    _fixture(tmp_path)
    run = curves.load_run("work_author_birthplace", "m", "closed-book", root=tmp_path)
    out = curves.curve(run, p=0.0, min_bin=1)
    none = next(s for s in out["series"] if s["effort"] == "none")
    assert none["items"] == 20
    # The one zero-pageview item floors to 1 and lands in a decade of its own, below the rest.
    assert [(p["n"], p["k"]) for p in none["points"]] == [(1, 1), (9, 4), (10, 2)]
    clean = curves.curve(run, p=0.0, min_bin=1, zeros="exclude")
    kept = next(s for s in clean["series"] if s["effort"] == "none")
    assert [(p["n"], p["k"]) for p in kept["points"]] == [(9, 4), (10, 2)]
    assert [p["y"] for p in kept["points"]] == [4 / 9, 0.2]
    # The bins are taken over the whole pool, so every rung shares them.
    low = next(s for s in out["series"] if s["effort"] == "low")
    assert [p["x"] for p in low["points"]] == [p["x"] for p in none["points"]]


def test_a_sparse_bin_is_dropped_and_counted(tmp_path):
    _fixture(tmp_path)
    run = curves.load_run("work_author_birthplace", "m", "closed-book", root=tmp_path)
    out = curves.curve(run, p=0.0, min_bin=11)
    assert all(not s["points"] for s in out["series"])
    assert next(s for s in out["series"] if s["effort"] == "none")["sparse"] == 20


def test_the_zero_stratum_is_its_own_selection(tmp_path):
    """~5% of heads have zero pageviews because their article postdates the window; they are read
    on their own, never as ordinary tail.
    """
    _fixture(tmp_path)
    run = curves.load_run("work_author_birthplace", "m", "closed-book", root=tmp_path)
    assert curves.curve(run, min_bin=1, zeros="include")["pool_items"] == 20
    assert curves.curve(run, min_bin=1, zeros="exclude")["pool_items"] == 19
    only = curves.curve(run, min_bin=1, zeros="only")
    assert only["pool_items"] == 1
    assert only["zero_items"] == 1
    with pytest.raises(ValueError, match="zeros must be"):
        curves.curve(run, zeros="sometimes")


def test_the_rung_colours_come_off_the_conditions_own_ramp():
    """Hue carries the condition and lightness the rung, sampled over the FULL ladder so a partial
    sweep keeps the colours the CLI figure gives it.
    """
    full = curves.effort_colors("closed-book", ["none", "low", "medium", "high", "xhigh"])
    partial = curves.effort_colors("closed-book", ["none", "high"])
    assert partial == {"none": full["none"], "high": full["high"]}
    assert set(curves.effort_colors("open-book", ["none"]).values()).isdisjoint(full.values())


def test_both_conditions_share_one_axis_and_name_themselves(tmp_path):
    """`condition=both` is the webapp's read of `plots.py acc-vs-geomean-conditions`: two ladders
    on one set of bin edges, hue carrying the condition and the marker repeating it.
    """
    rows, results = _fixture(tmp_path)
    for effort in ("none", "low"):
        run = (tmp_path / "results" / "m" / "2-hop" / "work_author_birthplace" / "open-book"
               / effort)
        run.mkdir(parents=True)
        (run / "results_work_author_birthplace.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in results))

    closed = curves.load_run("work_author_birthplace", "m", "closed-book", root=tmp_path)
    opened = curves.load_run("work_author_birthplace", "m", "open-book", root=tmp_path)
    out = curves.curve([closed, opened], p=0.0, min_bin=1)

    assert out["condition"] == curves.BOTH
    assert out["conditions"] == ["closed-book", "open-book"]
    assert [s["label"] for s in out["series"]] == [
        "closed-book none", "closed-book low", "open-book none", "open-book low"]
    assert {s["marker"] for s in out["series"]} == {"circle", "square"}
    # One pool, so one set of edges: every curve is comparable point for point.
    assert len({tuple(p["x"] for p in s["points"]) for s in out["series"]}) == 1
    # And the same run alone gives byte-identical points, only labelled by its rung.
    alone = curves.curve(closed, p=0.0, min_bin=1)
    assert [s["label"] for s in alone["series"]] == ["none", "low"]
    assert alone["series"][0]["points"] == out["series"][0]["points"]
    assert alone["conditions"] == ["closed-book"]


def test_conditions_on_one_axis_must_be_one_pool(tmp_path):
    _fixture(tmp_path)
    rows = [{"item_id": "x-0", "pv_head": 10, "pv_bridge": 10, "pv_answer": 10}]
    _pool(tmp_path, "film_director_birthplace", 2, rows,
          {"none": [{"item_id": "x-0", "correct_full": True, "correct_hops": [True, True],
                     "correct_prefixes": []}]})
    a = curves.load_run("work_author_birthplace", "m", "closed-book", root=tmp_path)
    b = curves.load_run("film_director_birthplace", "m", "closed-book", root=tmp_path)
    with pytest.raises(ValueError, match="same pool"):
        curves.curve([a, b])
    with pytest.raises(ValueError, match="at least one run"):
        curves.curve([])


def test_a_missing_sweep_is_an_error_not_an_empty_chart(tmp_path):
    _fixture(tmp_path)
    with pytest.raises(ValueError, match="no results"):
        curves.load_run("work_author_birthplace", "m", "open-book", root=tmp_path)
