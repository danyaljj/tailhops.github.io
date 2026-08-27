"""Offline unit tests for the automated report's arithmetic (no results tree, no network)."""

import numpy as np
import pandas as pd
import pytest

from comptail.analysis.report import (
    REFERENCE_P,
    _md_table,
    _pct,
    _signed,
    binding_cell,
    cells_section,
    power_section,
    stats_for,
)
from comptail.analysis.stats import mde_two_proportions, wilson
from comptail.eval.runner import ItemResult


def _result(item_id, full, hops, prefixes=()):
    return ItemResult(item_id=item_id, dataset="ds", condition="direct", correct_full=full,
                      correct_hops=hops, correct_prefixes=prefixes)


# --- the power arithmetic, which is what a per-cell count buys -----------------
def test_the_detectable_gap_shrinks_as_one_over_root_n():
    # Quadrupling a cell halves the smallest difference it can resolve.
    assert mde_two_proportions(2000) == pytest.approx(mde_two_proportions(500) / 2, rel=1e-6)


def test_the_quoted_per_cell_gaps_are_the_ones_the_design_was_sized_against():
    assert mde_two_proportions(500) == pytest.approx(0.081, abs=0.001)
    assert mde_two_proportions(1000) == pytest.approx(0.057, abs=0.001)
    assert mde_two_proportions(2000) == pytest.approx(0.041, abs=0.001)


def test_the_detectable_gap_matches_the_closed_form_it_claims():
    n, p = 1234, REFERENCE_P
    expected = (1.959964 + 0.8416212) * np.sqrt(2 * p * (1 - p) / n)
    assert mde_two_proportions(n) == pytest.approx(expected, rel=1e-9)


def test_an_empty_cell_has_no_detectable_gap():
    assert np.isnan(mde_two_proportions(0))


def test_a_wilson_interval_brackets_its_estimate_and_narrows_with_n():
    p_small, lo_small, hi_small = wilson(30, 100)
    p_big, lo_big, hi_big = wilson(300, 1000)
    assert lo_small < p_small < hi_small
    assert (hi_big - lo_big) < (hi_small - lo_small)


def test_a_wilson_interval_stays_inside_zero_and_one_at_the_extremes():
    _, lo, hi = wilson(0, 20)
    assert lo == 0.0 and 0.0 < hi < 1.0


# --- the binding cell, which a partial rung must not understate ---------------
def test_the_binding_cell_is_read_off_the_best_covered_rung():
    cells = pd.DataFrame([
        {"scenario": "ttt", "effort": "low", "n": 2000, "acc_full": 0.1, "penalty": 0.0},
        {"scenario": "ddd", "effort": "low", "n": 2000, "acc_full": 0.3, "penalty": 0.0},
        # xhigh died partway through, so its cells are smaller than the design's.
        {"scenario": "ttt", "effort": "xhigh", "n": 900, "acc_full": 0.1, "penalty": 0.0},
        {"scenario": "ddd", "effort": "xhigh", "n": 1200, "acc_full": 0.3, "penalty": 0.0},
    ])
    assert binding_cell(cells) == 2000
    assert "2,000 items" in power_section(cells)


def test_the_cell_table_reports_the_design_size_not_the_partial_rungs():
    cells = pd.DataFrame([
        {"scenario": "tt", "effort": "low", "n": 2000, "acc_full": 0.10, "penalty": 0.0},
        {"scenario": "tt", "effort": "xhigh", "n": 900, "acc_full": 0.12, "penalty": 0.0},
    ])
    body = cells_section("work_author_birthplace_stratified", cells)
    assert "| tt | 2,000 | 10.0% | 12.0% |" in body


def test_a_dataset_without_scenarios_says_so_rather_than_failing():
    assert "no factorial design" in cells_section("work_author_birthplace", pd.DataFrame())
    # The power table still stands on its own, since it is arithmetic not data.
    assert "detectable gap" in power_section(pd.DataFrame())


# --- the penalty account the ladder table is built from -----------------------
def test_the_penalty_is_composed_accuracy_minus_the_product_of_the_hops():
    results = [
        _result("a", True, (True, True)),
        _result("b", False, (True, True)),
        _result("c", False, (True, False)),
        _result("d", False, (False, False)),
    ]
    st = stats_for(results)
    assert st.n == 4
    assert st.acc_full == 0.25
    assert st.acc_hops == (0.75, 0.5)
    assert st.expected_independent == pytest.approx(0.375)
    assert st.penalty == pytest.approx(0.25 - 0.375)


def test_a_collapsed_hop_product_leaves_the_penalty_no_headroom():
    # Every hop near zero means the penalty cannot move, which the ladder table has to flag.
    assert not stats_for([_result(str(i), False, (False, False)) for i in range(20)]).has_headroom


def test_prefix_accuracies_only_appear_where_the_run_asked_them():
    two_hop = stats_for([_result("a", True, (True, True))])
    assert two_hop.penalty_marginal is None
    three_hop = stats_for([_result("a", True, (True, True, False), prefixes=(True,))])
    assert three_hop.penalty_marginal == pytest.approx(1.0 - (1.0 * 0.0))


# --- formatting ---------------------------------------------------------------
def test_missing_numbers_render_as_a_dash_rather_than_nan():
    assert _pct(None) == "-" and _pct(float("nan")) == "-"
    assert _signed(None) == "-" and _signed(float("nan")) == "-"
    assert _pct(0.1234) == "12.3%"
    assert _signed(-0.05) == "-0.050"


def test_the_markdown_table_has_a_separator_row_per_column():
    table = _md_table(["a", "b"], [["1", "2"]]).splitlines()
    assert table[1] == "|---|---|"
    assert table[2] == "| 1 | 2 |"
