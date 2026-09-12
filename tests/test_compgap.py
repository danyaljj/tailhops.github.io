"""Offline tests for the knowledge-conditioned sweep read: floors, gap conditions, paired flips."""

import math
from itertools import permutations

import numpy as np
import pandas as pd
import pytest

from comptail.analysis.compgap import (
    gap_table,
    marginal_known,
    paired_flips,
    permutation_floor,
)
from comptail.eval.runner import ItemResult


def _brute_floor(preds, golds):
    n = len(preds)
    hits = sum(
        any(g and g in preds[j] for g in golds[i])
        for i in range(n) for j in range(n) if i != j
    )
    return hits / (n * (n - 1))


def test_permutation_floor_matches_every_off_diagonal_pair():
    preds = ["paris", "paris", "london", "washington dc", "rome"]
    golds = [("paris",), ("london",), ("london",), ("washington dc", "washington"), ("oslo",)]
    assert math.isclose(permutation_floor(preds, golds), _brute_floor(preds, golds))


def test_permutation_floor_is_the_mean_over_every_derangement_of_predictions():
    preds = ["a", "b", "a", "c"]
    golds = [("a",), ("a",), ("b",), ("c",)]
    n = len(preds)
    # Averaging a uniform random shuffle's accuracy equals the off-diagonal mean only over shuffles
    # that move every prediction, so check against the exact off-diagonal count instead.
    exact = _brute_floor(preds, golds)
    shuffled = [
        sum(any(g in preds[p[i]] for g in golds[i]) for i in range(n)) / n
        for p in permutations(range(n)) if all(p[i] != i for i in range(n))
    ]
    assert math.isclose(permutation_floor(preds, golds), exact)
    assert math.isclose(np.mean(shuffled), exact)


def test_permutation_floor_equals_modal_share_for_a_constant_guesser():
    preds = ["united states"] * 6
    golds = [("united states",)] * 4 + [("canada",)] * 2
    assert math.isclose(permutation_floor(preds, golds), 4 / 6)


def test_permutation_floor_is_nan_below_two_items():
    assert math.isnan(permutation_floor(["x"], [("x",)]))


def _result(full, hops, prefixes=()):
    return ItemResult(
        item_id="s-Q1", dataset="s", condition="cot", correct_full=full,
        correct_hops=tuple(hops), correct_prefixes=tuple(prefixes),
    )


def test_marginal_known_reads_hop_a_at_two_hops_and_the_longest_prefix_past_it():
    assert marginal_known(_result(False, [True, True])) is True
    assert marginal_known(_result(False, [True, False])) is False
    # A 4-hop chain holds prefix p3 (entry index 1) and hop D as fact, ignoring hops A-C.
    assert marginal_known(_result(False, [False, False, False, True], [False, True])) is True
    assert marginal_known(_result(False, [True, True, True, True], [True, False])) is False
    assert marginal_known(_result(False, [True, True, True])) is None


def test_gap_table_conditions_on_knowing_every_hop():
    df = pd.DataFrame({
        "hops": [2] * 6, "effort": ["high"] * 6,
        "correct":        [True, False, True, False, True, False],
        "all_known":      [True, True, True, False, False, False],
        "marginal_known": [True, True, True, False, True, None],
    })
    row = gap_table(df).iloc[0]
    assert row.n_all_known == 3 and math.isclose(row.acc_all_known, 2 / 3)
    assert math.isclose(row.gap_all_known, 1 / 3)
    assert row.n_missed == 3 and math.isclose(row.acc_missed, 1 / 3)
    assert row.n_marginal == 4 and math.isclose(row.acc_marginal, 3 / 4)


def test_paired_flips_counts_discordant_pairs_on_the_same_items():
    df = pd.DataFrame({
        "item_id": ["a", "b", "c", "d"] * 2,
        "effort": ["none"] * 4 + ["high"] * 4,
        "correct": [False, False, True, True, True, True, False, True],
    })
    row = paired_flips(df).set_index("effort").loc["high"]
    assert (row.gained, row.lost, row.n) == (2, 1, 4)
    assert row.net == pytest.approx(0.25)
