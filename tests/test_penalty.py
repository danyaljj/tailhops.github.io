"""Offline unit tests for the compositional penalty (no network)."""

import pytest

from comptail.analysis.penalty import (
    PenaltyStats,
    item_penalty,
    item_penalty_over_legs,
    penalty_over_group,
)
from comptail.analysis.stats import chance_corrected


def test_item_penalty_zero_when_matches_independent_baseline():
    # knows both parts, chains successfully => penalty 0
    assert item_penalty(True, [True, True]) == 0.0


def test_item_penalty_positive_when_knows_parts_but_fails_chain():
    # the core phenomenon: both sub-facts known, composed answer wrong => penalty -1.0
    assert item_penalty(False, [True, True]) == -1.0


def test_item_penalty_multiplies_over_every_hop():
    # a 3-hop item's baseline is the product of all three, so one missing hop zeroes it.
    assert item_penalty(False, [True, True, False]) == 0.0
    assert item_penalty(True, [True, True, True]) == 0.0


def test_group_penalty_isolates_composition_gap():
    # 100% on each sub-hop, but only 50% on the full chain.
    stats = penalty_over_group(
        correct_full=[True, False, True, False],
        correct_hops=[[True, True]] * 4,
    )
    assert stats.acc_full == 0.5
    assert stats.expected_independent == 1.0
    assert stats.penalty == -0.5  # 0.5 - 1.0*1.0
    assert stats.has_headroom is True
    assert stats.n_hops == 2


def test_group_penalty_carries_every_hop_past_two():
    stats = penalty_over_group(
        correct_full=[False] * 4,
        correct_hops=[[True, True, False]] * 4,
    )
    assert stats.n_hops == 3
    assert stats.acc_hops == (1.0, 1.0, 0.0)


def test_headroom_flag_false_when_singlehop_collapsed():
    stats = penalty_over_group(
        correct_full=[False] * 10,
        correct_hops=[[False, True]] * 10,
    )
    assert stats.expected_independent == 0.0
    assert stats.has_headroom is False


def test_group_penalty_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        penalty_over_group([True], [[True, False], [True, True]])


def test_group_penalty_rejects_ragged_hop_counts():
    with pytest.raises(ValueError):
        penalty_over_group([True, True], [[True, True], [True, True, True]])


def test_group_penalty_rejects_empty():
    with pytest.raises(ValueError):
        penalty_over_group([], [])


# --- the parallel counterpart: the combination held against every leg at once ---
def test_over_legs_penalty_charges_only_the_combination():
    # Both legs known and the combination right, so the composed answer is fully predicted.
    assert item_penalty_over_legs(True, [True, True], True) == 0.0
    # Both legs and the comparison known, yet the composed question failed: the core phenomenon.
    assert item_penalty_over_legs(False, [True, True], True) == -1.0


def test_over_legs_penalty_is_zeroed_by_any_missing_leg():
    assert item_penalty_over_legs(False, [True, False], True) == 0.0
    assert item_penalty_over_legs(True, [True, False], True) == 1.0


def test_a_parallel_marginal_holds_every_leg_where_a_chain_holds_its_longest_prefix():
    """The two differ whenever there are several prefixes, which is exactly the parallel case."""
    chain = PenaltyStats(n=10, acc_full=0.5, acc_hops=(0.9, 0.8, 0.7), acc_prefixes=(0.6, 0.5))
    parallel = PenaltyStats(
        n=10, acc_full=0.5, acc_hops=(0.9, 0.8, 0.7), acc_prefixes=(0.6, 0.5), parallel=True
    )
    # A chain takes the LONGEST prefix times the hop it leaves out.
    assert chain.expected_marginal == pytest.approx(0.5 * 0.7)
    # A parallel item holds every leg at once, then charges the combination.
    assert parallel.expected_marginal == pytest.approx(0.6 * 0.5 * 0.7)


def test_the_parallel_flag_is_off_by_default_so_every_chain_pool_is_unchanged():
    stats = PenaltyStats(n=1, acc_full=1.0, acc_hops=(1.0,), acc_prefixes=(0.5,))
    assert stats.parallel is False
    assert penalty_over_group([True], [[True]], [[True]]).parallel is False


def test_chance_corrected_accuracy_zeroes_a_pure_guesser():
    # A two-option comparison whose model scores exactly the floor has learned nothing.
    assert chance_corrected(0.5, 0.5) == pytest.approx(0.0)
    assert chance_corrected(0.75, 0.5) == pytest.approx(0.5)
    assert chance_corrected(1.0, 0.5) == pytest.approx(1.0)
    # A chain has no floor, so the correction is the identity there.
    assert chance_corrected(0.3, 0.0) == pytest.approx(0.3)
