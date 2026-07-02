"""Offline unit tests for the compositional penalty (no network)."""

import pytest

from comptail.analysis.penalty import item_penalty, penalty_over_group


def test_item_penalty_zero_when_matches_independent_baseline():
    # knows both parts, chains successfully => penalty 0
    assert item_penalty(correct_2hop=True, correct_a=True, correct_b=True) == 0.0


def test_item_penalty_positive_when_knows_parts_but_fails_chain():
    # the core phenomenon: both sub-facts known, 2-hop wrong => penalty 1.0
    assert item_penalty(correct_2hop=False, correct_a=True, correct_b=True) == -1.0


def test_group_penalty_isolates_composition_gap():
    # 100% on each sub-hop, but only 50% on the full chain.
    stats = penalty_over_group(
        correct_2hop=[True, False, True, False],
        correct_a=[True, True, True, True],
        correct_b=[True, True, True, True],
    )
    assert stats.acc_2hop == 0.5
    assert stats.expected_independent == 1.0
    assert stats.penalty == -0.5  # 0.5 - 1.0*1.0
    assert stats.has_headroom is True


def test_headroom_flag_false_when_singlehop_collapsed():
    stats = penalty_over_group(
        correct_2hop=[False] * 10,
        correct_a=[False] * 10,
        correct_b=[True] * 10,
    )
    assert stats.expected_independent == 0.0
    assert stats.has_headroom is False


def test_group_penalty_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        penalty_over_group([True], [True, False], [True])


def test_group_penalty_rejects_empty():
    with pytest.raises(ValueError):
        penalty_over_group([], [], [])
