"""Offline unit tests for the frequency metrics (no network)."""

import math

import pytest

from comptail.freq.metrics import PathFrequencies, association, npmi, pmi


def test_min_path_freq_picks_rarest():
    pf = PathFrequencies(
        f_head=1000, f_bridge=5, f_answer=200,
        assoc_head_bridge=3.0, assoc_bridge_answer=1.0,
    )
    assert pf.min_path_freq == 5
    assert pf.min_assoc == 1.0


def test_pmi_positive_when_cooccur_above_chance():
    # x and y each appear 100 times; independence would predict ~0.01 co-occur,
    # observing 100 co-occurrences => strongly positive PMI.
    val = pmi(count_x=100, count_y=100, count_xy=100, corpus_size=1_000_000)
    assert val > 0


def test_pmi_negative_when_common_entities_never_cooccur():
    # For COMMON entities, independence predicts many co-occurrences, so observing
    # zero is strong evidence of a rare/absent link => negative PMI.
    val = pmi(count_x=10_000, count_y=10_000, count_xy=0, corpus_size=1_000_000)
    assert val < 0


def test_pmi_smoothing_dominates_for_rare_entities():
    # Documented caveat: for RARE entities the expected co-occurrence under
    # independence is << 1, so the additive-smoothing pseudo-count looks like
    # enrichment and PMI is NOT negative even at zero co-occurrence. The
    # association axis must account for this when scoring the deep tail.
    val = pmi(count_x=100, count_y=100, count_xy=0, corpus_size=1_000_000)
    assert val > 0


def test_association_is_pmi():
    args = (50, 80, 20, 500_000)
    assert association(*args) == pmi(*args)


def test_pmi_rejects_nonpositive_corpus():
    with pytest.raises(ValueError):
        pmi(1, 1, 1, 0)


def test_npmi_bounded():
    val = npmi(count_x=100, count_y=100, count_xy=100, corpus_size=1_000_000)
    assert -1.0 <= val <= 1.0
    assert npmi(1, 1, 0, 1000) == -1.0


def test_high_freq_low_assoc_is_the_h2a_regime():
    """Two common entities that rarely co-occur => low/negative association."""
    common_but_unlinked = pmi(10_000, 10_000, 1, 10_000_000)
    common_and_linked = pmi(10_000, 10_000, 5_000, 10_000_000)
    assert common_but_unlinked < common_and_linked
    assert math.isfinite(common_but_unlinked)
