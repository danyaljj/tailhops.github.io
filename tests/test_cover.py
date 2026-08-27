"""Offline unit tests for diversity-covering selection over the ranked skeletons."""

import numpy as np
import pytest

from comptail.data import cover

# Three near-identical "where was the creator born" chains, then two genuinely different ones.
SUBJ = {
    "P50": {"Q47461344": 90_000}, "P57": {"Q11424": 90_000}, "P86": {"Q2188189": 90_000},
    "P19": {"Q5": 90_000}, "P131": {"Q486972": 90_000}, "P361": {"Q1656682": 90_000},
}
OBJ = {
    "P50": {"Q5": 90_000}, "P57": {"Q5": 90_000}, "P86": {"Q5": 90_000},
    "P19": {"Q515": 90_000}, "P131": {"Q486972": 90_000}, "P361": {"Q1656682": 90_000},
}


def _row(relations, est_pool, terminal_literal=False):
    return {"relations": relations, "est_pool": est_pool,
            "terminal_literal": str(terminal_literal)}


RANKED = [
    _row("P50>P19", 100_000), _row("P57>P19", 90_000), _row("P86>P19", 80_000),
    _row("P131>P361", 70_000), _row("P361>P131", 60_000),
]


def _shape(relations):
    return cover.shape_of(relations.split(">"), SUBJ, OBJ)


def test_a_batch_of_near_duplicates_is_reduced_to_one_representative():
    picked = cover.select_rows(RANKED, 2, SUBJ, OBJ)
    relations = [r["relations"] for r in picked]
    # P50>P19 and P57>P19 are one question in two costumes, so the second pick leaves that family.
    assert relations[0] == "P50>P19"
    assert relations[1] not in {"P57>P19", "P86>P19"}


def test_the_covering_batch_is_less_self_similar_than_the_top_k_is():
    """The whole point: a scalar ranking's head is one family, and spread is a set property."""
    def spread(rows):
        shapes = [_shape(r["relations"]) for r in rows]
        pairs = [cover.similarity(a, b)
                 for i, a in enumerate(shapes) for b in shapes[i + 1:]]
        return sum(pairs) / len(pairs)

    assert spread(cover.select_rows(RANKED, 3, SUBJ, OBJ)) < spread(RANKED[:3])


def test_the_first_pick_is_still_the_best_scoring_row():
    """A cover pass must never drop the single best candidate to buy spread."""
    assert cover.select_rows(RANKED, 1, SUBJ, OBJ)[0]["relations"] == "P50>P19"
    assert cover.select_rows(RANKED, 4, SUBJ, OBJ)[0]["relations"] == "P50>P19"


def test_selection_is_deterministic_under_ties():
    sims = np.eye(4)
    quality = np.ones(4)
    assert cover.select(sims, quality, 3) == [0, 1, 2]
    assert cover.select(sims, quality, 3) == cover.select(sims, quality, 3)


def test_asking_for_more_than_there_is_returns_everything_once():
    picked = cover.select_rows(RANKED, 99, SUBJ, OBJ)
    assert len(picked) == len(RANKED)
    assert len({r["relations"] for r in picked}) == len(RANKED)


def test_two_chains_sharing_neither_end_nor_relation_are_dissimilar():
    assert cover.similarity(_shape("P50>P19"), _shape("P57>P19")) > 0.5
    assert cover.similarity(_shape("P50>P19"), _shape("P361>P131")) < 0.2
    # A chain is maximally similar to itself, which is what anchors the scale.
    assert cover.similarity(_shape("P50>P19"), _shape("P50>P19")) == pytest.approx(1.0)


def test_a_property_with_no_signature_still_scores_rather_than_dividing_by_zero():
    shape = cover.shape_of(["P999", "P998"], {}, {})
    assert cover.similarity(shape, _shape("P50>P19")) >= 0.0
