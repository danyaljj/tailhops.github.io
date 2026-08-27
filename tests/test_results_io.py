"""Offline round-trip tests for eval-result persistence (no model)."""

import pytest

from comptail.eval.io import dump_results, load_results
from comptail.eval.runner import ItemResult


def test_results_roundtrip(tmp_path):
    results = [
        ItemResult("a-1", "work_author_birthplace", "direct", True, (True, False), conf_full=-0.5),
        ItemResult("a-2", "work_author_birthplace", "direct", False, (True, True), conf_full=None),
    ]
    path = dump_results(results, tmp_path / "results.jsonl")
    loaded = load_results(path)
    assert loaded == results


def test_conf_optional(tmp_path):
    r = ItemResult("x", "work_author_birthplace", "direct", True, (False, True))
    path = dump_results([r], tmp_path / "r.jsonl")
    assert load_results(path)[0].conf_full is None


def test_roundtrip_keeps_every_hop_and_prefix_past_two(tmp_path):
    r = ItemResult(
        "y", "work_author_school_year", "cot", False, (True, False, True), correct_prefixes=(True,)
    )
    path = dump_results([r], tmp_path / "r.jsonl")
    loaded = load_results(path)[0]
    assert loaded.correct_hops == (True, False, True)
    assert loaded.correct_prefixes == (True,)
    assert loaded.n_hops == 3


def test_a_result_must_carry_its_hops():
    # An empty account is a construction bug, not a 2-hop default to be filled in.
    with pytest.raises(ValueError):
        ItemResult("z", "work_author_birthplace", "direct", True, ())
