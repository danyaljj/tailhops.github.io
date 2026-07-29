"""Offline round-trip tests for eval-result persistence (no model)."""

from comptail.eval.io import dump_results, load_results
from comptail.eval.runner import ItemResult


def test_results_roundtrip(tmp_path):
    results = [
        ItemResult("a-1", "wd_birthplace", "direct", True, True, False, conf_2hop=-0.5),
        ItemResult("a-2", "wd_birthplace", "direct", False, True, True, conf_2hop=None),
    ]
    path = dump_results(results, tmp_path / "results.jsonl")
    loaded = load_results(path)
    assert loaded == results


def test_conf_optional(tmp_path):
    r = ItemResult("x", "wd_birthplace", "direct", True, False, True)
    path = dump_results([r], tmp_path / "r.jsonl")
    assert load_results(path)[0].conf_2hop is None
