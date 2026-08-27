"""Offline tests for the one-shot rewrite of retired 2-hop result/trace files (no model)."""

import json

import pytest

from comptail.eval.io import load_results
from comptail.eval.migrate import (
    migrate_file,
    migrate_result,
    migrate_trace,
    needs_migration,
)

_LEGACY_2HOP = {
    "item_id": "work_author_birthplace-Q1", "dataset": "work_author_birthplace", "condition": "cot",
    "correct_2hop": False, "correct_a": True, "correct_b": False,
    "conf_2hop": -0.62, "model": "Qwen/Qwen3.5-9B", "effort": "medium",
}

_LEGACY_3HOP = {
    **_LEGACY_2HOP,
    "item_id": "work_author_school_year-Q2", "dataset": "work_author_school_year",
    "correct_hops": [True, False, True], "correct_prefixes": [False],
}


def test_a_two_hop_row_rebuilds_its_hop_account_from_the_retired_pair():
    out = migrate_result(dict(_LEGACY_2HOP))
    assert out["correct_full"] is False
    assert out["correct_hops"] == [True, False]
    assert out["correct_prefixes"] == []
    assert out["conf_full"] == -0.62
    assert not {"correct_2hop", "correct_a", "correct_b", "conf_2hop"} & set(out)


def test_a_three_hop_row_keeps_every_hop_rather_than_the_projection():
    out = migrate_result(dict(_LEGACY_3HOP))
    assert out["correct_hops"] == [True, False, True]
    assert out["correct_prefixes"] == [False]


def test_provenance_survives_the_rewrite():
    out = migrate_result(dict(_LEGACY_2HOP))
    assert (out["model"], out["effort"], out["dataset"]) == (
        "Qwen/Qwen3.5-9B", "medium", "work_author_birthplace"
    )


def test_migration_is_idempotent():
    once = migrate_result(dict(_LEGACY_3HOP))
    assert migrate_result(dict(once)) == once


def test_a_trace_row_relabels_only_the_composed_hop():
    trace = {"item_id": "x", "hops": [{"which": "2hop"}, {"which": "a"}, {"which": "p2"}]}
    assert [h["which"] for h in migrate_trace(trace)["hops"]] == ["full", "a", "p2"]


def test_a_migrated_file_loads_through_the_strict_reader(tmp_path):
    path = tmp_path / "results_work_author_birthplace.jsonl"
    path.write_text(json.dumps(_LEGACY_2HOP) + "\n" + json.dumps(_LEGACY_3HOP) + "\n")
    assert needs_migration(path) is True

    assert migrate_file(path) == 2
    results = load_results(path)
    assert [r.correct_hops for r in results] == [(True, False), (True, False, True)]
    assert needs_migration(path) is False

    # The original is kept beside it, unchanged.
    backups = list(tmp_path.glob("results_work_author_birthplace.jsonl.pre-nhop-*"))
    assert len(backups) == 1
    assert json.loads(backups[0].read_text().splitlines()[0]) == _LEGACY_2HOP


def test_a_result_file_with_no_hop_account_is_left_alone(tmp_path):
    # `correct_match`-style results score one question and have no hop account to rewrite.
    path = tmp_path / "results_other.jsonl"
    row = {"item_id": "x-1", "dataset": "other", "condition": "direct",
           "correct_match": True, "extracted": "Utrecht", "confidence": 85.0}
    path.write_text(json.dumps(row) + "\n")
    assert needs_migration(path) is False


def test_a_trace_file_with_a_single_hop_still_gets_relabelled(tmp_path):
    # Ordinary ItemTraces, so the composed hop's label moves with everything else.
    path = tmp_path / "traces_other.jsonl"
    path.write_text(json.dumps({"item_id": "x-1", "hops": [{"which": "2hop"}]}) + "\n")
    assert needs_migration(path) is True
    migrate_file(path)
    assert json.loads(path.read_text())["hops"][0]["which"] == "full"


def test_an_empty_file_needs_nothing(tmp_path):
    path = tmp_path / "results_empty.jsonl"
    path.write_text("")
    assert needs_migration(path) is False


def test_a_file_whose_two_accounts_conflict_is_refused(tmp_path):
    # correct_a says True where correct_hops[0] says False — one of them is wrong, so stop.
    bad = {**_LEGACY_3HOP, "correct_a": False}
    path = tmp_path / "results_bad.jsonl"
    path.write_text(json.dumps(bad) + "\n")
    with pytest.raises(ValueError, match="disagree"):
        migrate_file(path)
    # The original is left exactly as it was, with no half-written twin beside it.
    assert json.loads(path.read_text()) == bad
    assert not list(tmp_path.glob("*.nhop-tmp"))
