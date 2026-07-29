"""Offline tests for the seeded BrowseComp sample and the jsonl round-trips."""

from __future__ import annotations

from comptail.browsecomp.build import draw_sample
from comptail.browsecomp.io import (
    dump_items,
    dump_results,
    load_items,
    load_results,
    result_from_dict,
    result_to_dict,
)
from comptail.browsecomp.schema import BrowseCompItem, BrowseCompResult


def _pool(n: int = 50) -> list[BrowseCompItem]:
    return [
        BrowseCompItem(
            item_id=f"browsecomp-{i:04d}", dataset="browsecomp",
            question=f"q{i}", answer=f"a{i}", canary="c",
        )
        for i in range(n)
    ]


def test_the_sample_is_deterministic_for_a_fixed_seed():
    ids = [it.item_id for it in draw_sample(_pool(), 10, seed=0)]
    assert ids == [it.item_id for it in draw_sample(_pool(), 10, seed=0)]


def test_a_different_seed_draws_a_different_sample():
    a = [it.item_id for it in draw_sample(_pool(), 10, seed=0)]
    b = [it.item_id for it in draw_sample(_pool(), 10, seed=1)]
    assert a != b


def test_the_sample_is_a_subset_of_the_full_set():
    pool = _pool()
    sample = draw_sample(pool, 10, seed=0)
    assert len(sample) == 10
    assert {it.item_id for it in sample} <= {it.item_id for it in pool}


def test_requesting_more_than_the_pool_keeps_everything():
    pool = _pool(5)
    assert [it.item_id for it in draw_sample(pool, 200, seed=0)] == [it.item_id for it in pool]


def test_item_jsonl_round_trips(tmp_path):
    pool = _pool(3)
    path = dump_items(pool, tmp_path / "items.jsonl")
    assert load_items(path) == pool


def test_result_jsonl_round_trips_including_the_unset_judge_column(tmp_path):
    rows = [
        BrowseCompResult(
            item_id="browsecomp-0000", dataset="browsecomp", condition="retrieval",
            correct_match=True, extracted="Utrecht", confidence=85.0,
            gold_in_snippets=True, n_searches=3, model="m", effort="low",
        ),
        BrowseCompResult(
            item_id="browsecomp-0001", dataset="browsecomp", condition="direct",
            correct_match=False, extracted="", correct_judge=True, judge_model="j",
        ),
    ]
    path = dump_results(rows, tmp_path / "results.jsonl")
    loaded = load_results(path)
    assert loaded == rows
    # None means "not judged", which must survive the round trip as None rather than False.
    assert loaded[0].correct_judge is None
    assert loaded[1].correct_judge is True


def test_an_unjudged_row_loads_when_the_judge_columns_are_absent_entirely():
    d = result_to_dict(
        BrowseCompResult(
            item_id="x", dataset="browsecomp", condition="direct",
            correct_match=False, extracted="",
        )
    )
    del d["correct_judge"], d["judge_model"]
    assert result_from_dict(d).correct_judge is None
