"""Offline checks of how the evaluation set is capped and how results are restricted to it."""

import pandas as pd

from comptail.analysis import evalset


def test_cap_cells_trims_only_full_cells_whatever_the_row_order():
    questions = pd.DataFrame({"item_id": [f"{i:016x}" for i in range(13)],
                              "hops": [2] * 10 + [3] * 3, "bucket": ["d4"] * 10 + ["d5"] * 3})
    capped = evalset.cap_cells(questions, 4)
    assert capped.groupby("hops").size().to_dict() == {2: 4, 3: 3}
    shuffled = evalset.cap_cells(questions.sample(frac=1, random_state=1), 4)
    assert set(capped.item_id) == set(shuffled.item_id)


def test_restrict_drops_other_questions_and_takes_the_new_decade(monkeypatch):
    kept = pd.DataFrame({"bucket": ["d3", "d7"], "pv_geomean": [2500.0, 2e7]},
                        index=pd.Index(["a", "b"], name="item_id"))
    monkeypatch.setattr(evalset, "questions", lambda: kept)
    rows = pd.DataFrame({"item_id": ["a", "b", "c"], "bucket": ["d2", "d6", "d1"],
                         "pv_geomean": [900.0, 9e6, 50.0]})
    out = evalset.restrict(rows)
    assert list(out.item_id) == ["a", "b"]
    assert list(out.bucket) == ["d3", "d7"]
    assert list(out.pv_geomean) == [2500.0, 2e7]


def test_restrict_adds_no_pageview_column_the_rows_lacked(monkeypatch):
    kept = pd.DataFrame({"bucket": ["d3"], "pv_geomean": [2500.0]},
                        index=pd.Index(["a"], name="item_id"))
    monkeypatch.setattr(evalset, "questions", lambda: kept)
    out = evalset.restrict(pd.DataFrame({"item_id": ["a"], "bucket": ["d2"]}))
    assert list(out.columns) == ["item_id", "bucket"]
