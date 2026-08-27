"""Offline tests for the resumable pageview-table builder (no network)."""

import pandas as pd

from comptail.data.schema import Entity, TwoHopItem
from comptail.freq.pvtable import FIELDNAMES, build_row, build_table


class FakeViews:
    """Returns a deterministic view count per entity name; counts calls."""

    def __init__(self):
        self.calls = 0

    def views_for_entity(self, entity: Entity) -> int:
        self.calls += 1
        return {"H": 300, "B": 200, "A": 50}.get(entity.name[0], 1)


def _item(iid: str) -> TwoHopItem:
    return TwoHopItem(
        item_id=iid,
        dataset="work_author_birthplace",
        question="q?",
        head=Entity(name=f"H{iid}"),
        bridge=Entity(name=f"B{iid}"),
        answer=Entity(name=f"A{iid}"),
        reasoning_type="2hop_template",
    )


def test_build_row_mirrors_pv_into_f_columns():
    row = build_row(_item("1"), FakeViews())
    assert row["pv_head"] == 300 and row["f_head"] == 300
    assert row["pv_answer"] == 50 and row["f_answer"] == 50
    assert row["min_path_freq"] == 50  # min(300, 200, 50)


def test_build_table_writes_csv_and_parquet(tmp_path):
    out_base = tmp_path / "freq_wd"
    df = build_table([_item("1"), _item("2")], out_base, FakeViews())
    assert list(df.columns) == FIELDNAMES
    assert len(df) == 2
    assert (df["pv_answer"] == 50).all()
    assert out_base.with_suffix(".csv").exists()
    assert out_base.with_suffix(".parquet").exists()


def test_rerun_skips_completed_items(tmp_path):
    out_base = tmp_path / "freq_wd"
    items = [_item("1"), _item("2")]
    build_table(items, out_base, FakeViews())

    client2 = FakeViews()
    df = build_table(items, out_base, client2)
    assert client2.calls == 0  # all present -> no lookups
    assert len(df) == 2
    assert len(pd.read_csv(out_base.with_suffix(".csv"))) == 2
