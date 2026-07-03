"""Offline tests for the resumable freq-table builder (no network).

A fake client returns deterministic counts so we can exercise the CSV-checkpoint
resume path — the property that makes a multi-day hosted-API build survive
interruptions — without touching infini-gram.
"""

import pandas as pd

from comptail.data.schema import Entity, TwoHopItem
from comptail.freq.table import FIELDNAMES, build_table, done_item_ids


class FakeClient:
    """Counts surface-form / co-occurrence calls so we can assert what re-ran."""

    def __init__(self):
        self.count_calls = 0
        self.cooc_calls = 0

    def count_surface_forms(self, forms):
        self.count_calls += 1
        return 100

    def cooccurrence(self, x_forms, y_forms, window):
        self.cooc_calls += 1
        return 5


def _item(iid: str) -> TwoHopItem:
    return TwoHopItem(
        item_id=iid,
        dataset="t",
        question="q?",
        head=Entity(name=f"H{iid}"),
        bridge=Entity(name=f"B{iid}"),
        answer=Entity(name=f"A{iid}"),
        reasoning_type="bridge",
    )


def test_build_table_writes_csv_and_parquet(tmp_path):
    out_base = tmp_path / "freq_t"
    client = FakeClient()
    df = build_table([_item("1"), _item("2")], out_base, client, window=50)

    assert list(df.columns) == FIELDNAMES
    assert len(df) == 2
    assert set(df["item_id"].astype(str)) == {"1", "2"}
    assert (df["f_head"] == 100).all()
    assert (df["cooc_head_bridge"] == 5).all()
    assert (df["min_path_freq"] == 100).all()
    assert out_base.with_suffix(".csv").exists()
    assert out_base.with_suffix(".parquet").exists()
    # 3 marginals + 2 co-occurrences per item.
    assert client.count_calls == 6
    assert client.cooc_calls == 4


def test_rerun_skips_completed_items(tmp_path):
    out_base = tmp_path / "freq_t"
    items = [_item("1"), _item("2")]

    build_table(items, out_base, FakeClient(), window=50)

    # Second client on the same output: everything is already present -> no calls.
    client2 = FakeClient()
    df = build_table(items, out_base, client2, window=50)
    assert client2.count_calls == 0
    assert client2.cooc_calls == 0
    assert len(df) == 2  # no duplicate rows appended


def test_partial_resume_only_computes_missing(tmp_path):
    out_base = tmp_path / "freq_t"
    # First pass covers only item 1 (simulates an interrupted run).
    build_table([_item("1")], out_base, FakeClient(), window=50)

    # Resume with both items: only item 2 should hit the client.
    client = FakeClient()
    df = build_table([_item("1"), _item("2")], out_base, client, window=50)
    assert client.count_calls == 3  # item 2 only: 3 marginals
    assert client.cooc_calls == 2
    assert sorted(df["item_id"].astype(str)) == ["1", "2"]


def test_fresh_rebuilds_from_scratch(tmp_path):
    out_base = tmp_path / "freq_t"
    build_table([_item("1")], out_base, FakeClient(), window=50)

    client = FakeClient()
    df = build_table([_item("1")], out_base, client, window=50, fresh=True)
    assert client.count_calls == 3  # recomputed despite being 'done'
    assert len(df) == 1


def test_done_item_ids(tmp_path):
    out_base = tmp_path / "freq_t"
    csv_path = out_base.with_suffix(".csv")
    assert done_item_ids(csv_path) == set()  # missing file

    build_table([_item("1"), _item("2")], out_base, FakeClient(), window=50)
    assert done_item_ids(csv_path) == {"1", "2"}


def test_interrupted_write_leaves_valid_prefix(tmp_path):
    """A crash mid-build must leave the finished rows readable & resumable."""
    out_base = tmp_path / "freq_t"

    class BoomClient(FakeClient):
        def cooccurrence(self, x_forms, y_forms, window):
            # Fail while processing the 2nd item, after the 1st fully wrote.
            if x_forms == _item("2").head.surface_forms():
                raise RuntimeError("simulated crash")
            return super().cooccurrence(x_forms, y_forms, window)

    try:
        build_table([_item("1"), _item("2")], out_base, BoomClient(), window=50)
    except RuntimeError:
        pass

    # Item 1 was flushed row-by-row, so it survives the crash and resume sees it.
    assert done_item_ids(out_base.with_suffix(".csv")) == {"1"}
    df = build_table([_item("1"), _item("2")], out_base, FakeClient(), window=50)
    assert sorted(df["item_id"].astype(str)) == ["1", "2"]
    assert len(pd.read_csv(out_base.with_suffix(".csv"))) == 2
