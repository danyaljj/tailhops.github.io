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


class FakeClient(FakeViews):
    """A `FakeViews` carrying the window and slot bookkeeping `rebuild` records in the sidecar."""

    agent, fallback_agents, fallback_hits, slot_hits = "automated+user", (), 0, {}
    project, offline = "en.wikipedia", True

    def __init__(self, start: str = "202501", end: str = "202610"):
        super().__init__()
        self.start, self.end = start, end

    def cached(self, title: str) -> int:
        return 1


def _frozen_split(root):
    from comptail.data.paths import items_path
    from comptail.data.split import dump_items

    split = "work_author_birthplace"
    dump_items([_item("1"), _item("2")], items_path(split, create=True, root=root))
    return split


def test_window_conflict_reads_the_sidecar(tmp_path):
    from comptail.freq.pvtable import window_conflict

    base = tmp_path / "freq_table"
    assert window_conflict(base, "202501-202610") is None
    base.with_suffix(".meta.json").write_text('{"window": "202201-202412"}')
    assert window_conflict(base, "202201-202412") is None
    assert window_conflict(base, "202501-202610") == "202201-202412"


def test_rebuild_to_out_root_leaves_the_frozen_table_alone(tmp_path):
    import json

    from comptail.data.paths import freq_table_base
    from comptail.freq.pvtable import rebuild

    data, out = tmp_path / "data", tmp_path / "out"
    split = _frozen_split(data)
    frozen = freq_table_base(split, create=True, root=data)
    frozen.with_suffix(".csv").write_text("frozen\n")
    frozen.with_suffix(".meta.json").write_text('{"window": "202201-202412"}')

    got = rebuild(split, client=FakeClient(), items_root=data, out_root=out)
    assert got["rows"] == 2 and got["stale"] is None
    assert frozen.with_suffix(".csv").read_text() == "frozen\n"
    meta = json.loads(freq_table_base(split, root=out).with_suffix(".meta.json").read_text())
    assert meta["window"] == "202501-202610"


def test_rebuild_refuses_to_overwrite_another_window(tmp_path):
    import pytest

    from comptail.data.paths import freq_table_base
    from comptail.freq.pvtable import rebuild

    data = tmp_path / "data"
    split = _frozen_split(data)
    frozen = freq_table_base(split, create=True, root=data)
    frozen.with_suffix(".csv").write_text("frozen\n")
    frozen.with_suffix(".meta.json").write_text('{"window": "202201-202412"}')

    with pytest.raises(SystemExit, match="--out-root"):
        rebuild(split, client=FakeClient(), items_root=data, out_root=data)
    assert frozen.with_suffix(".csv").read_text() == "frozen\n"
