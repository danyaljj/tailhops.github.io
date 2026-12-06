"""Offline checks of the TailHop release helpers."""

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from comptail.analysis import release


def test_legacy_two_hop_item_normalizes_to_three_nodes_and_two_sub_questions():
    item = {"question": "q", "sub_q_a": "a?", "sub_q_b": "b?",
            "head": {"name": "H", "qid": "Q1", "aliases": [], "wiki_title": "H"},
            "bridge": {"name": "B", "qid": "Q2", "aliases": ["b"], "wiki_title": "B"},
            "answer": {"name": "A", "qid": "Q3", "aliases": [], "wiki_title": "A"}}
    assert [n["qid"] for n in release.normalized_nodes(item)] == ["Q1", "Q2", "Q3"]
    assert release.rendered_questions(item) == (["a?", "b?"], [], ["q"])


def test_pageview_columns_sort_numerically_past_nine():
    freq = pd.DataFrame(columns=[f"pv_node{i}" for i in (10, 2, 0, 1, 9)])
    assert release.pv_columns(freq) == [f"pv_node{i}" for i in (0, 1, 2, 9, 10)]


def test_split_of_keeps_underscored_slug():
    assert release.split_of("work_author_school_year-Q100308294") == "work_author_school_year"


def test_shard_writer_rotates_and_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "SHARD_ROWS", 3)
    w = release.ShardWriter(tmp_path, "x", pa.schema([("v", pa.int64())]))
    w.write([{"v": i} for i in range(4)])
    w.write([{"v": i} for i in range(4, 7)])
    w.close()
    files = sorted(tmp_path.glob("x-*.parquet"))
    assert [pq.read_table(f).num_rows for f in files] == [3, 3, 1] and w.total == 7
