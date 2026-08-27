"""Offline unit tests for the one-shot rewrite of `reject` once a relation is ruled unaskable."""

import csv

import pytest

from comptail.data import reject, relgraph


def _write(path, rows, gz=False):
    names = ["relations", "n_hops", "est_pool", "reject"]
    with relgraph._open_w(path, gz=gz) as fh:
        w = csv.DictWriter(fh, fieldnames=names)
        w.writeheader()
        w.writerows(rows)
    return path


def _rows(path):
    with relgraph._open_r(path) as fh:
        return list(csv.DictReader(fh))


ROWS = [
    {"relations": "P50>P19", "n_hops": "2", "est_pool": "900", "reject": ""},
    {"relations": "P50>P910", "n_hops": "2", "est_pool": "800", "reject": ""},
    {"relations": "P138>P569", "n_hops": "2", "est_pool": "700", "reject": ""},
    {"relations": "P50>P910", "n_hops": "2", "est_pool": "600", "reject": "thin_property"},
]


def test_the_migrator_rewrites_only_the_reject_cell_and_backs_the_file_up(tmp_path):
    path = _write(tmp_path / "skeletons.csv", ROWS)
    before = _rows(path)
    done = reject.apply_file(path, backup=True, stamp="t0")
    after = _rows(path)

    assert done.changed == 2
    assert [r["reject"] for r in after] == [
        "", "unaskable:P910:wikipedia_internal", "unaskable:P138:eponymy", "thin_property"]
    # Every other cell of every row is untouched, which is what makes this a cell rewrite.
    for old, new in zip(before, after, strict=True):
        assert {k: v for k, v in old.items() if k != "reject"} == (
            {k: v for k, v in new.items() if k != "reject"})
    assert (tmp_path / "skeletons.csv.pre-unaskable-t0").exists()


def test_a_row_already_rejected_keeps_its_own_reason(tmp_path):
    """A rejected row is out of the candidate set either way, so it is not re-judged."""
    path = _write(tmp_path / "skeletons.csv", ROWS)
    reject.apply_file(path, backup=False, stamp="t0")
    assert _rows(path)[3]["reject"] == "thin_property"


def test_a_dry_run_writes_nothing(tmp_path):
    path = _write(tmp_path / "skeletons.csv", ROWS)
    plan = reject.plan_file(path)
    assert plan.changed == 2 and plan.rows == 4
    assert dict(plan.reasons) == {"wikipedia_internal": 1, "eponymy": 1}
    assert [r["reject"] for r in _rows(path)] == ["", "", "", "thin_property"]
    assert not list(tmp_path.glob("*.pre-unaskable-*"))


def test_a_gzipped_skeleton_file_round_trips_as_gzip(tmp_path):
    """`_open_w` gzips into whatever name it is handed, so the temp file must carry the flag."""
    path = _write(tmp_path / "skeletons-3hop.csv.gz", ROWS, gz=True)
    reject.apply_file(path, backup=False, stamp="t0")
    assert path.read_bytes()[:2] == b"\x1f\x8b"
    assert [r["reject"] for r in _rows(path)][1] == "unaskable:P910:wikipedia_internal"


def test_every_skeleton_file_is_found_and_no_backup_is_mistaken_for_one(tmp_path):
    for name in ("skeletons.csv", "skeletons-3hop.csv.gz", "skeletons-4hop.csv.gz"):
        _write(tmp_path / name, ROWS, gz=name.endswith(".gz"))
    _write(tmp_path / "skeletons.csv.pre-unaskable-t0", ROWS)
    assert [p.name for p in reject.skeleton_files(tmp_path)] == [
        "skeletons.csv", "skeletons-3hop.csv.gz", "skeletons-4hop.csv.gz"]


def test_an_empty_directory_is_an_error_rather_than_a_silent_success(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["reject", "--dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        reject.main()


def test_the_sweep_prints_a_paste_ready_block_for_what_the_table_is_missing(capsys):
    prop = relgraph.Property(pid="P9001", label="category for the view of the item",
                             datatype="WikibaseItem", n_rows=8_598)
    reject.print_sweep({"P9001": ("wikipedia_internal", prop)})
    out = capsys.readouterr().out
    assert '"P9001": "wikipedia_internal",' in out and "8,598 rows" in out


def test_the_sweep_says_so_when_the_table_already_carries_everything(capsys):
    reject.print_sweep({})
    assert "no property outside UNASKABLE" in capsys.readouterr().out
