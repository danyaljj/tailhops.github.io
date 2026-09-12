"""The batch pool measurement: sharding, resume, and the merge across a run's part files."""

from __future__ import annotations

import csv

from comptail.data import measure


def _m(relations: str, **kw) -> measure.Measurement:
    return measure.Measurement(relations=relations, **kw)


def test_an_unaskable_chain_is_derived_from_its_relations_rather_than_stored(tmp_path):
    """A stored column would go stale the moment the list grows, which is this rule's premise."""
    assert _m("P50>P19").unaskable == ""
    assert _m("P50>P910").unaskable == "unaskable:P910:wikipedia_internal"
    assert "unaskable" not in measure.MEASURED_FIELDS
    # It survives a csv round trip because nothing about it is written to the csv.
    path = tmp_path / "measured.csv"
    measure.append_measurement(_m("P50>P910", pool=9_000), path)
    assert measure.load_measurements(path)[("P50", "P910")].unaskable


def test_appending_writes_one_header_and_reads_back(tmp_path):
    path = tmp_path / "measured.csv"
    measure.append_measurement(_m("P1>P2", pool=90, measured_at="2026-08-11T09:00:00"), path)
    measure.append_measurement(_m("P1>P3", error="RuntimeError: 429"), path)
    with path.open(newline="") as fh:
        assert sum(1 for row in csv.reader(fh)) == 3
    back = measure.load_measurements(path)
    assert back[("P1", "P2")].pool == 90
    assert back[("P1", "P3")].error == "RuntimeError: 429"


def test_a_real_measurement_beats_an_error_row_whichever_shard_wrote_it(tmp_path):
    measure.append_measurement(_m("P1>P2", pool=90, measured_at="2026-08-11T09:00:00"),
                               tmp_path / "measured.part-0.csv")
    # A later shard hit a 502 on the same chain, which must not erase the number already paid for.
    measure.append_measurement(_m("P1>P2", error="HTTPError: 502",
                                  measured_at="2026-08-11T11:00:00"),
                               tmp_path / "measured.part-1.csv")
    assert measure.load_all_measurements(tmp_path)[("P1", "P2")].pool == 90


def test_a_later_measurement_supersedes_an_earlier_one(tmp_path):
    measure.append_measurement(_m("P1>P2", pool=90, measured_at="2026-08-11T09:00:00"),
                               tmp_path / "measured.part-0.csv")
    measure.append_measurement(_m("P1>P2", pool=95, measured_at="2026-08-11T11:00:00"),
                               tmp_path / "measured.csv")
    assert measure.load_all_measurements(tmp_path)[("P1", "P2")].pool == 95


def test_shards_stride_the_ranking_and_partition_it(tmp_path):
    ranked = list(range(10))
    shards = [measure.shard_of(ranked, i, 3) for i in range(3)]
    # Striding rather than blocking, so every shard draws the same mix of big and small chains.
    assert shards[0] == [0, 3, 6, 9]
    assert sorted(sum(shards, [])) == ranked
    assert measure.shard_of(ranked, 0, 1) == ranked


def test_a_three_hop_chain_is_proposed_by_its_measured_parent_not_by_its_estimate(monkeypatch):
    measured = {("P1", "P2"): _m("P1>P2", pool=50_000),
                ("P3", "P4"): _m("P3>P4", pool=100),
                ("P5", "P6"): _m("P5>P6", pool=90_000, error="RuntimeError: 429")}
    monkeypatch.setattr(measure, "load_all_measurements", lambda *a, **k: measured)
    keep = measure.extends_measured(20_000)
    assert keep({"relations": "P1>P2>P9"}) is True
    # A thin parent bounds its extension from above, and an errored row is a gap, not a pool.
    assert keep({"relations": "P3>P4>P9"}) is False
    assert keep({"relations": "P5>P6>P9"}) is False
    assert keep({"relations": "P7>P8>P9"}) is False


def test_appending_a_wider_row_migrates_an_older_header_instead_of_misaligning(tmp_path):
    path = tmp_path / "measured.csv"
    # A file written before `partial` existed, i.e. exactly what is on disk today.
    legacy = [f for f in measure.MEASURED_FIELDS if f != "partial"]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=legacy)
        writer.writeheader()
        writer.writerow({"relations": "P1>P2", "pool": "90", "answers": "7",
                         "measured_at": "2026-08-11T09:00:00"})
    measure.append_measurement(_m("P1>P3", pool=5, partial=True,
                                  measured_at="2026-08-12T09:00:00"), path)
    with path.open(newline="") as fh:
        assert next(csv.reader(fh)) == list(measure.MEASURED_FIELDS)
    back = measure.load_measurements(path)
    # The pre-existing row keeps its values rather than sliding into the next column.
    assert back[("P1", "P2")].pool == 90
    assert back[("P1", "P2")].answers == 7
    assert back[("P1", "P2")].partial is False
    assert back[("P1", "P3")].partial is True


def test_a_partial_row_round_trips_as_a_bool_not_a_string(tmp_path):
    path = tmp_path / "measured.csv"
    measure.append_measurement(_m("P1>P2", pool=5, partial=True), path)
    assert measure.load_measurements(path)[("P1", "P2")].partial is True


def test_a_chain_under_the_floor_costs_one_query_instead_of_four(monkeypatch):
    calls: list[str] = []

    def _pool(spec, session=None):
        calls.append("pool")
        return 40, 12

    for name in ("bridge_concentration", "answer_concentration", "colliding_head_fraction"):
        monkeypatch.setattr(measure.screen, name,
                            lambda *a, _n=name, **k: calls.append(_n) or 0)
    monkeypatch.setattr(measure.screen, "pool_size", _pool)

    spec = type("S", (), {"relations": ("P1", "P2")})()
    m = measure.measure_chain(spec, min_pool=1000)
    assert calls == ["pool"]
    assert m.partial is True and m.pool == 12 and not m.error


def test_a_chain_over_the_floor_still_runs_every_query(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(measure.screen, "pool_size",
                        lambda *a, **k: calls.append("pool") or (40, 5000))
    monkeypatch.setattr(measure.screen, "bridge_concentration",
                        lambda *a, **k: calls.append("bridge") or (9, 8, 0.1))
    monkeypatch.setattr(measure.screen, "answer_concentration",
                        lambda *a, **k: calls.append("answers") or (700, 0.02, 9.0))
    monkeypatch.setattr(measure.screen, "colliding_head_fraction",
                        lambda *a, **k: calls.append("collide") or 0.01)

    spec = type("S", (), {"relations": ("P1", "P2")})()
    m = measure.measure_chain(spec, min_pool=1000, min_answers=500)
    assert calls == ["pool", "answers", "bridge", "collide"]
    assert m.partial is False and m.answers == 700


def test_a_chain_one_answer_carries_never_pays_for_the_collision_query(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(measure.screen, "pool_size",
                        lambda *a, **k: calls.append("pool") or (40, 500_000))
    monkeypatch.setattr(measure.screen, "answer_concentration",
                        lambda *a, **k: calls.append("answers") or (325, 0.38, 3.8))
    for name in ("bridge_concentration", "colliding_head_fraction"):
        monkeypatch.setattr(measure.screen, name,
                            lambda *a, _n=name, **k: calls.append(_n) or 0)

    spec = type("S", (), {"relations": ("P1", "P2")})()
    # 325 answers clears --min-answers, so only the top-1 share can catch this one.
    m = measure.measure_chain(spec, min_pool=1000, min_answers=100, min_top1=0.15)
    assert calls == ["pool", "answers"]
    assert m.partial is True and m.top1_answer_share == 0.38


def test_a_backfill_fills_the_missing_column_and_carries_the_rest_forward(monkeypatch):
    """A new gate must cost one query, not a re-measurement of the four already paid for."""
    calls: list[str] = []
    monkeypatch.setattr(measure.screen, "answer_concentration",
                        lambda *a, **k: calls.append("answers") or (700, 0.02, 9.0))
    for name in ("pool_size", "bridge_concentration", "colliding_head_fraction"):
        monkeypatch.setattr(measure.screen, name,
                            lambda *a, _n=name, **k: calls.append(_n) or 0)

    old = _m("P1>P2", heads=40, pool=5000, rows=9, bridges=8, top5_bridge_share=0.1,
             colliding_head_frac=0.01, seconds=12.0, measured_at="2026-08-11T09:00:00")
    assert measure.needs_backfill(old) is True
    new = measure.backfill_chain(type("S", (), {"relations": ("P1", "P2")})(), old)

    assert calls == ["answers"]
    assert (new.pool, new.bridges, new.top5_bridge_share) == (5000, 8, 0.1)
    assert (new.answers, new.top1_answer_share, new.answer_entropy) == (700, 0.02, 9.0)
    assert new.seconds >= old.seconds and new.measured_at != old.measured_at
    assert measure.needs_backfill(new) is False


def test_a_chain_with_a_collapsed_answer_axis_never_pays_for_the_group_by(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(measure.screen, "pool_size",
                        lambda *a, **k: calls.append("pool") or (40, 500_000))
    monkeypatch.setattr(measure.screen, "answer_concentration",
                        lambda *a, **k: calls.append("answers") or (2, 0.9, 0.6))
    for name in ("bridge_concentration", "colliding_head_fraction"):
        monkeypatch.setattr(measure.screen, name,
                            lambda *a, _n=name, **k: calls.append(_n) or 0)

    spec = type("S", (), {"relations": ("P1", "P2")})()
    m = measure.measure_chain(spec, min_pool=1000, min_answers=500)
    # A huge pool with two answers is the deep-chain failure mode, and it costs two queries.
    assert calls == ["pool", "answers"]
    assert m.partial is True and m.pool == 500_000 and m.answers == 2


def test_the_typical_cost_of_a_measure_is_folded_by_chain_length():
    """A measure job's length is set by its depth, so the corpus is medianed per chain length."""
    rows = [_m("P1>P2", seconds=10.0), _m("P1>P3", seconds=20.0), _m("P1>P4", seconds=30.0),
            _m("P1>P2>P3", seconds=500.0)]
    assert measure.seconds_by_hops(rows) == {2: (20.0, 3), 3: (500.0, 1)}


def test_a_partial_or_errored_row_never_times_the_job_the_webapp_runs():
    """Both ran fewer than the four structural queries, so neither is evidence about a full one."""
    rows = [_m("P1>P2", seconds=10.0), _m("P1>P3", seconds=0.2, partial=True),
            _m("P1>P4", seconds=0.1, error="HTTPError: 502"), _m("P1>P5", seconds=0.0)]
    assert measure.seconds_by_hops(rows) == {2: (10.0, 1)}
