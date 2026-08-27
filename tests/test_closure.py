"""The measurement closure: level accounting, the plan it derives, and the shared rate limit."""

from __future__ import annotations

import csv
import time

from comptail.data import closure, measure, qlimit


def _m(relations: str, **kw) -> measure.Measurement:
    return measure.Measurement(relations=relations, **kw)


def _skeletons(path, rows):
    """A minimal skeleton file, only the columns `viable_rows` reads being load-bearing."""
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["relations", "n_hops", "reject"])
        w.writeheader()
        w.writerows(rows)
    return path


# --- level accounting ---------------------------------------------------------
def test_a_level_counts_only_candidates_whose_parent_clears_the_floor(tmp_path, monkeypatch):
    src = _skeletons(tmp_path / "skeletons-3hop.csv", [
        {"relations": "P1>P2>P3", "n_hops": 3, "reject": ""},
        {"relations": "P9>P8>P3", "n_hops": 3, "reject": ""},
        {"relations": "P1>P2>P4", "n_hops": 3, "reject": "thin_property"},
    ])
    rows = {("P1", "P2"): _m("P1>P2", pool=5_000), ("P9", "P8"): _m("P9>P8", pool=10),
            ("P1", "P2", "P3"): _m("P1>P2>P3", pool=2_000)}
    monkeypatch.setattr(closure, "level_source", lambda n: src)
    monkeypatch.setattr(closure, "level_floor", lambda n: 1_000)
    monkeypatch.setattr(measure, "load_all_measurements", lambda: rows)

    lv = closure.level_status(3, 1_000, rows)
    # P9>P8>P3's parent is under the floor and the third row is rejected, so one candidate is left.
    assert (lv.candidates, lv.measured, lv.at_floor, lv.todo) == (1, 1, 1, 0)
    assert lv.closed


def test_an_error_row_leaves_the_level_open_rather_than_counting_as_measured(tmp_path,
                                                                            monkeypatch):
    src = _skeletons(tmp_path / "skeletons.csv", [
        {"relations": "P1>P2", "n_hops": 2, "reject": ""},
        {"relations": "P1>P3", "n_hops": 2, "reject": ""},
    ])
    rows = {("P1", "P2"): _m("P1>P2", pool=5_000),
            ("P1", "P3"): _m("P1>P3", error="RuntimeError: WDQS returned 429 after 5 retries")}
    monkeypatch.setattr(closure, "level_source", lambda n: src)
    monkeypatch.setattr(measure, "load_all_measurements", lambda: rows)

    lv = closure.level_status(2, 1_000, rows)
    assert (lv.errors, lv.measured, lv.todo) == (1, 1, 0)
    assert not lv.closed


# --- the plan -----------------------------------------------------------------
def _level(n, **kw):
    kw.setdefault("source", f"skeletons-{n}hop.csv")
    kw.setdefault("floor", 1_000)
    return closure.LevelStatus(n_hops=n, **kw)


def test_the_plan_retries_a_level_before_measuring_it():
    steps = closure.plan(2, 1_000, levels=[
        _level(2, source="skeletons.csv", floor=0, candidates=100, measured=60, errors=10)])
    assert [(s.action, s.chains) for s in steps] == [("retry", 10), ("measure", 30)]


def test_a_level_enumerated_at_an_unrecorded_floor_is_re_enumerated_not_trusted():
    # The shipped skeletons-4hop file was built at 20,000 parents, so its 135,302 rows are a
    # subset of what a 1,000 closure needs and must not be read as this level's candidate set.
    steps = closure.plan(4, 1_000, levels=[
        _level(2, source="skeletons.csv", floor=0, candidates=19_277, measured=19_277,
               at_floor=3_840),
        _level(3, source="", floor=closure.UNKNOWN_FLOOR),
        _level(4, floor=closure.UNKNOWN_FLOOR, candidates=135_302, measured=9_000),
    ])
    actions = [(s.action, s.n_hops, s.projected) for s in steps]
    assert ("extend", 3, False) in actions
    assert ("extend", 4, False) in actions
    assert ("measure", 4, True) in actions
    # The projection runs off the level below, not off the stale file's own 135,302 rows.
    measure_4 = next(s for s in steps if s.action == "measure" and s.n_hops == 4)
    assert measure_4.chains != 135_302 - 9_000


def test_no_extend_is_planned_for_a_level_already_enumerated_at_or_below_the_floor():
    steps = closure.plan(3, 1_000, levels=[
        _level(2, source="skeletons.csv", floor=0, candidates=10, measured=10, at_floor=4),
        _level(3, floor=500, candidates=380, measured=380, at_floor=80),
    ])
    assert not steps


def test_wall_time_is_floored_by_the_rate_limit_shards_cannot_divide():
    step = closure.Step("measure", 3, 3_600, "cmd", seconds_each=36.0)
    # 36 endpoint-hours over 12 shards is 3h, but one chain start every 4s is 4h whatever the width.
    assert step.wall_hours(12, 0.0) == 3.0
    assert step.wall_hours(12, 4.0) == 4.0


# --- the shared allowance -----------------------------------------------------
def test_the_limiter_spaces_successive_acquires_by_the_interval(tmp_path):
    path = tmp_path / "ratelimit.txt"
    t0 = time.time()
    for _ in range(3):
        qlimit.acquire(0.05, path)
    # The reservation is stored to the millisecond, so three hops can round a hair under 2 x 0.05.
    assert time.time() - t0 >= 0.098


def test_a_zero_interval_is_no_limit_at_all(tmp_path):
    assert qlimit.acquire(0.0, tmp_path / "ratelimit.txt") == 0.0


def test_a_penalty_holds_off_the_next_acquire_for_every_process(tmp_path):
    path = tmp_path / "ratelimit.txt"
    qlimit.penalize(5.0, path)
    assert float(path.read_text()) - time.time() > 4.0


def test_a_pile_up_of_penalties_is_clamped_so_a_run_cannot_stall_outright(tmp_path):
    path = tmp_path / "ratelimit.txt"
    for _ in range(50):
        qlimit.penalize(30.0, path)
    assert float(path.read_text()) - time.time() <= qlimit.MAX_HOLDOFF_S + 1


def test_a_truncated_reservation_reads_as_no_reservation(tmp_path):
    path = tmp_path / "ratelimit.txt"
    path.write_text("not-a-float")
    assert qlimit.acquire(0.0, path) == 0.0


def test_the_next_level_is_priced_off_the_whole_candidate_set_not_the_measured_sample():
    # Hop 3 measured 8.7% of its candidates; pricing hop 4 off `at_floor` alone ignored the
    # 248,580 still unmeasured and understated the level by about 7x.
    steps = closure.plan(4, 1_000, levels=[
        _level(2, source="skeletons.csv", floor=0, candidates=19_277, measured=19_277,
               at_floor=3_223),
        _level(3, candidates=287_539, measured=25_019, errors=13_940, at_floor=5_472),
        _level(4, source="", floor=closure.UNKNOWN_FLOOR),
    ])
    measure_4 = next(s for s in steps if s.action == "measure" and s.n_hops == 4)
    # 5,472 + (13,940 + 248,580) x 0.219 ~= 63,000 parents, times the fan-out.
    assert measure_4.chains > 4_000_000
    assert measure_4.projected
