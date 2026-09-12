"""The webapp's bar is a count of real work, so these pin the arithmetic that turns a job's own
reported units into a fraction and an ETA.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

# `webapp/` is a directory beside the package rather than part of it, so the module is loaded by
# path instead of imported.
_SPEC = importlib.util.spec_from_file_location(
    "webapp_progress", Path(__file__).resolve().parents[1] / "webapp" / "progress.py")
assert _SPEC and _SPEC.loader
progress = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = progress
_SPEC.loader.exec_module(progress)


def _job(mode: str = "build", rows: int = 0, started: float = 0.0) -> object:
    return progress.Job(phases=progress.phases_for(mode, rows), started=started, marks=[],
                        units={})


def test_queued_job_reports_nothing_done() -> None:
    """A job waiting on the worker has entered no phase, so its bar is empty rather than
    creeping.
    """
    st = progress.state(_job(), now=0.0)
    assert st["phase"] == "queued"
    assert st["fraction"] == 0.0
    assert st["measured"] is False


def test_counted_phase_moves_with_its_units_not_the_clock() -> None:
    """The whole point: a phase reporting 50 of 200 chunks reads half done however long it took."""
    job = _job()
    job.enter("enumerate", 0.0)
    job.count("enumerate", 50, 200)
    slow = progress.state(job, now=4_000.0)
    fast = progress.state(job, now=40.0)
    # The phase is half done in both, so its own share is identical and only the ETA differs.
    assert slow["done"], slow["total"] == (50, 200)
    assert slow["unit"] == "chunks"
    assert slow["eta_s"] > fast["eta_s"]
    assert slow["measured"] is True


def test_eta_extrapolates_from_the_measured_rate() -> None:
    """A quarter of a phase in 100 s means ~300 s left of it, whatever the constants say."""
    job = _job()
    job.enter("enumerate", 0.0)
    job.count("enumerate", 25, 100)
    st = progress.state(job, now=100.0)
    # 300 s left of this phase, plus the priors for everything after it.
    assert st["eta_s"] >= 300


def test_an_opaque_phase_is_bounded_below_by_its_own_elapsed_time() -> None:
    """A single unbounded query counts nothing, so the bar must not promise a finish it has already
    run past.
    """
    job = _job()
    job.enter("enumerate", 0.0)
    st = progress.state(job, now=10_000.0)
    assert st["total"] == 0
    assert st["eta_s"] >= 1
    assert st["fraction"] < 0.98


def test_fraction_never_goes_backwards_across_a_phase_boundary() -> None:
    """Finishing a phase must not shrink the bar, or a job looks like it lost work."""
    job = _job()
    job.enter("enumerate", 0.0)
    job.count("enumerate", 200, 200)
    before = progress.state(job, now=100.0)["fraction"]
    job.enter("gold", 100.0)
    after = progress.state(job, now=100.0)["fraction"]
    assert after >= before


def test_a_skipped_phase_costs_nothing_once_it_is_behind() -> None:
    """A build with no numbered-eponym screen never enters it, so it must not hold the bar back."""
    job = _job()
    job.enter("gold", 0.0)
    job.enter("write", 10.0)
    st = progress.state(job, now=11.0)
    assert st["phase_i"] == [p.key for p in job.phases].index("write") + 1


def test_repeated_entry_is_one_mark() -> None:
    """A counting phase calls the reporter hundreds of times and must still be one timed step."""
    job = _job()
    for done in range(0, 300, 100):
        job.enter("enumerate", 0.0)
        job.count("enumerate", done, 300)
    assert len(job.marks) == 1


def test_units_are_clamped_to_their_total() -> None:
    """A miscounted phase must never report more done than there is."""
    job = _job()
    job.enter("enumerate", 0.0)
    job.count("enumerate", 500, 200)
    st = progress.state(job, now=10.0)
    assert (st["done"], st["total"]) == (200, 200)
    assert st["fraction"] <= 0.98


def test_a_measured_pace_rescales_the_phases_still_ahead() -> None:
    """A job running slower than the constants must say so about the steps it has not reached."""
    quick, slow = _job(), _job()
    for job, spent in ((quick, 1.0), (slow, 100.0)):
        job.enter("gold", 0.0)
        job.enter("write", spent)
    assert progress.state(slow, now=100.0)["eta_s"] > progress.state(quick, now=1.0)["eta_s"]


@pytest.mark.parametrize("mode", ["structure", "screen", "build", "walks"])
def test_every_phase_table_has_unique_keys(mode: str) -> None:
    """A repeated key would make one phase's timing overwrite another's."""
    keys = [p.key for p in progress.phases_for(mode)]
    assert len(keys) == len(set(keys))


def test_a_build_scales_its_pool_sized_phases_only() -> None:
    """The flat phases are round trips and must not grow with the pool."""
    small = {p.key: p.seconds for p in progress.phases_for("build", 1_000)}
    big = {p.key: p.seconds for p in progress.phases_for("build", 100_000)}
    assert big["enumerate"] > small["enumerate"]
    assert big["heads"] == small["heads"]


def test_a_streamed_count_uses_the_denominator_the_job_was_told_to_expect() -> None:
    """One enumeration query never says how many rows are coming; the chain's own measurement
    does.
    """
    job = progress.Job(phases=progress.phases_for("build", 50_000), started=0.0, marks=[],
                       units={}, expected={"enumerate": 50_000})
    job.enter("enumerate", 0.0)
    job.count("enumerate", 12_500, 0, "rows")
    st = progress.state(job, now=60.0)
    assert (st["done"], st["total"], st["unit"]) == (12_500, 50_000, "rows")
    # A quarter of the rows in 60 s is ~180 s left of this phase alone.
    assert st["eta_s"] >= 180


def test_a_count_that_overruns_the_expectation_holds_at_the_total() -> None:
    """A measured row count is a real number but not a promise, so an overrun must not read as
    more work done than there was.
    """
    job = progress.Job(phases=progress.phases_for("build"), started=0.0, marks=[], units={},
                       expected={"enumerate": 1_000})
    job.enter("enumerate", 0.0)
    job.count("enumerate", 4_000, 0, "rows")
    st = progress.state(job, now=10.0)
    assert (st["done"], st["total"]) == (1_000, 1_000)


def test_the_phase_names_what_it_counts_over_the_table_default() -> None:
    """One phase counts head batches on the staged path and rows on the shallow one."""
    job = _job()
    job.enter("enumerate", 0.0)
    job.count("enumerate", 3, 10, "head batches")
    assert progress.state(job, now=5.0)["unit"] == "head batches"


def test_an_unexpected_count_without_a_denominator_is_simply_not_counted() -> None:
    """A chain nobody has measured has no expected row count, so its enumeration falls back to the
    constants rather than dividing by zero.
    """
    job = _job()
    job.enter("enumerate", 0.0)
    job.count("enumerate", 900, 0, "rows")
    st = progress.state(job, now=5.0)
    assert (st["done"], st["total"]) == (0, 0)
    assert st["fraction"] >= 0.0


# A stand-in for what `measured*.csv` folds to: median seconds and entries per chain length.
_CORPUS = {2: (15.0, 19_278), 3: (4.9, 287_344), 4: (18.5, 24_411), 8: (502.9, 15)}


def test_a_deep_measure_is_priced_by_deep_chains_rather_than_by_the_constants() -> None:
    """The whole fix: an 8-hop measurement runs a median 503 s where the flat table says 35."""
    assert progress.typical_seconds(8, _CORPUS) == 502.9
    assert progress.typical_seconds(3, _CORPUS) == 4.9


def test_a_chain_already_measured_is_priced_by_its_own_last_run() -> None:
    """Its own wall clock beats every median, the endpoint and the chain both being the same."""
    assert progress.typical_seconds(3, _CORPUS, own=240.0) == 240.0


def test_an_unmeasured_depth_reads_off_the_nearest_one_that_was_measured() -> None:
    """Cost grows with depth, so a 7-hop chain is priced against 8 hops and not against 4."""
    seven = progress.typical_seconds(7, _CORPUS)
    assert 35.0 < seven < 502.9
    # Shrunk towards the constants only by how few entries stand behind the neighbour.
    assert seven == pytest.approx(502.9 * 15 / 23 + 35.0 * 8 / 23)


def test_an_empty_corpus_falls_back_to_the_constants() -> None:
    """A fresh clone has measured nothing, and the bar must still draw."""
    flat = sum(p.seconds for p in progress.phases_for("structure"))
    assert progress.typical_seconds(4, {}) == flat


def test_scaling_a_measure_keeps_the_phases_in_their_measured_proportion() -> None:
    """Depth moves all four queries at once, since they share one graph pattern."""
    flat = progress.phases_for("structure")
    deep = progress.phases_for("structure", seconds=350.0)
    assert sum(p.seconds for p in deep) == pytest.approx(350.0)
    assert ([p.seconds / flat[0].seconds for p in flat]
            == [p.seconds / deep[0].seconds for p in deep])


def test_a_deep_measure_quotes_minutes_before_it_has_timed_anything() -> None:
    """A bar that promised 35 s on a chain that takes eight minutes is the bug being fixed."""
    deep = progress.Job(phases=progress.phases_for("structure", seconds=502.9), started=0.0,
                        marks=[], units={})
    deep.enter("pool", 0.0)
    st = progress.state(deep, now=5.0)
    assert st["eta_s"] > 300
    assert st["fraction"] < 0.1


def test_an_overrunning_opaque_phase_keeps_the_eta_growing() -> None:
    """A query with nothing to count must not pin the bar just short of done and stop moving."""
    job = _job("structure")
    job.enter("pool", 0.0)
    early, late = progress.state(job, now=30.0), progress.state(job, now=300.0)
    assert late["eta_s"] > early["eta_s"]
    assert late["fraction"] < 0.9


def test_a_job_whose_whole_plan_is_seconds_can_still_report_itself_running_slow() -> None:
    """The pace shrink is worth half this job's own plan, not a flat 30 s nothing could outweigh."""
    job = progress.Job(phases=progress.phases_for("structure", seconds=5.0), started=0.0,
                       marks=[], units={})
    job.enter("pool", 0.0)
    job.enter("answers", 60.0)
    # One phase priced at ~1 s took 60, so the three still ahead cannot still be quoted at ~4 s.
    assert progress.state(job, now=60.0)["eta_s"] > 20
