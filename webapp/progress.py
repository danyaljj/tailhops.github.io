"""The phase tables every long webapp job reports against, and the arithmetic that turns a job's
own counted work into a bar.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from comptail.data.progress import PhaseReporter as PhaseReporter

# Seconds per phase, from the numbers measured in `webapp/README.md`, used ONLY as the prior for a
# phase this job has not reached yet — everything already run is timed, and everything counted is
# counted.
# The four structural queries cost what the chain's own shape costs — a 2-hop measurement runs a
# median 15 s where an 8-hop one runs 503 s — so these constants are only the fallback for a depth
# nothing has ever been measured at; `typical_seconds` reads the real number off `measured*.csv`.
_STRUCTURE = (("pool", "counting the pool", 8.0, ""),
              ("answers", "counting distinct answers", 8.0, ""),
              ("bridges", "counting bridge concentration", 12.0, ""),
              ("collisions", "counting label collisions", 7.0, ""))

# The screen runs the four structural queries in its own order, then samples; each is named
# separately, since a bar that cannot see the boundary between them cannot move for all four.
_SCREEN = (("bridges", "counting bridge concentration", 12.0, ""),
           ("pool", "counting the pool", 8.0, ""),
           ("answers", "counting distinct answers", 8.0, ""),
           ("collisions", "counting label collisions", 7.0, ""),
           ("sample", "sampling chains across the pool", 66.0, "batches"),
           ("pageviews", "reading the pageview cache", 20.0, "chains"),
           ("gates", "projecting per-cell yield", 1.0, ""))

# A build is the one job whose length is set by the pool, so its pool-proportional phases are rates
# per 10k chain rows rather than flat seconds.
_BUILD = (("heads", "resolving the head population", 12.0, ""),
          ("enumerate", "enumerating the chain", 60.0, "chunks"),
          ("titles", "reading each node's article title", 20.0, "batches"),
          ("aliases", "reading each node's aliases", 15.0, "batches"),
          ("gold", "keeping the unambiguous gold", 8.0, "rows"),
          ("numbered_eponyms", "stripping numbered eponyms", 2.0, "items"),
          ("discoveries", "dropping discovered heads", 2.0, "items"),
          ("vacuous", "dropping identity hops", 3.0, "items"),
          ("eponyms", "dropping eponymous chains", 6.0, "items"),
          ("collisions", "dropping colliding questions", 6.0, "items"),
          ("write", "writing items.jsonl", 6.0, "items"),
          ("probe", "checking the pageview cache", 10.0, "titles"),
          ("pageviews", "building the popularity table", 25.0, "items"))

# Eight part files streamed, then one pass folding them into the prefix tree.
_WALKS = tuple((f"part-{i}", f"streaming part {i + 1} of 8", 5.0, "") for i in range(8)) + (
    ("fold", "folding the prefix tree", 14.0, ""),)

# Phases whose cost scales with the pool, keyed to the rate above being per 10k chain rows.
_SCALED = {"enumerate", "titles", "aliases", "gold", "eponyms", "collisions", "write", "probe",
           "pageviews"}
# Below this the flat constant IS the cost, since a small pool is dominated by the round trip.
_SCALE_FLOOR_ROWS = 10_000
# How far the measured pace may pull the estimate for a phase nobody has started, since one very
# fast or very slow step must not send the rest of the bar somewhere absurd.
_PACE_BOUNDS = (0.02, 20.0)
# The measured pace is shrunk towards the constants by a prior worth this many typical seconds, so
# one slow first step reprices the rest of the job gradually rather than all at once.
_PACE_PRIOR_S = 30.0
# Entries a NEIGHBOURING depth needs before its median is believed over the constants, a depth's
# own entries being evidence about that depth however few of them there are.
_DEPTH_PRIOR_N = 8
# How far through an opaque phase that has overrun its prior is assumed to be, since a phase with
# nothing to count must keep the ETA growing rather than pin the bar just short of done.
_OVERRUN_SHARE = 0.67


@dataclass(frozen=True)
class Phase:
    """One named step of a job, with the seconds it typically takes and what it counts."""

    key: str
    label: str
    seconds: float
    unit: str = ""


def _phases(rows: tuple[tuple[str, str, float, str], ...]) -> list[Phase]:
    return [Phase(k, lab, s, u) for k, lab, s, u in rows]


TABLES: dict[str, list[Phase]] = {
    "structure": _phases(_STRUCTURE),
    "screen": _phases(_SCREEN),
    "build": _phases(_BUILD),
    "walks": _phases(_WALKS),
}


def _flat_seconds(mode: str) -> float:
    """What a mode's constants alone say it costs, which is the prior a measured depth replaces."""
    return sum(p.seconds for p in TABLES.get(mode, [])) or 1.0


def typical_seconds(hops: int, corpus: Mapping[int, tuple[float, int]], own: float = 0.0) -> float:
    """How long a measure job on a chain this deep takes: its own last run where it has one, else
    the median at its depth, else the nearest measured depth shrunk towards the constants by how
    few entries stand behind it.
    """
    flat = _flat_seconds("structure")
    if own > 0:
        return own
    if not corpus:
        return flat
    if hops in corpus:
        return corpus[hops][0]
    # A depth nobody has measured is read off the nearest one that has, the deeper of two equally
    # near ones, since cost grows with depth and the constants do not.
    near = min(corpus, key=lambda h: (abs(h - hops), -h))
    median_s, entries = corpus[near]
    weight = entries / (entries + _DEPTH_PRIOR_N)
    return weight * median_s + (1.0 - weight) * flat


def phases_for(mode: str, rows: int = 0, seconds: float = 0.0) -> list[Phase]:
    """The phase table for a mode, a build's pool-proportional steps scaled by its measured rows and
    a measure's flat steps scaled to what a chain this deep actually costs.
    """
    table = TABLES.get(mode, [])
    if mode == "structure" and seconds > 0:
        # The four queries share one graph pattern, so depth moves the whole job and their relative
        # cost is left as measured.
        factor = seconds / _flat_seconds(mode)
        return [Phase(p.key, p.label, p.seconds * factor, p.unit) for p in table]
    if mode != "build" or rows <= _SCALE_FLOOR_ROWS:
        return table
    factor = rows / _SCALE_FLOOR_ROWS
    return [Phase(p.key, p.label, p.seconds * factor if p.key in _SCALED else p.seconds, p.unit)
            for p in table]


@dataclass
class Job:
    """What one running job has reported: when each phase started, and the units done inside it."""

    phases: list[Phase]
    started: float
    # Phase key -> the wall clock it was entered at, in the order they were entered.
    marks: list[tuple[str, float]]
    # Phase key -> (done, total), only for the phases that count something.
    units: dict[str, tuple[int, int]]
    # Phase key -> the denominator a phase cannot know itself, which for an enumeration is the
    # row count its own measurement already recorded.
    expected: dict[str, int] = field(default_factory=dict)
    # Phase key -> what that phase says it is counting, which overrides the table's default where
    # one phase counts different things on different paths.
    counting: dict[str, str] = field(default_factory=dict)
    # The furthest this job has ever reported, since re-pricing the work still ahead must never
    # walk a bar backwards.
    peak: float = 0.0

    def enter(self, name: str, now: float) -> None:
        """Record a phase starting, ignoring the repeat calls a counting phase makes."""
        if not self.marks or self.marks[-1][0] != name:
            self.marks.append((name, now))

    def count(self, name: str, done: int, total: int, unit: str = "") -> None:
        """Record the units one phase has finished, which is what makes its bar a count."""
        if unit:
            self.counting[name] = unit
        # A streamed count can overrun what was expected, so the bar holds at the total rather
        # than reporting more work done than there was.
        cap = total or self.expected.get(name, 0)
        if cap > 0:
            self.units[name] = (min(done, cap), cap)


def _fraction_done(phase: Phase, units: dict[str, tuple[int, int]]) -> float | None:
    """How far through a phase its own counter says it is, or None where it counts nothing."""
    done, total = units.get(phase.key, (0, 0))
    return done / total if total > 0 else None


def state(job: Job, now: float) -> dict:
    """What a running job reports: the phase it is in, how much of the work is done, and the
    seconds left at the pace THIS job has actually run at.
    """
    phases, marks = job.phases, job.marks
    current = marks[-1][0] if marks else ""
    index = next((i for i, p in enumerate(phases) if p.key == current), -1)
    started = {name: at for name, at in marks}
    # A phase that has been entered and left took exactly the time between the two marks; that is
    # the only number here nobody has to estimate.
    actual = [(name, nxt - at) for (name, at), (_, nxt) in zip(marks, marks[1:], strict=False)]
    prior = {p.key: max(p.seconds, 0.1) for p in phases}
    planned = sum(prior[p.key] for p in phases) or 1.0
    spent = sum(seconds for _, seconds in actual)
    # The pace of what has run rescales what has not, so a job on a cold endpoint stops promising
    # the warm-endpoint constants; the shrink is capped at half this job's own plan, or a job
    # whose whole plan is a few seconds could never report itself running slow.
    priors_run = sum(prior[k] for k, _ in actual if k in prior)
    pace_prior = min(_PACE_PRIOR_S, 0.5 * planned)
    raw_pace = (spent + pace_prior) / (priors_run + pace_prior)
    pace = min(max(raw_pace, _PACE_BOUNDS[0]), _PACE_BOUNDS[1])

    elapsed_here = now - started.get(current, job.started) if index >= 0 else 0.0
    within = _fraction_done(phases[index], job.units) if index >= 0 else None
    if index >= 0:
        # A counting phase extrapolates from its own measured rate; an opaque one that has run
        # past its prior knows only that it is not finished, so it is read as part done rather
        # than as nearly done.
        if within is not None and within > 0.02:
            est_current = max(elapsed_here / within, elapsed_here)
        else:
            est_current = max(prior[current] * pace, elapsed_here / _OVERRUN_SHARE)
    else:
        est_current = 0.0
    # A phase this job skipped never ran and costs nothing once it is behind; one still ahead is
    # priced at its prior, which is the whole error left in the estimate and it shrinks as the job
    # walks past it.
    ahead = sum(prior[p.key] * pace for p in phases[index + 1:])

    share = within if within is not None else min(elapsed_here / max(est_current, 0.1), 0.95)
    done_s = spent + est_current * share
    left_s = est_current * (1.0 - share) + ahead
    # The same bar read off the PLAN rather than the clock, which is what carries a job whose every
    # step beats its constant — there the timings are all near zero and share out nothing.
    by_plan = (priors_run + (prior[current] * share if index >= 0 else 0.0)) / planned
    fraction = min(max(done_s / max(done_s + left_s, 0.1), by_plan), 0.98)
    fraction = job.peak = max(fraction, job.peak)
    done, total = job.units.get(current, (0, 0))
    return {
        "phase": phases[index].label if index >= 0 else "queued",
        "phase_i": index + 1,
        "phases": len(phases),
        "fraction": round(fraction, 3),
        "eta_s": max(round(left_s), 1),
        # The units of the phase in flight, so the note under the bar can say 37/173 chunks.
        "done": done,
        "total": total,
        "unit": job.counting.get(current) or (phases[index].unit if index >= 0 else ""),
        # Whether anything above was TIMED rather than assumed, which is what lets the bar drop
        # the word "typical".
        "measured": bool(actual) or within is not None,
    }
