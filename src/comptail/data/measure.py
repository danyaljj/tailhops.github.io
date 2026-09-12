"""The real pool for every viable chain skeleton, measured in bulk against QLever and resumable, so
a candidate is ranked by a count instead of by an estimate that runs 3.6x-75x low.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime
from pathlib import Path
from statistics import median

import requests

from comptail.data import qlimit, relgraph, screen
from comptail.data.chains import ChainSpec
from comptail.data.progress import PhaseReporter, noop
from comptail.data.relgraph import Property, Skeleton
from comptail.data.screen import (
    MAX_COLLIDING_HEAD_FRAC,
    MAX_TOP1_ANSWER_SHARE,
    MAX_TOP5_BRIDGE_SHARE,
)

# Chains measured against the endpoint, which is the file the webapp ranks candidates by.
MEASURED_CSV = relgraph.RELGRAPH_DIR / "measured.csv"
# A shard writes its own part file, since concurrent appends to one csv are not safe on a shared FS.
PART_GLOB = "measured*.csv"


@dataclass(frozen=True)
class Measurement:
    """What the endpoint says is actually left after the chain, for one skeleton with no head
    screen on it.
    """

    relations: str
    heads: int = 0
    pool: int = 0
    rows: int = 0
    bridges: int = 0
    answers: int = 0
    top5_bridge_share: float = float("nan")
    colliding_head_frac: float = float("nan")
    top1_answer_share: float = float("nan")
    answer_entropy: float = float("nan")
    seconds: float = 0.0
    measured_at: str = ""
    error: str = ""
    # Whether only the pool query ran, the diversity queries being short-circuited by `--min-pool`.
    partial: bool = False

    @property
    def unaskable(self) -> str:
        """Why no English question can be asked about this chain, DERIVED rather than stored so a
        growing list cannot leave a column on disk disagreeing with the code.
        """
        return relgraph.unaskable(self.relations.split(">"))

    @property
    def flags(self) -> list[str]:
        """The screener gates this measurement alone can decide, i.e. every one but popularity."""
        out = []
        if not (self.top5_bridge_share <= MAX_TOP5_BRIDGE_SHARE):
            out.append("bridge_concentration")
        # A plain `>` like `head_collisions` below, not the gate's `not (x <= t)`: a row written
        # before the column existed cannot decide this gate, and must not claim to.
        if self.top1_answer_share > MAX_TOP1_ANSWER_SHARE:
            out.append("answer_concentration")
        if self.colliding_head_frac > MAX_COLLIDING_HEAD_FRAC:
            out.append("head_collisions")
        return out


MEASURED_FIELDS = tuple(f.name for f in fields(Measurement))


def measure_chain(spec: ChainSpec, session: requests.Session | None = None, *,
                  min_pool: int = 0, min_answers: int = 0, min_top1: float = 0.0,
                  on_phase: PhaseReporter | None = None) -> Measurement:
    """Run the screener's structural queries against QLever, the later ones skipped when a floor
    already rules the chain out.
    """
    # A named step for whoever is drawing a progress bar; every CLI path leaves it None.
    phase = on_phase or noop
    start = time.time()
    stamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    relations = ">".join(spec.relations)

    def _partial(heads: int, pool: int, answers: int = 0, top1: float = float("nan"),
                 entropy: float = float("nan")) -> Measurement:
        return Measurement(relations=relations, heads=heads, pool=pool, answers=answers,
                           top1_answer_share=top1, answer_entropy=entropy,
                           seconds=time.time() - start, measured_at=stamp, partial=True)

    try:
        # The two cheap counts go first, so a chain failing a floor never pays for the GROUP BY
        # that `bridge_concentration` is.
        phase("pool")
        heads, pool = screen.pool_size(spec, session)
        if min_pool and pool < min_pool:
            return _partial(heads=heads, pool=pool)
        phase("answers")
        answers, top1, entropy = screen.answer_concentration(spec, session)
        if min_answers and answers < min_answers:
            return _partial(heads=heads, pool=pool, answers=answers, top1=top1, entropy=entropy)
        # A pool one answer carries is a guessing floor, so it never pays for the last two either.
        if min_top1 and top1 >= min_top1:
            return _partial(heads=heads, pool=pool, answers=answers, top1=top1, entropy=entropy)
        phase("bridges")
        rows, bridges, top5 = screen.bridge_concentration(spec, session)
        phase("collisions")
        colliding = screen.colliding_head_fraction(spec, heads, session)
    except Exception as exc:  # noqa: BLE001 — an endpoint failure is a recorded row, not an abort
        return Measurement(relations=relations, seconds=time.time() - start, measured_at=stamp,
                           error=f"{type(exc).__name__}: {exc}"[:200])
    return Measurement(
        relations=relations, heads=heads, pool=pool, rows=rows, bridges=bridges, answers=answers,
        top5_bridge_share=top5, colliding_head_frac=colliding, top1_answer_share=top1,
        answer_entropy=entropy, seconds=time.time() - start, measured_at=stamp,
    )


def backfill_chain(spec: ChainSpec, old: Measurement,
                   session: requests.Session | None = None) -> Measurement:
    """Fill only the columns a measured row is missing, carrying the rest forward, so a new gate
    costs one query rather than a whole re-measurement.
    """
    start = time.time()
    stamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    try:
        answers, top1, entropy = screen.answer_concentration(spec, session)
    except Exception as exc:  # noqa: BLE001 — an endpoint failure is a recorded row, not an abort
        return Measurement(relations=old.relations, seconds=time.time() - start,
                           measured_at=stamp, error=f"{type(exc).__name__}: {exc}"[:200])
    return replace(old, answers=answers, top1_answer_share=top1, answer_entropy=entropy,
                   seconds=old.seconds + (time.time() - start), measured_at=stamp)


def needs_backfill(m: Measurement) -> bool:
    """Whether a measured row predates the answer-concentration columns and can be topped up."""
    return not m.error and not m.partial and math.isnan(m.answer_entropy)


def backfill_specs(rows: dict[tuple[str, ...], Measurement], props: dict[str, Property],
                   terms: relgraph.ChainTerms, *, min_pool: int = 0, n_hops: int = 0,
                   shard: int = 0, of: int = 1) -> list[ChainSpec]:
    """Specs for the MEASURED rows missing a column, rebuilt from their relation ids rather than
    from a skeleton file, since a level's rows may come from an `extend` pass that file never held.
    """
    # The stride comes BEFORE the done-check, or a shard that starts late sees a shorter list and
    # partitions a different one — see "Conventions & gotchas".
    eligible = [(pids, m) for pids, m in sorted(rows.items(), key=lambda kv: -kv[1].pool)
                if (not n_hops or len(pids) == n_hops) and m.pool >= min_pool and not m.unaskable]
    specs = []
    for pids, m in (eligible[shard::of] if of > 1 else eligible):
        if not needs_backfill(m):
            continue
        try:
            specs.append(spec_for_relations(pids, props, terms))
        except (ValueError, KeyError) as exc:
            print(f"[measure] skipping {m.relations}: {type(exc).__name__}: {exc}", file=sys.stderr)
    return specs


# --- persistence, appended per chain so a walltime kill keeps what was paid for ------------
def _coerce(name: str, raw: str) -> object:
    """One csv cell back to its field type, an empty numeric reading as unmeasured."""
    kind = Measurement.__annotations__[name]
    if kind == "int":
        return int(raw or 0)
    if kind == "float":
        return float(raw) if raw else float("nan")
    if kind == "bool":
        return raw == "True"
    return raw


def load_measurements(path: Path = MEASURED_CSV) -> dict[tuple[str, ...], Measurement]:
    """Every chain measured into one file, so a rerun keeps what the endpoint already paid for."""
    if not path.exists():
        return {}
    out: dict[tuple[str, ...], Measurement] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            m = Measurement(**{k: _coerce(k, row.get(k, ""))  # type: ignore[arg-type]
                               for k in MEASURED_FIELDS})
            key = tuple(m.relations.split(">"))
            if _supersedes(m, out.get(key)):
                out[key] = m
    return out


def _supersedes(new: Measurement, old: Measurement | None) -> bool:
    """Whether a row replaces one already loaded, a real measurement always beating an error."""
    if old is None:
        return True
    if bool(old.error) != bool(new.error):
        return not new.error
    return new.measured_at >= old.measured_at


def load_all_measurements(
    directory: Path = relgraph.RELGRAPH_DIR,
) -> dict[tuple[str, ...], Measurement]:
    """Every measurement on disk, a sharded batch run's part files included, as one view."""
    out: dict[tuple[str, ...], Measurement] = {}
    for path in sorted(directory.glob(PART_GLOB)):
        for key, m in load_measurements(path).items():
            if _supersedes(m, out.get(key)):
                out[key] = m
    return out


def seconds_by_hops(rows: Iterable[Measurement]) -> dict[int, tuple[float, int]]:
    """The median wall seconds a full measurement took at each chain length, with how many entries
    stand behind each, since what this job costs is set by the chain's depth and not by a constant.
    """
    by: dict[int, list[float]] = {}
    for m in rows:
        # A partial ran fewer than four queries and an errored one gave up, so neither times the
        # job the webapp actually runs.
        if m.error or m.partial or m.seconds <= 0:
            continue
        by.setdefault(len(m.relations.split(">")), []).append(m.seconds)
    return {hops: (median(v), len(v)) for hops, v in by.items()}


def _migrate_header(path: Path) -> None:
    """Rewrite a file written before a column was added, so an append cannot misalign its rows."""
    with path.open(encoding="utf-8", newline="") as fh:
        header = next(csv.reader(fh), [])
    if header == list(MEASURED_FIELDS):
        return
    # Rewriting collapses a chain's superseded rows onto the winning one, which is all any reader
    # ever saw.
    save_measurements(load_measurements(path), path)


def append_measurement(m: Measurement, path: Path = MEASURED_CSV) -> None:
    """Append one finished chain and flush, so a kill loses at most the in-flight one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    if not new:
        _migrate_header(path)
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MEASURED_FIELDS))
        if new:
            writer.writeheader()
        writer.writerow(asdict(m))
        fh.flush()


def save_measurements(rows: dict[tuple[str, ...], Measurement],
                      path: Path = MEASURED_CSV) -> None:
    """Rewrite a whole measurement file, which a batch run never does — it appends instead."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MEASURED_FIELDS))
        writer.writeheader()
        writer.writerows(asdict(m) for m in rows.values())


# --- the batch pass over the cross product ------------------------------------
def structural_spec(skel: Skeleton, props: dict[str, Property]) -> ChainSpec:
    """The bare skeleton as a measurable spec, built offline because only `where_lines` is read."""
    return relgraph.spec_from_skeleton(skel, props, {})


def spec_for_relations(pids: Sequence[str], props: dict[str, Property],
                       terms: relgraph.ChainTerms) -> ChainSpec:
    """A measurable spec for one chain named by its relation ids, so re-measuring an errored row
    needs no skeleton file.
    """
    return structural_spec(relgraph.estimate_chain(terms, list(pids)), props)


def extends_measured(min_pool: int, n_prefix: int = 2) -> Callable[[dict], bool]:
    """Keep only a skeleton whose first `n_prefix` relations are a chain MEASURED at `min_pool`
    items or more, so a longer chain is proposed by a real count rather than by `est_pool`.
    """
    pools = {key: m.pool for key, m in load_all_measurements().items() if not m.error}
    print(f"[measure] {sum(1 for k, p in pools.items() if len(k) == n_prefix and p >= min_pool):,} "
          f"measured {n_prefix}-hop chains at >= {min_pool:,} items",
          file=sys.stderr, flush=True)
    return lambda row: pools.get(tuple(row["relations"].split(">")[:n_prefix]), 0) >= min_pool


def specs_to_measure(
    path: Path, props: dict[str, Property], *, n_hops: int = 0, top: int = 0, skip: int = 0,
    keep: Callable[[dict], bool] | None = None, cover: int = 0,
) -> list[ChainSpec]:
    """Viable skeletons in ranked order as specs, a skeleton whose spec will not build dropped."""
    specs = []
    want = cover * relgraph.cover_pool_per_pick() if cover else top
    ranked = relgraph.top_skeletons(path, want, n_hops, skip, keep)
    for row in (relgraph.cover_rows(ranked, cover) if cover else ranked):
        try:
            specs.append(structural_spec(relgraph.skeleton_from_row(row), props))
        except (ValueError, KeyError) as exc:  # a generated template is provisional, so it can fail
            print(f"[measure] skipping {row['relations']}: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
    return specs


def shard_of(specs: list[ChainSpec], shard: int, of: int) -> list[ChainSpec]:
    """One worker's stride through the ranking, so every shard draws the same mix of big and
    small.
    """
    return specs[shard::of] if of > 1 else specs


_LOCAL = threading.local()


@dataclass(frozen=True)
class Floors:
    """The thresholds past which a chain stops paying for the queries after the one that failed."""

    pool: int = 0
    answers: int = 0
    top1: float = 0.0


def _measure(spec: ChainSpec, old: Measurement | None = None,
             floors: Floors | None = None) -> Measurement:
    """One chain on a worker thread, each thread keeping its own connection to the endpoint."""
    if not hasattr(_LOCAL, "session"):
        _LOCAL.session = requests.Session()
    f = floors or Floors()
    qlimit.acquire()
    m = (backfill_chain(spec, old, _LOCAL.session) if old is not None else
         measure_chain(spec, _LOCAL.session, min_pool=f.pool, min_answers=f.answers,
                       min_top1=f.top1))
    # A 429 is the shared per-IP allowance running dry, so it backs the whole fleet off at once.
    if "429" in m.error:
        qlimit.penalize()
    return m


def _eta(done: int, total: int, elapsed: float) -> str:
    """Remaining wall time at the rate achieved so far, as `1h23m`."""
    if not done or done >= total:
        return "—"
    left = elapsed / done * (total - done)
    return f"{int(left // 3600)}h{int(left % 3600 // 60):02d}m"


def measure_specs(
    specs: list[ChainSpec], out: Path, *, workers: int = 1, max_seconds: float = 0.0,
    olds: dict[tuple[str, ...], Measurement] | None = None, floors: Floors | None = None,
) -> list[Measurement]:
    """Measure every spec, appending each as it lands so the run is resumable at any point."""
    start = time.time()
    done: list[Measurement] = []
    seen = olds or {}
    with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
        futures = [pool.submit(_measure, spec, seen.get(tuple(spec.relations)), floors)
                   for spec in specs]
        for fut in as_completed(futures):
            m = fut.result()
            # Only this thread writes, so the append needs no lock.
            append_measurement(m, out)
            done.append(m)
            elapsed = time.time() - start
            note = m.error or f"pool={m.pool:,} bridges={m.bridges:,}"
            print(f"[measure] ({len(done):,}/{len(specs):,}) {m.relations} {note} "
                  f"{m.seconds:.0f}s · eta {_eta(len(done), len(specs), elapsed)}",
                  file=sys.stderr, flush=True)
            if max_seconds and elapsed > max_seconds:
                print(f"[measure] stopping at --max-seconds with {len(specs) - len(done):,} left",
                      file=sys.stderr, flush=True)
                for pending in futures:
                    pending.cancel()
                break
    return done


def print_table(rows: list[Measurement], limit: int = 20) -> None:
    """The biggest pools this run measured, which is the ordering the webapp now sorts by."""
    head = f"{'relations':<28} {'pool':>10} {'bridges':>9} {'answers':>9} {'top5':>7}  flags"
    print(head)
    print("-" * len(head))
    for m in sorted((r for r in rows if not r.error), key=lambda r: -r.pool)[:limit]:
        print(f"{m.relations:<28} {m.pool:>10,} {m.bridges:>9,} {m.answers:>9,} "
              f"{m.top5_bridge_share:>7.1%}  {','.join(m.flags)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skeletons", type=Path, default=None,
                    help="skeleton file to rank, defaulting to whichever relgraph filed this "
                         "chain length in")
    ap.add_argument("--hops", type=int, default=2,
                    help="chain length to measure, 0 for every length in the file")
    ap.add_argument("--top", type=int, default=0,
                    help="how many of the ranked skeletons to take, 0 (the default) for all of "
                         "them")
    ap.add_argument("--skip", type=int, default=0, help="ranks to pass over first")
    ap.add_argument("--cover", type=int, default=0, metavar="N",
                    help="take N skeletons SPANNING the candidate space instead of --top of its "
                         "highest-scoring corner")
    ap.add_argument("--extends-measured", type=int, default=0, metavar="POOL",
                    help="keep only skeletons extending a chain measured at POOL items or more")
    ap.add_argument("--prefix-hops", type=int, default=2,
                    help="chain length the --extends-measured pool is read at")
    ap.add_argument("--shard", type=int, default=0, help="this worker's index in a job array")
    ap.add_argument("--of", type=int, default=1, help="how many workers the ranking is split over")
    ap.add_argument("--workers", type=int, default=1,
                    help="concurrent queries per process, kept at 1 because QLever has been seen "
                         "to 502 behind a heavy scan")
    ap.add_argument("--out", type=Path, default=None,
                    help="csv to append to, defaulting to a per-shard part file when sharded")
    ap.add_argument("--max-seconds", type=float, default=0.0,
                    help="stop cleanly after this long, 0 for no bound")
    ap.add_argument("--retry-errors", action="store_true",
                    help="re-measure chains whose row records an endpoint failure")
    ap.add_argument("--backfill", action="store_true",
                    help="fill only the columns an already-measured row is missing, which costs "
                         "one query instead of a whole re-measurement")
    ap.add_argument("--min-pool", type=int, default=0,
                    help="stop a chain after the pool query when it measures under POOL items, "
                         "and the set --backfill tops up")
    ap.add_argument("--min-answers", type=int, default=0,
                    help="stop a chain whose answer axis takes fewer than this many values")
    ap.add_argument("--min-top1", type=float, default=0.0,
                    help="stop a chain whose single most common answer carries at least this "
                         "share of it, 0 for no bound")
    ap.add_argument("--fresh", action="store_true", help="discard this shard's part file first")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be measured and exit without querying")
    args = ap.parse_args()

    out = args.out or (MEASURED_CSV if args.of <= 1
                       else relgraph.RELGRAPH_DIR / f"measured.part-{args.shard}.csv")
    if args.fresh:
        out.unlink(missing_ok=True)

    props = relgraph.load_properties()
    # Every part file counts as done, so re-sharding a run does not re-measure another shard's work.
    already = load_all_measurements()
    olds: dict[tuple[str, ...], Measurement] | None = None
    if args.backfill:
        # Driven by what is MEASURED, not by a skeleton file, since a level's rows may come from an
        # `extend` pass that `skeleton_path_for` does not resolve to — see "Conventions & gotchas".
        source = "measured*.csv"
        todo = backfill_specs(already, props, relgraph.load_terms(), min_pool=args.min_pool,
                              n_hops=args.hops, shard=args.shard, of=args.of)
        olds = already
        note = f"{len(todo):,} measured row(s) missing a column"
    else:
        path = args.skeletons or relgraph.skeleton_path_for(args.hops)
        if not path.exists():
            sys.exit(f"no skeleton file at {path}; run `python -m comptail.data.relgraph extend "
                     f"--prefix-hops {args.hops - 1} --gzip` first")
        source = path.name
        keep = (extends_measured(args.extends_measured, args.prefix_hops)
                if args.extends_measured else None)
        specs = shard_of(
            specs_to_measure(path, props, n_hops=args.hops, top=args.top, skip=args.skip,
                             keep=keep, cover=args.cover),
            args.shard, args.of,
        )
        todo = [s for s in specs
                if tuple(s.relations) not in already
                or (args.retry_errors and already[tuple(s.relations)].error)]
        note = f"{len(specs) - len(todo):,} already measured"
    print(f"[measure] from {source} at {args.hops or 'any'} hops, "
          f"shard {args.shard + 1}/{args.of}, {note} -> {out}",
          file=sys.stderr, flush=True)
    if args.dry_run or not todo:
        return

    floors = Floors(pool=args.min_pool, answers=args.min_answers, top1=args.min_top1)
    rows = measure_specs(todo, out, workers=args.workers, max_seconds=args.max_seconds,
                         olds=olds, floors=floors)
    failed = sum(1 for m in rows if m.error)
    print(f"\n[measure] {len(rows) - failed:,} measured, {failed:,} endpoint failures -> {out}",
          file=sys.stderr)
    print()
    print_table(rows)


if __name__ == "__main__":
    main()
