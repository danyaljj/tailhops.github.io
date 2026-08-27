"""The measurement closure: every chain from 2 hops to N whose parent clears a pool floor,
measured without an error row, so a level is complete before the next is enumerated out of it.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from comptail.data import measure, qlimit, relgraph
from comptail.data.chains import ChainSpec

# The pool a chain must reach for its extensions to be worth enumerating at all.
DEFAULT_MIN_POOL = 1_000
# Viable one-hop extensions per parent, measured at 92 (3-hop) and 102 (4-hop) on the built files.
MEAN_FANOUT = 95
# Seconds a chain costs measured, by chain length, from the rows already on disk.
FALLBACK_SECONDS = 32.0
# A level's enumeration is only usable when it was built at this floor or a lower one.
UNKNOWN_FLOOR = -1


# --- what a level's candidate set is ------------------------------------------
def meta_path(n_hops: int) -> Path:
    """Where a level records the parent floor it was enumerated at, which no skeleton file says."""
    return relgraph.RELGRAPH_DIR / f"skeletons-{n_hops}hop.meta.json"


def read_meta(n_hops: int) -> dict:
    """The recorded enumeration of this level, empty when built before the closure existed."""
    path = meta_path(n_hops)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_meta(n_hops: int, *, floor: int, parents: int, rows: int, source: str) -> None:
    """Record the floor a level was enumerated at, so a stale file is caught instead of used."""
    meta_path(n_hops).write_text(
        json.dumps({"n_hops": n_hops, "floor": floor, "parents": parents, "rows": rows,
                    "source": source, "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2),
        encoding="utf-8",
    )


def level_source(n_hops: int) -> Path | None:
    """The file holding this level's candidates, an `extend` pass' preferred over the cross
    product's.
    """
    if n_hops == 2:
        base = relgraph.skeleton_path()
        return base if base.exists() else None
    ext = relgraph.skeleton_path(relgraph.extended_skeleton_base(n_hops))
    return ext if ext.exists() else None


def level_floor(n_hops: int) -> int:
    """The parent floor a level was enumerated at, the cross product having none to speak of."""
    if n_hops == 2:
        return 0
    return int(read_meta(n_hops).get("floor", UNKNOWN_FLOOR))


def viable_rows(path: Path, n_hops: int) -> Iterator[dict]:
    """Every viable skeleton of one length in a file, which is the whole file for an extend pass."""
    with relgraph._open_r(path) as fh:  # noqa: SLF001 — the reader that resolves .gz for its writer
        for row in csv.DictReader(fh):
            if not row["reject"] and int(row["n_hops"]) == n_hops:
                yield row


def measured_pools(min_pool: int = 0) -> dict[tuple[str, ...], int]:
    """Every chain the endpoint answered for and the pool it reported, errors and the relations no
    question can be asked about left out entirely.
    """
    return {key: m.pool for key, m in measure.load_all_measurements().items()
            if not m.error and not m.unaskable and m.pool >= min_pool}


# --- where the closure stands -------------------------------------------------
@dataclass(frozen=True)
class LevelStatus:
    """One chain length's candidate set against what the endpoint has actually answered for."""

    n_hops: int
    source: str
    floor: int
    candidates: int = 0
    measured: int = 0
    errors: int = 0
    at_floor: int = 0
    stray: int = 0
    mean_seconds: float = FALLBACK_SECONDS

    @property
    def enumerated(self) -> bool:
        return bool(self.source)

    @property
    def todo(self) -> int:
        return max(self.candidates - self.measured - self.errors, 0)

    @property
    def closed(self) -> bool:
        """Whether every candidate here has a real measurement, which the next level needs."""
        return self.enumerated and not self.todo and not self.errors

    @property
    def stale(self) -> bool:
        """Whether this level was enumerated at a floor too high for the closure being asked for."""
        return self.enumerated and self.floor == UNKNOWN_FLOOR


def level_status(n_hops: int, min_pool: int,
                 rows: dict[tuple[str, ...], measure.Measurement] | None = None) -> LevelStatus:
    """Count one level's candidates against the measurements on disk, streaming its skeletons."""
    src = level_source(n_hops)
    rows = measure.load_all_measurements() if rows is None else rows
    if src is None:
        return LevelStatus(n_hops=n_hops, source="", floor=UNKNOWN_FLOOR)
    parents = ({k: p for k, p in measured_pools(min_pool).items() if len(k) == n_hops - 1}
               if n_hops > 2 else {})
    counts = {"candidates": 0, "measured": 0, "errors": 0, "at_floor": 0}
    seen: set[tuple[str, ...]] = set()
    secs: list[float] = []
    for row in viable_rows(src, n_hops):
        key = tuple(row["relations"].split(">"))
        # A level's candidate set is defined by its parent, so an unmeasured parent proposes
        # nothing.
        if n_hops > 2 and key[:-1] not in parents:
            continue
        counts["candidates"] += 1
        seen.add(key)
        m = rows.get(key)
        if m is None:
            continue
        if m.error:
            counts["errors"] += 1
            continue
        counts["measured"] += 1
        secs.append(m.seconds)
        if m.pool >= min_pool:
            counts["at_floor"] += 1
    stray = sum(1 for key in rows if len(key) == n_hops and key not in seen)
    return LevelStatus(
        n_hops=n_hops, source=src.name, floor=level_floor(n_hops), stray=stray,
        mean_seconds=(sum(secs) / len(secs)) if secs else FALLBACK_SECONDS, **counts,
    )


def closure_status(to_hops: int, min_pool: int) -> list[LevelStatus]:
    """Every level from 2 to N, each read against the parent floor the closure is being run at."""
    rows = measure.load_all_measurements()
    return [level_status(n, min_pool, rows) for n in range(2, to_hops + 1)]


# --- what it would cost -------------------------------------------------------
@dataclass(frozen=True)
class Step:
    """One action the closure still needs, and what the endpoint would spend on it."""

    action: str
    n_hops: int
    chains: int
    command: str
    seconds_each: float = FALLBACK_SECONDS
    projected: bool = False

    @property
    def endpoint_hours(self) -> float:
        return self.chains * self.seconds_each / 3600

    def wall_hours(self, shards: int, interval: float) -> float:
        """Wall time at this array width, floored by the rate limit that shards cannot divide."""
        return max(self.endpoint_hours / max(shards, 1), self.chains * interval / 3600)


def pass_rate(level: LevelStatus) -> float:
    """The share of this level's measurements clearing the floor, used to project the next level."""
    return level.at_floor / level.measured if level.measured else 0.2


def plan(to_hops: int, min_pool: int, *, levels: list[LevelStatus] | None = None) -> list[Step]:
    """The ordered actions that close every level from 2 to N, each blocking the one after it."""
    levels = levels if levels is not None else closure_status(to_hops, min_pool)
    by_hop = {lv.n_hops: lv for lv in levels}
    steps: list[Step] = []
    parents, rebuilt = 0, False
    for n in range(2, to_hops + 1):
        lv = by_hop.get(n) or LevelStatus(n_hops=n, source="", floor=UNKNOWN_FLOOR)
        # A file enumerated at a higher floor, or one this plan re-enumerates first, is a subset
        # and so cannot be counted.
        counted = (lv.enumerated and not rebuilt
                   and lv.floor != UNKNOWN_FLOOR and lv.floor <= min_pool)
        if lv.errors:
            steps.append(Step("retry", n, lv.errors, seconds_each=lv.mean_seconds,
                              command=f"python -m comptail.data.closure retry --hops {n}"))
        todo = lv.todo if counted else max(parents * MEAN_FANOUT - lv.measured, 0)
        if todo:
            steps.append(Step("measure", n, todo, seconds_each=lv.mean_seconds,
                              projected=not counted,
                              command=f"python -m comptail.data.closure measure --hops {n} "
                                      f"--min-pool {min_pool}"))
        # Everything this level has not answered for yet still contributes parents at the rate the
        # measured part clears the floor at; counting only `at_floor` would price the next level
        # off a sample and, at 8.7% measured, understated hop 4 by roughly 7x.
        unmeasured = lv.errors + todo if counted else todo
        parents = lv.at_floor + int(unmeasured * pass_rate(lv))
        nxt = by_hop.get(n + 1)
        rebuilt = n < to_hops and (nxt is None or not nxt.enumerated
                                   or nxt.floor == UNKNOWN_FLOOR or nxt.floor > min_pool)
        if rebuilt:
            steps.append(Step("extend", n + 1, 0, command=(
                f"python -m comptail.data.closure extend --hops {n + 1} "
                f"--min-pool {min_pool} --gzip")))
    return steps


# --- the actions --------------------------------------------------------------
def error_specs(n_hops: int = 0) -> list[ChainSpec]:
    """Every chain at this length whose row records an endpoint failure, rebuilt from its ids
    alone.
    """
    props = relgraph.load_properties()
    terms = relgraph.load_terms()
    # An errored parent reads as pool 0, so its whole subtree stays pruned until this pass repairs
    # it.
    keys = [key for key, m in measure.load_all_measurements().items()
            if m.error and (not n_hops or len(key) == n_hops)]
    specs = []
    for key in sorted(keys):
        try:
            specs.append(measure.spec_for_relations(key, props, terms))
        except (ValueError, KeyError) as exc:
            print(f"[closure] skipping {'>'.join(key)}: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
    return specs


def todo_specs(n_hops: int, min_pool: int) -> list[ChainSpec]:
    """Every candidate at this length the endpoint has never answered for, in ranked order."""
    src = level_source(n_hops)
    if src is None:
        sys.exit(f"[closure] {n_hops}-hop is not enumerated; run `closure extend --hops {n_hops} "
                 f"--min-pool {min_pool}` first")
    props = relgraph.load_properties()
    keep = measure.extends_measured(min_pool, n_hops - 1) if n_hops > 2 else None
    specs = measure.specs_to_measure(src, props, n_hops=n_hops, keep=keep)
    already = measure.load_all_measurements()
    return [s for s in specs if tuple(s.relations) not in already]


def run_extend(n_hops: int, min_pool: int, *, gzip: bool = True) -> None:
    """Enumerate a level from the measurements of the one below it, recording the floor used."""
    below = level_status(n_hops - 1, min_pool)
    if not below.closed:
        sys.exit(f"[closure] {n_hops - 1}-hop is not closed ({below.errors:,} errors, "
                 f"{below.todo:,} unmeasured); an errored parent reads as pool 0 and would prune "
                 f"its whole subtree, so close it before enumerating {n_hops}-hop")
    base = relgraph.extended_skeleton_base(n_hops)
    # `_open_w` gzips into whatever name it is handed, so the `.gz` suffix is the caller's job —
    # exactly as `relgraph.main` does it, or the file is gzip bytes under a .csv name.
    path = Path(f"{base}.gz") if gzip else base
    relgraph.stage_extend(path, min_pool=min_pool, prefix_hops=n_hops - 1, floor=0, gz=gzip)
    rows = sum(1 for _ in viable_rows(path, n_hops))
    write_meta(n_hops, floor=min_pool, parents=below.at_floor, rows=rows, source=path.name)
    print(f"[closure] {n_hops}-hop enumerated at floor {min_pool:,}: {rows:,} viable over "
          f"{below.at_floor:,} parents -> {path}", file=sys.stderr)


def run_measure(specs: list[ChainSpec], *, shard: int, of: int, out: Path,
                max_seconds: float, workers: int = 1) -> int:
    """Measure one shard's stride through a spec list, appending each row as it lands."""
    mine = measure.shard_of(specs, shard, of)
    print(f"[closure] {len(mine):,} chain(s) for shard {shard + 1}/{of}, {workers} worker(s) "
          f"-> {out}", file=sys.stderr, flush=True)
    if not mine:
        return 0
    rows = measure.measure_specs(mine, out, workers=workers, max_seconds=max_seconds)
    failed = sum(1 for m in rows if m.error)
    print(f"[closure] {len(rows) - failed:,} measured, {failed:,} endpoint failures -> {out}",
          file=sys.stderr)
    return failed


# --- reporting ----------------------------------------------------------------
def print_status(levels: list[LevelStatus], min_pool: int) -> None:
    """The closure as a table, one row per chain length."""
    head = (f"{'hop':>3}  {'source':<24} {'floor':>8} {'candidates':>11} {'measured':>10} "
            f"{'errors':>8} {'todo':>9} {'>=' + f'{min_pool:,}':>9}  state")
    print(head)
    print("-" * len(head))
    for lv in levels:
        floor = "cross" if lv.n_hops == 2 else ("?" if lv.floor == UNKNOWN_FLOOR
                                                else f"{lv.floor:,}")
        state = ("not enumerated" if not lv.enumerated
                 else "CLOSED" if lv.closed
                 else "open")
        if lv.stale:
            state += " (floor unrecorded)"
        print(f"{lv.n_hops:>3}  {lv.source or '—':<24} {floor:>8} {lv.candidates:>11,} "
              f"{lv.measured:>10,} {lv.errors:>8,} {lv.todo:>9,} {lv.at_floor:>9,}  {state}")
        if lv.stray:
            print(f"{'':>3}  {lv.stray:,} measured chain(s) at this length are outside the "
                  f"candidate set, from an enumeration at another floor")


def print_plan(steps: list[Step], shards: int, interval: float, max_hours: float) -> None:
    """The remaining actions in order, with the wall time each costs at this array width."""
    head = (f"{'#':>2}  {'action':<8} {'hop':>3} {'chains':>12} {'endpoint-h':>11} "
            f"{'wall-h':>8}  command")
    print(head)
    print("-" * len(head))
    total = 0.0
    for i, step in enumerate(steps, 1):
        wall = step.wall_hours(shards, interval)
        total += wall
        chains = f"~{step.chains:,}" if step.projected else f"{step.chains:,}"
        flag = "  <-- OVER --max-hours" if wall > max_hours else ""
        print(f"{i:>2}  {step.action:<8} {step.n_hops:>3} {chains:>12} "
              f"{step.endpoint_hours:>11,.0f} {wall:>8,.1f}  {step.command}{flag}")
    print("-" * len(head))
    print(f"{'':>2}  {'TOTAL':<8} {'':>3} {'':>12} {'':>11} {total:>8,.1f}  "
          f"at {shards} shard(s), {interval:.1f}s between chain starts")
    print("\nA `~` count is projected from the level below it at a fan-out of "
          f"{MEAN_FANOUT}, not counted.")


# --- CLI ----------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["status", "plan", "retry", "measure", "extend", "run"])
    ap.add_argument("--min-pool", type=int, default=DEFAULT_MIN_POOL,
                    help="the pool a chain must reach for its extensions to be enumerated")
    ap.add_argument("--to-hops", type=int, default=4, help="the deepest level the closure covers")
    ap.add_argument("--hops", type=int, default=0,
                    help="the one level `retry`/`measure`/`extend` acts on, 0 for every level")
    ap.add_argument("--shards", type=int, default=12,
                    help="array width the plan's wall times are costed at")
    ap.add_argument("--shard", type=int, default=0, help="this worker's index in a job array")
    ap.add_argument("--of", type=int, default=1, help="how many workers the run is split over")
    ap.add_argument("--workers", type=int, default=1,
                    help="concurrent queries per process, safe only against a self-hosted endpoint "
                         "where there is no shared allowance to overrun")
    ap.add_argument("--interval", type=float, default=qlimit.MIN_INTERVAL_S,
                    help="seconds between chain starts across every process, 0 for no limit")
    ap.add_argument("--max-hours", type=float, default=72.0,
                    help="wall time one step may cost before `run` refuses it")
    ap.add_argument("--out", type=Path, default=None,
                    help="csv to append to, defaulting to a per-shard part file")
    ap.add_argument("--max-seconds", type=float, default=0.0,
                    help="stop cleanly after this long, 0 for no bound")
    ap.add_argument("--gzip", action="store_true", help="compress an `extend` pass' output")
    ap.add_argument("--force", action="store_true", help="let `run` exceed --max-hours")
    ap.add_argument("--dry-run", action="store_true", help="report and exit without querying")
    args = ap.parse_args()

    if args.interval:
        qlimit.MIN_INTERVAL_S = args.interval
    out = args.out or (relgraph.RELGRAPH_DIR / f"measured.closure.part-{args.shard}.csv")

    if args.action in ("status", "plan"):
        levels = closure_status(args.to_hops, args.min_pool)
        print_status(levels, args.min_pool)
        if args.action == "plan":
            print()
            print_plan(plan(args.to_hops, args.min_pool, levels=levels),
                       args.shards, args.interval, args.max_hours)
        return

    if args.action == "extend":
        run_extend(args.hops or args.to_hops, args.min_pool, gzip=args.gzip)
        return

    if args.action in ("retry", "measure"):
        specs = (error_specs(args.hops) if args.action == "retry"
                 else todo_specs(args.hops or 2, args.min_pool))
        print(f"[closure] {args.action}: {len(specs):,} chain(s) at "
              f"{args.hops or 'every'} hop(s)", file=sys.stderr)
        if not args.dry_run:
            run_measure(specs, shard=args.shard, of=args.of, out=out,
                        max_seconds=args.max_seconds, workers=args.workers)
        return

    # `run` drives the whole ladder in one process, re-planning each pass because measuring a
    # level both closes it and creates the next round of error rows to go back for.
    for _ in range(args.to_hops * 3):
        steps = plan(args.to_hops, args.min_pool)
        if not steps:
            print("[closure] every level is closed", file=sys.stderr)
            return
        step = steps[0]
        wall = step.wall_hours(args.of, args.interval)
        if wall > args.max_hours and not args.force:
            sys.exit(f"[closure] stopping: {step.action} at {step.n_hops} hops is "
                     f"{step.chains:,} chains / {wall:,.0f} wall hours, over --max-hours "
                     f"{args.max_hours:,.0f}; queue it as an array instead, or pass --force")
        print(f"\n[closure] {step.command}", file=sys.stderr, flush=True)
        if args.dry_run:
            return
        subprocess.run([sys.executable, "-m", "comptail.data.closure", *step.command.split()[3:],
                        "--interval", str(args.interval), "--out", str(out)], check=True)
    sys.exit("[closure] gave up re-planning; run `closure status` to see what is still open")


if __name__ == "__main__":
    main()
