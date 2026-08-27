"""The INTERSECT track: the multi-valued relations the linear cross product drops before anything
is measured, and what two of them actually share.
"""

from __future__ import annotations

import argparse
import csv
import sys
import threading
import time
from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from itertools import combinations
from pathlib import Path

import requests

from comptail.config import WDQS_ENUM_TIMEOUT_S, WDQS_ENUM_URL
from comptail.data import qlimit, relgraph
from comptail.data.pargraph import MAX_INTERSECT_SINGLE_FRAC, MIN_RENDEZVOUS
from comptail.data.relgraph import ChainTerms, Property
from comptail.data.templated import _PREFIXES, _val, run_sparql

INTERSECT_CSV = relgraph.RELGRAPH_DIR / "intersect.csv"
# A shard writes its own part file, since concurrent appends to one csv are not safe on a shared FS.
PART_GLOB = "intersect*.csv"


@dataclass(frozen=True)
class Intersection:
    """What the endpoint says two multi-valued legs share, which a class dot product cannot say."""

    relations: str
    rendezvous: int = 0
    heads1: int = 0
    heads2: int = 0
    seconds: float = 0.0
    measured_at: str = ""
    error: str = ""

    @property
    def pids(self) -> tuple[str, str]:
        a, b = self.relations.split("+")
        return a, b

    @property
    def viable(self) -> bool:
        return not self.error and self.rendezvous >= MIN_RENDEZVOUS


INTERSECT_FIELDS = tuple(f.name for f in fields(Intersection))


def multivalued_props(terms: ChainTerms, *,
                      min_rows: int = relgraph.MIN_PROPERTY_ROWS) -> list[Property]:
    """The entity-valued relations `relgraph.reject_hop` drops as multi-valued, which are exactly
    the ones an intersection needs.
    """
    return sorted(
        (p for p in terms.props.values()
         if p.entity_valued and p.counted and p.n_rows >= min_rows
         and p.single_frac < MAX_INTERSECT_SINGLE_FRAC
         and not relgraph.unaskable_pid(p.pid)),
        key=lambda p: -p.n_rows,
    )


def intersect_pairs(props: list[Property], *, self_pairs: bool = True) -> list[tuple[str, str]]:
    """Every unordered pair of multi-valued relations, an intersection being symmetric in its legs,
    a relation paired with ITSELF included since a homogeneous intersection is a real shape.
    """
    pairs = [(a.pid, b.pid) for a, b in combinations(props, 2)]
    return pairs + [(p.pid, p.pid) for p in props] if self_pairs else pairs


def measure_intersection(a: str, b: str, session: requests.Session | None = None, *,
                         timeout_s: float = WDQS_ENUM_TIMEOUT_S) -> Intersection:
    """The rendezvous count and both head counts in one query, since the true size is a second
    moment the class dot product cannot estimate — see "Conventions & gotchas".
    """
    start = time.time()
    stamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    # Two legs on ONE relation would otherwise meet every subject with itself, which counts the
    # relation rather than the intersection.
    distinct = "  FILTER(?x1 != ?x2)\n" if a == b else ""
    q = (
        f"{_PREFIXES}\nSELECT (COUNT(DISTINCT ?m) AS ?rv) (COUNT(DISTINCT ?x1) AS ?h1) "
        f"(COUNT(DISTINCT ?x2) AS ?h2)\nWHERE {{\n"
        f"  ?x1 wdt:{a} ?m .\n  ?x2 wdt:{b} ?m .\n{distinct}"
        f"  ?am schema:about ?m ; schema:isPartOf <https://en.wikipedia.org/> .\n}}\n"
    )
    try:
        row = run_sparql(q, url=WDQS_ENUM_URL, timeout_s=timeout_s, session=session)[0]
    except Exception as exc:  # noqa: BLE001 — an endpoint failure is a recorded row, not an abort
        return Intersection(relations=f"{a}+{b}", seconds=time.time() - start, measured_at=stamp,
                            error=f"{type(exc).__name__}: {exc}"[:200])
    return Intersection(
        relations=f"{a}+{b}", rendezvous=int(_val(row, "rv") or 0),
        heads1=int(_val(row, "h1") or 0), heads2=int(_val(row, "h2") or 0),
        seconds=time.time() - start, measured_at=stamp,
    )


# --- persistence, appended per pair so a walltime kill keeps what was paid for ------------
def _coerce(name: str, raw: str) -> object:
    """One csv cell back to its field type, an empty numeric reading as unmeasured."""
    kind = Intersection.__annotations__[name]
    if kind == "int":
        return int(raw or 0)
    if kind == "float":
        return float(raw or 0.0)
    return raw


def load_intersections(path: Path = INTERSECT_CSV) -> dict[tuple[str, str], Intersection]:
    """One csv back as a dict keyed on the pair, the last row for a pair winning."""
    if not path.exists():
        return {}
    out: dict[tuple[str, str], Intersection] = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            known = {k: _coerce(k, v) for k, v in row.items() if k in INTERSECT_FIELDS}
            m = Intersection(**known)  # type: ignore[arg-type]
            if m.relations:
                out[m.pids] = m
    return out


def load_all_intersections(root: Path | None = None) -> dict[tuple[str, str], Intersection]:
    """Every part file read as one view, a real measurement beating an error row."""
    base = root or relgraph.RELGRAPH_DIR
    out: dict[tuple[str, str], Intersection] = {}
    for path in sorted(base.glob(PART_GLOB)):
        for key, m in load_intersections(path).items():
            old = out.get(key)
            if old is None or (old.error and not m.error) or (bool(old.error) == bool(m.error)
                                                              and m.measured_at >= old.measured_at):
                out[key] = m
    return out


def append_intersection(m: Intersection, path: Path = INTERSECT_CSV) -> None:
    """Append one pair, writing the header when the file is new."""
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(INTERSECT_FIELDS))
        if new:
            writer.writeheader()
        writer.writerow(asdict(m))


def shard_pairs(pairs: list[tuple[str, str]], done: Collection[tuple[str, str]], shard: int,
                of: int) -> list[tuple[str, str]]:
    """One worker's stride through the product, taken BEFORE the done-check so a shard that starts
    late partitions the same list every other shard did — see "Conventions & gotchas".
    """
    mine = pairs[shard::of] if of > 1 else pairs
    return [p for p in mine if p not in done]


_LOCAL = threading.local()


def _measure(pair: tuple[str, str]) -> Intersection:
    """One pair on a worker thread, each thread keeping its own connection to the endpoint."""
    if not hasattr(_LOCAL, "session"):
        _LOCAL.session = requests.Session()
    qlimit.acquire()
    m = measure_intersection(*pair, session=_LOCAL.session)
    if "429" in m.error:
        qlimit.penalize()
    return m


def measure_pairs(pairs: list[tuple[str, str]], out: Path, *, workers: int = 1,
                  max_seconds: float = 0.0) -> list[Intersection]:
    """Measure every pair, appending each as it lands so the run is resumable at any point."""
    start = time.time()
    done: list[Intersection] = []
    with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
        futures = [pool.submit(_measure, p) for p in pairs]
        for fut in as_completed(futures):
            m = fut.result()
            append_intersection(m, out)
            done.append(m)
            elapsed = time.time() - start
            note = m.error or f"rendezvous={m.rendezvous:,}"
            print(f"[shapes] ({len(done):,}/{len(pairs):,}) {m.relations} {note} {m.seconds:.0f}s",
                  file=sys.stderr, flush=True)
            if max_seconds and elapsed > max_seconds:
                print(f"[shapes] stopping at --max-seconds with {len(pairs) - len(done):,} left",
                      file=sys.stderr, flush=True)
                for pending in futures:
                    pending.cancel()
                break
    return done


def print_table(rows: list[Intersection], labels: dict[str, str], limit: int = 20) -> None:
    """The best-rendezvous pairs, which is the ordering `class_overlap` was getting wrong."""
    ranked = sorted((m for m in rows if m.viable), key=lambda m: -m.rendezvous)[:limit]
    print(f"{'pair':<18} {'rendezvous':>11} {'heads1':>10} {'heads2':>10}  legs")
    for m in ranked:
        a, b = m.pids
        print(f"{m.relations:<18} {m.rendezvous:>11,} {m.heads1:>10,} {m.heads2:>10,}  "
              f"{labels.get(a, a)} + {labels.get(b, b)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--intersect", action="store_true",
                    help="measure the multi-valued pair cross product (the only shape today)")
    ap.add_argument("--limit", type=int, default=0, help="pairs to measure, 0 for all of them")
    ap.add_argument("--shard", type=int, default=0, help="this worker's index in a job array")
    ap.add_argument("--of", type=int, default=1, help="how many workers the pairs are split over")
    ap.add_argument("--workers", type=int, default=1, help="concurrent queries per process")
    ap.add_argument("--out", type=Path, default=None,
                    help="csv to append to, defaulting to a per-shard part file when sharded")
    ap.add_argument("--max-seconds", type=float, default=0.0,
                    help="stop cleanly after this long, 0 for no bound")
    ap.add_argument("--retry-errors", action="store_true",
                    help="re-measure pairs whose row records an endpoint failure")
    ap.add_argument("--list", action="store_true", help="print what is measured and exit")
    args = ap.parse_args()

    terms = relgraph.load_terms()
    props = multivalued_props(terms)
    labels = {p.pid: p.label for p in props}
    if args.list:
        print_table(list(load_all_intersections().values()), labels, args.limit or 20)
        return
    if not args.intersect:
        sys.exit("nothing to do: pass --intersect (or --list)")

    out = args.out or (INTERSECT_CSV if args.of <= 1
                       else relgraph.RELGRAPH_DIR / f"intersect.part-{args.shard}.csv")
    pairs = intersect_pairs(props)
    if args.limit:
        pairs = pairs[:args.limit]
    already = load_all_intersections()
    done = {p for p, m in already.items() if not (args.retry_errors and m.error)}
    todo = shard_pairs(pairs, done, args.shard, args.of)
    print(f"[shapes] {len(props)} multi-valued relations -> {len(pairs):,} pairs, "
          f"shard {args.shard + 1}/{args.of}, {len(todo):,} to measure -> {out}",
          file=sys.stderr, flush=True)
    if not todo:
        return

    rows = measure_pairs(todo, out, workers=args.workers, max_seconds=args.max_seconds)
    failed = sum(1 for m in rows if m.error)
    print(f"[shapes] {len(rows):,} measured, {failed:,} endpoint failures", file=sys.stderr)
    print_table(rows, labels)


if __name__ == "__main__":
    main()
