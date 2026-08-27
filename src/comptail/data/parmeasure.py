"""The real numbers a composed parallel candidate projects, measured against QLever, so the
combination itself is counted rather than estimated from a class dot product.

`pargraph.py` is the PRIOR and this is the MEASUREMENT, the same split `relgraph.py` and
`screen.py` already are — see "Conventions & gotchas".
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import threading
import time
from collections.abc import Collection, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime
from pathlib import Path

import requests

from comptail.config import WDQS_ENUM_TIMEOUT_S, WDQS_ENUM_URL
from comptail.data import pargraph, qlimit, relgraph
from comptail.data.chains import predicate_path, year_from_literal
from comptail.data.graphs import Combinator
from comptail.data.pargraph import ParallelSkeleton
from comptail.data.relgraph import ChainTerms
from comptail.data.templated import _ENWIKI, _PREFIXES, _val, run_sparql

# Combinations measured against the endpoint, which is what the composer prices a shape by.
PARALLEL_CSV = relgraph.RELGRAPH_DIR / "parallel_measured.csv"
# A shard writes its own part file, since concurrent appends to one csv are not safe on a shared FS.
PART_GLOB = "parallel_measured*.csv"
# Rows one comparison's value histogram may return, past which the terminal is not an axis anyone
# orders a question on and the fetch is not worth its transfer.
MAX_VALUE_ROWS = 200_000


@dataclass(frozen=True)
class ParallelMeasurement:
    """What the endpoint says a parallel candidate's COMBINATION is actually worth."""

    legs: str
    combinator: str
    # Per-leg head counts, `|`-joined so one leg's number never merges into another's; under a
    # comparison this counts (head, value) rows, the histogram being grouped on the value.
    heads: str = ""
    # Nodes every leg actually reaches, which is a second moment `class_overlap` cannot estimate.
    # This is the ANSWER AXIS of an intersection, and it is not the pool — see "Conventions".
    rendezvous: int = 0
    # Head tuples that meet at all, i.e. the questions the shape can pose before the gold rule.
    tuples: int = 0
    # Of those, the ones pinning exactly ONE answer, which is the pool a build could make.
    unique: int = 0
    # Distinct COMPARABLE terminal values, which is the axis a comparison orders its legs on.
    values: int = 0
    # The share of k-tuples with no unique winner, COUNTED over the value histogram rather than
    # predicted from a uniform model with a clustering fudge — see "Conventions & gotchas".
    tie_frac: float = float("nan")
    # Heads whose terminal will not parse as a comparable value, which a build drops.
    unparsed_frac: float = float("nan")
    seconds: float = 0.0
    measured_at: str = ""
    error: str = ""

    @property
    def key(self) -> tuple[str, str]:
        return self.legs, self.combinator

    @property
    def chains(self) -> tuple[tuple[str, ...], ...]:
        return tuple(tuple(leg.split(">")) for leg in self.legs.split("|"))

    @property
    def head_counts(self) -> tuple[int, ...]:
        return tuple(int(n) for n in self.heads.split("|") if n)

    @property
    def homogeneous(self) -> bool:
        return len(set(self.chains)) == 1

    @property
    def pool(self) -> int:
        """The items this COMBINATION alone yields, which a comparison has none of.

        An intersection answers WITH the rendezvous and a join answers through it, so for either
        the pool is the meetings that pin one answer; a comparison draws its legs independently and
        has no meeting at all, so its pool is its legs' priced by `survival`.
        """
        return 0 if self.error else self.unique

    @property
    def survival(self) -> float:
        """The share of a comparison's k-tuples that become an item, i.e. neither tied nor
        unparseable, `nan` until both have been counted.
        """
        if math.isnan(self.tie_frac) or math.isnan(self.unparsed_frac):
            return float("nan")
        return (1.0 - self.tie_frac) * (1.0 - self.unparsed_frac)


MEASURED_FIELDS = tuple(f.name for f in fields(ParallelMeasurement))


# --- the graph pattern --------------------------------------------------------
def leg_pattern(pids: Sequence[str], prefix: str, terminal: str) -> list[str]:
    """One leg's triples in its own variable namespace, ending on the shared `terminal` variable.

    Every entity node carries the enwiki sitelink the build requires, so a count here is the same
    quantity a leg's own `measure_chain` reports rather than an optimistic superset.
    """
    nodes = [f"?{prefix}{i}" for i in range(len(pids))] + [terminal]
    lines = []
    for i, rel in enumerate(pids):
        lines.append(f"  {nodes[i]}Art schema:about {nodes[i]} ; schema:isPartOf <{_ENWIKI}> .")
        lines.append(f"  {nodes[i]} {predicate_path(rel)} {nodes[i + 1]} .")
    return lines


def leg_prefix(index: int) -> str:
    """One leg's variable prefix, `a`, `b`, `c`… so a pattern reads leg by leg."""
    return chr(ord("a") + index)


def _sitelink(var: str) -> str:
    return f"  {var}Art schema:about {var} ; schema:isPartOf <{_ENWIKI}> ."


def rendezvous_pattern(chains: Sequence[Sequence[str]]) -> list[str]:
    """Every leg bound to ONE shared terminal variable, which is what an intersection or a join is.

    The legs share a variable rather than being equated by a `FILTER`: the filter form makes QLever
    build the unfiltered cross product first and it does not return at all.
    """
    lines: list[str] = []
    for i, pids in enumerate(chains):
        lines += leg_pattern(pids, leg_prefix(i), "?m")
    lines.append(_sitelink("?m"))
    # Legs sharing a head are one entity asked about twice, which is not a question anyone composed
    # — and on a homogeneous shape it would otherwise meet every head with itself.
    heads = [f"?{leg_prefix(i)}0" for i in range(len(chains))]
    for i, a in enumerate(heads):
        for b in heads[i + 1 :]:
            lines.append(f"  FILTER({a} != {b})")
    return lines


# --- the measurements ---------------------------------------------------------
def _ask(query: str, session: requests.Session | None = None,
         timeout_s: float = WDQS_ENUM_TIMEOUT_S) -> list[dict]:
    return run_sparql(query, url=WDQS_ENUM_URL, timeout_s=timeout_s, session=session)


def item_vars(combinator: Combinator, n_legs: int) -> tuple[list[str], str]:
    """`(the variables one item is identified by, the variable holding its gold)`.

    One shape covers both joining combinators: an intersection's item is every head and its answer
    is the meeting itself; a join's item is the BOUND heads and its answer is the free leg's head.
    """
    heads = [f"?{leg_prefix(i)}0" for i in range(n_legs)]
    if combinator is Combinator.JOIN:
        return heads[:-1], heads[-1]
    return heads, "?m"


def measure_rendezvous(
    combinator: Combinator, chains: Sequence[Sequence[str]],
    session: requests.Session | None = None, timeout_s: float = WDQS_ENUM_TIMEOUT_S,
) -> tuple[int, list[int]]:
    """`(nodes every leg reaches, per-leg heads)` — the answer axis, which is not the pool."""
    heads = [f"?{leg_prefix(i)}0" for i in range(len(chains))]
    counts = " ".join(f"(COUNT(DISTINCT {h}) AS ?h{i})" for i, h in enumerate(heads))
    body = "\n".join(rendezvous_pattern(chains))
    row = _ask(f"{_PREFIXES}\nSELECT (COUNT(DISTINCT ?m) AS ?rv) {counts}\n"
               f"WHERE {{\n{body}\n}}\n", session, timeout_s)[0]
    return int(_val(row, "rv") or 0), [int(_val(row, f"h{i}") or 0) for i in range(len(chains))]


def measure_items(
    combinator: Combinator, chains: Sequence[Sequence[str]],
    session: requests.Session | None = None, timeout_s: float = WDQS_ENUM_TIMEOUT_S,
) -> tuple[int, int]:
    """`(head tuples that meet, those pinning exactly one answer)` — the unambiguous-gold rule
    applied at the combination, which is the rule the linear build applies at every hop.
    """
    group, gold = item_vars(combinator, len(chains))
    body = "\n".join(rendezvous_pattern(chains))
    row = _ask(
        f"{_PREFIXES}\nSELECT (COUNT(*) AS ?tuples) (SUM(IF(?c = 1, 1, 0)) AS ?unique)\n"
        f"WHERE {{\n  {{ SELECT {' '.join(group)} (COUNT(DISTINCT {gold}) AS ?c) WHERE {{\n"
        f"{body}\n  }} GROUP BY {' '.join(group)} }}\n}}\n", session, timeout_s)[0]
    return int(_val(row, "tuples") or 0), int(_val(row, "unique") or 0)


def value_histogram(
    pids: Sequence[str], session: requests.Session | None = None,
    timeout_s: float = WDQS_ENUM_TIMEOUT_S,
) -> tuple[dict[int, int], int, int]:
    """`(comparable value -> heads, heads counted, heads whose terminal will not parse)`.

    Bucketed by `year_from_literal`, which is the very function the build reduces a literal
    terminal with, so a tie counted here is a tie the build would drop.
    """
    body = "\n".join(leg_pattern(pids, "a", "?v"))
    rows = _ask(f"{_PREFIXES}\nSELECT ?v (COUNT(DISTINCT ?a0) AS ?c)\n"
                f"WHERE {{\n{body}\n}}\nGROUP BY ?v\nLIMIT {MAX_VALUE_ROWS}\n", session, timeout_s)
    hist: dict[int, int] = {}
    total = unparsed = 0
    for row in rows:
        count = int(_val(row, "c") or 0)
        total += count
        year = year_from_literal(_val(row, "v") or "")
        if year is None:
            unparsed += count
            continue
        hist[int(year)] = hist.get(int(year), 0) + count
    return hist, total, unparsed


def tie_fraction(hists: Sequence[dict[int, int]]) -> float:
    """The share of k-tuples with no unique extremum, counted exactly over the value histograms.

    Order does not enter it: a tuple has a unique minimum exactly when it has a unique maximum is
    false in general, but `winning_leg` drops a tuple whose EXTREMUM is shared, and by symmetry of
    the two orders the tie share is computed for the minimum and holds for the maximum.
    """
    totals = [sum(h.values()) for h in hists]
    if not hists or any(t <= 0 for t in totals):
        return float("nan")
    values = sorted({v for h in hists for v in h})
    # P(no unique minimum) = 1 - Σ_v Σ_j P(leg j is at v) · Π_{i≠j} P(leg i is above v).
    unique = 0.0
    above = [1.0] * len(hists)
    for value in values:
        at = [h.get(value, 0) / t for h, t in zip(hists, totals, strict=True)]
        # Whatever is strictly above this value, i.e. what is left once this value is spent.
        rest = [a - p for a, p in zip(above, at, strict=True)]
        for j in range(len(hists)):
            if not at[j]:
                continue
            term = at[j]
            for i in range(len(hists)):
                if i != j:
                    term *= rest[i]
            unique += term
        above = rest
    return min(1.0, max(0.0, 1.0 - unique))


def measure_parallel(
    combinator: Combinator,
    chains: Sequence[Sequence[str]],
    session: requests.Session | None = None,
    *,
    timeout_s: float = WDQS_ENUM_TIMEOUT_S,
) -> ParallelMeasurement:
    """Count what this candidate's combination is worth, an endpoint failure being a recorded row.

    A comparison has no graph join at all — its legs are drawn independently — so what is measured
    there is the value axis the combination orders on; the other two combinators ARE a join.
    """
    start = time.time()
    stamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    legs = pargraph.legs_key(chains)

    def _done(**kw: object) -> ParallelMeasurement:
        return ParallelMeasurement(legs=legs, combinator=combinator.value,
                                   seconds=time.time() - start, measured_at=stamp,
                                   **kw)  # type: ignore[arg-type]

    try:
        if combinator is Combinator.COMPARE:
            # One histogram per DISTINCT leg, since the homogeneous case is one pool read twice.
            cache: dict[tuple[str, ...], tuple[dict[int, int], int, int]] = {}
            for pids in chains:
                key = tuple(pids)
                if key not in cache:
                    cache[key] = value_histogram(pids, session, timeout_s)
            drawn = [cache[tuple(c)] for c in chains]
            hists = [h for h, _, _ in drawn]
            heads = [t for _, t, _ in drawn]
            unparsed = sum(u for _, _, u in drawn)
            return _done(
                heads="|".join(str(h) for h in heads),
                values=len({v for h in hists for v in h}),
                tie_frac=tie_fraction(hists),
                unparsed_frac=unparsed / sum(heads) if sum(heads) else float("nan"),
            )
        met, per_leg = measure_rendezvous(combinator, chains, session, timeout_s)
        # A meeting counted and found empty leaves nothing for the item query to group over, so
        # the second query is skipped rather than spent on an answer already known.
        tuples, unique = measure_items(combinator, chains, session, timeout_s) if met else (0, 0)
        return _done(rendezvous=met, tuples=tuples, unique=unique,
                     heads="|".join(str(h) for h in per_leg))
    except Exception as exc:  # noqa: BLE001 — an endpoint failure is a recorded row, not an abort
        return _done(error=f"{type(exc).__name__}: {exc}"[:200])


# --- what a measurement does to the estimate ----------------------------------
def apply(skel: ParallelSkeleton, m: ParallelMeasurement | None) -> ParallelSkeleton:
    """The skeleton with every number this measurement counted substituted for its estimate.

    `pargraph` never imports this module, so the estimate stays a pure prior and the measured read
    of it is assembled here — the same one-way split `screen.py` has with `relgraph.py`.
    """
    if m is None or m.error or m.legs != skel.legs or m.combinator != skel.combinator:
        return skel
    if m.combinator == Combinator.COMPARE.value:
        if math.isnan(m.survival):
            return skel
        reject = skel.reject
        if m.values < pargraph.MIN_COMPARE_VALUES and not reject:
            reject = "few_distinct_values"
        # A homogeneous spec partitions one leg pool into disjoint tuples; a heterogeneous one zips
        # them, which is the same arithmetic `estimate_parallel` does before the tie rate lands.
        tuples = skel.leg_pool_min // skel.n_legs if skel.homogeneous else skel.leg_pool_min
        return replace(skel, tie_rate=m.tie_frac, est_pool=int(tuples * m.survival),
                       reject=reject)
    if not m.rendezvous:
        # A meeting counted and found empty is a real answer, and it is not a viable one.
        return replace(skel, rendezvous=0, est_pool=0, leg_source="multivalued",
                       reject=skel.reject or "empty_rendezvous")
    reject = skel.reject
    # The floor is on the ANSWER AXIS, not on the pool: a shape can pose millions of questions off
    # a handful of answers, which is a guessing floor rather than a design.
    if m.rendezvous < pargraph.MIN_RENDEZVOUS and not reject:
        reject = "thin_rendezvous"
    elif not m.unique and not reject:
        reject = "no_unique_gold"
    return replace(skel, rendezvous=m.rendezvous, est_pool=m.pool, leg_source="multivalued",
                   reject=reject)


# --- persistence, appended per candidate so a walltime kill keeps what was paid for ------------
def _coerce(name: str, raw: str) -> object:
    """One csv cell back to its field type, an empty numeric reading as unmeasured."""
    kind = ParallelMeasurement.__annotations__[name]
    if kind == "int":
        return int(raw or 0)
    if kind == "float":
        return float(raw) if raw else float("nan")
    return raw


def load_parallel(path: Path = PARALLEL_CSV) -> dict[tuple[str, str], ParallelMeasurement]:
    """One csv back as a dict keyed on `(legs, combinator)`, the last row for a key winning."""
    if not path.exists():
        return {}
    out: dict[tuple[str, str], ParallelMeasurement] = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            known = {k: _coerce(k, v) for k, v in row.items() if k in MEASURED_FIELDS}
            m = ParallelMeasurement(**known)  # type: ignore[arg-type]
            if m.legs and m.combinator:
                out[m.key] = m
    return out


def _supersedes(old: ParallelMeasurement, new: ParallelMeasurement) -> bool:
    """Whether `new` should replace `old`: a real measurement beats an error row from any shard."""
    if old.error and not new.error:
        return True
    if bool(old.error) != bool(new.error):
        return False
    return new.measured_at >= old.measured_at


def load_all_parallel(root: Path | None = None) -> dict[tuple[str, str], ParallelMeasurement]:
    """Every part file read as one view, so a sharded run needs no merge step."""
    base = root or relgraph.RELGRAPH_DIR
    out: dict[tuple[str, str], ParallelMeasurement] = {}
    for path in sorted(base.glob(PART_GLOB)):
        for key, m in load_parallel(path).items():
            old = out.get(key)
            if old is None or _supersedes(old, m):
                out[key] = m
    return out


def append_parallel(m: ParallelMeasurement, path: Path = PARALLEL_CSV) -> None:
    """Append one candidate, writing the header when the file is new."""
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MEASURED_FIELDS))
        if new:
            writer.writeheader()
        writer.writerow(asdict(m))


# --- the batch driver ---------------------------------------------------------
def shard_candidates(
    candidates: list[tuple[Combinator, tuple[tuple[str, ...], ...]]],
    done: Collection[tuple[str, str]], shard: int, of: int,
) -> list[tuple[Combinator, tuple[tuple[str, ...], ...]]]:
    """One worker's stride through the candidates, taken BEFORE the done-check so a shard that
    starts late partitions the same list every other shard did — see "Conventions & gotchas".
    """
    mine = candidates[shard::of] if of > 1 else candidates
    return [c for c in mine if (pargraph.legs_key(c[1]), c[0].value) not in done]


_LOCAL = threading.local()


def _measure(candidate: tuple[Combinator, tuple[tuple[str, ...], ...]]) -> ParallelMeasurement:
    """One candidate on a worker thread, each thread keeping its own connection to the endpoint."""
    if not hasattr(_LOCAL, "session"):
        _LOCAL.session = requests.Session()
    qlimit.acquire()
    m = measure_parallel(candidate[0], candidate[1], session=_LOCAL.session)
    if "429" in m.error:
        qlimit.penalize()
    return m


def measure_candidates(
    candidates: list[tuple[Combinator, tuple[tuple[str, ...], ...]]], out: Path, *,
    workers: int = 1, max_seconds: float = 0.0,
) -> list[ParallelMeasurement]:
    """Measure every candidate, appending each as it lands so the run is resumable at any point."""
    start = time.time()
    done: list[ParallelMeasurement] = []
    with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
        futures = [pool.submit(_measure, c) for c in candidates]
        for fut in as_completed(futures):
            m = fut.result()
            append_parallel(m, out)
            done.append(m)
            note = m.error or f"pool={m.pool:,}"
            print(f"[parmeasure] ({len(done):,}/{len(candidates):,}) {m.combinator} {m.legs} "
                  f"{note} {m.seconds:.0f}s", file=sys.stderr, flush=True)
            if max_seconds and time.time() - start > max_seconds:
                print(f"[parmeasure] stopping at --max-seconds with "
                      f"{len(candidates) - len(done):,} left", file=sys.stderr, flush=True)
                for pending in futures:
                    pending.cancel()
                break
    return done


def top_candidates(
    terms: ChainTerms, combinators: Sequence[Combinator], limit: int,
) -> list[tuple[Combinator, tuple[tuple[str, ...], ...]]]:
    """The best-projected candidates the enumeration offers, which is what is worth a query."""
    from comptail.data.measure import load_all_measurements

    measured = load_all_measurements()
    ranked: list[tuple[int, Combinator, tuple[tuple[str, ...], ...]]] = []
    for skel in pargraph.build_parallel_skeletons(terms, measured, combinators=combinators,
                                                  widths=(2,)):
        if skel.viable:
            ranked.append((skel.est_pool, Combinator(skel.combinator), skel.chains))
    ranked.sort(key=lambda r: -r[0])
    return [(c, chains) for _, c, chains in ranked[:limit]]


def print_table(rows: list[ParallelMeasurement], limit: int = 20) -> None:
    """The best-measured combinations, which is the ordering an estimate was getting wrong."""
    ranked = sorted((m for m in rows if not m.error), key=lambda m: -m.pool)[:limit]
    print(f"{'combinator':<10} {'pool':>10} {'rendezvous':>11} {'ties':>7}  legs")
    for m in ranked:
        ties = "" if math.isnan(m.tie_frac) else f"{m.tie_frac:.3%}"
        print(f"{m.combinator:<10} {m.pool:>10,} {m.rendezvous:>11,} {ties:>7}  {m.legs}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--legs", default="",
                    help="measure exactly these legs, as P50>P166|P166")
    ap.add_argument("--combinator", default="intersect", choices=[c.value for c in Combinator])
    ap.add_argument("--top", type=int, default=0,
                    help="measure the N best-projected candidates instead of one named shape")
    ap.add_argument("--shard", type=int, default=0, help="this worker's index in a job array")
    ap.add_argument("--of", type=int, default=1, help="how many workers the candidates split over")
    ap.add_argument("--workers", type=int, default=1, help="concurrent queries per process")
    ap.add_argument("--out", type=Path, default=None,
                    help="csv to append to, defaulting to a per-shard part file when sharded")
    ap.add_argument("--max-seconds", type=float, default=0.0,
                    help="stop cleanly after this long, 0 for no bound")
    ap.add_argument("--retry-errors", action="store_true",
                    help="re-measure candidates whose row records an endpoint failure")
    ap.add_argument("--list", action="store_true", help="print what is measured and exit")
    args = ap.parse_args()

    if args.list:
        print_table(list(load_all_parallel().values()), 30)
        return

    combinator = Combinator(args.combinator)
    if args.legs:
        chains = tuple(tuple(p for p in leg.split(">") if p) for leg in args.legs.split("|"))
        candidates = [(combinator, chains)]
    elif args.top:
        candidates = top_candidates(relgraph.load_terms(), [combinator], args.top)
    else:
        sys.exit("nothing to do: pass --legs, --top or --list")

    out = args.out or (PARALLEL_CSV if args.of <= 1
                       else relgraph.RELGRAPH_DIR / f"parallel_measured.part-{args.shard}.csv")
    already = load_all_parallel()
    done = {k for k, m in already.items() if not (args.retry_errors and m.error)}
    todo = shard_candidates(candidates, done, args.shard, args.of)
    print(f"[parmeasure] {len(candidates):,} candidates, shard {args.shard + 1}/{args.of}, "
          f"{len(todo):,} to measure -> {out}", file=sys.stderr, flush=True)
    if not todo:
        return
    rows = measure_candidates(todo, out, workers=args.workers, max_seconds=args.max_seconds)
    failed = sum(1 for m in rows if m.error)
    print(f"[parmeasure] {len(rows):,} measured, {failed:,} endpoint failures", file=sys.stderr)
    print_table(rows)


if __name__ == "__main__":
    main()
