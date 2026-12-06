"""Instance-driven metapath mining: what paths REAL entities actually have, counted by walking a
sample of heads through the local index rather than proposed from the schema.
"""

from __future__ import annotations

import argparse
import csv
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

import requests

from comptail.config import WDQS_ENUM_TIMEOUT_S, WDQS_ENUM_URL
from comptail.data import relgraph
from comptail.data.sparql import ENWIKI, PREFIXES, run_sparql, value_of

HEADS_CSV = relgraph.RELGRAPH_DIR / "metapath_heads.csv"
EDGES_CSV = relgraph.RELGRAPH_DIR / "metapath_edges.csv"
METAPATHS_CSV = relgraph.RELGRAPH_DIR / "metapaths.csv"
CLASS_EXTENTS_CSV = relgraph.RELGRAPH_DIR / "class_extents.csv"
EDGE_GLOB = "metapath_edges*.csv"

# The batch size every other batched query in the tree uses, so one round trip stays one round trip.
HEAD_BATCH = 400
# How many offsets a class' heads are drawn across, the popularity-neutral draw `screen` uses.
SAMPLE_OFFSETS = 8
# Classes smaller than this cannot fill a stratum, so drawing from them only skews the sample.
MIN_CLASS_SIZE = 5_000
# A metapath under this many observations is a coincidence of the sample, not a pool.
MIN_SUPPORT = 100
# Values per head past which the unambiguous-gold rule cannot hold, so the path has no single gold.
MAX_FANOUT = 4.0
# Distinct answers per head under which the axis collapses, the mining form of the Washington gate.
MIN_ANSWER_RATE = 0.1
# How deep the unbound walk runs before the beam takes over, measured rather than chosen.
FREE_HOPS = 2
# Paths carried into the next level per head class, coverage past `FREE_HOPS` being a beam.
BEAM = 25
# Prefixes per query, a whole beam in one VALUES block overrunning the endpoint's own timeout.
PREFIX_CHUNK = 5
# The deepest level whose every-node sitelink join still beats filtering the terminal alone.
STRICT_HOPS = 4
# The deepest level the terminal-only join wins, past which the unfiltered intermediate blowup
# outweighs the join count and every node has to prune again — measured, and it is a BAND of one.
PRUNE_HOPS = 5
# Heads per query past `STRICT_HOPS`, the traversal being what costs once the joins are gone.
DEEP_BATCH = 100

_WDT = "http://www.wikidata.org/prop/direct/"


@dataclass(frozen=True)
class Head:
    """One sampled head, carrying the class it was drawn to represent."""

    qid: str
    head_class: str


@dataclass(frozen=True)
class Metapath:
    """One path observed on real instances, whose support is a count and not an estimate."""

    relations: str
    head_class: str
    support: int = 0
    heads: int = 0
    answers: int = 0
    terminal_dt: str = ""
    sampled_heads: int = 0
    measured_at: str = ""
    # Which nodes the counting query required an enwiki article on, since a reduced join makes a
    # deep count optimistic and the two must never be read as one column.
    sitelinks: str = ""

    @property
    def pids(self) -> tuple[str, ...]:
        return tuple(self.relations.split(">"))

    @property
    def n_hops(self) -> int:
        return len(self.pids)

    @property
    def shape(self) -> str:
        """Which question shape this path can carry, read off its terminal alone."""
        return "compare" if self.terminal_dt in relgraph.LITERAL_DTS else "chain"

    @property
    def fanout(self) -> float:
        """Values per head, which `support` alone hides and unambiguous gold needs near 1."""
        return self.support / self.heads if self.heads else float("inf")

    @property
    def answer_rate(self) -> float:
        """Distinct answers per head, which is coverage's opposite and the one that carries a
        study — a path every head has and one value answers measures nothing.
        """
        return self.answers / self.heads if self.heads else 0.0

    @property
    def head_rate(self) -> float:
        """The share of the heads in the batches this path turned up in that have it, which reads
        high on a rare path — `heads_walked` is the denominator a whole class' draw gives.
        """
        return self.heads / self.sampled_heads if self.sampled_heads else 0.0


_HEAD_FIELDS = tuple(f.name for f in fields(Head))
_PATH_FIELDS = tuple(f.name for f in fields(Metapath))


_LOCAL = threading.local()


# --- stage 1: the stratified head draw ---------------------------------------
def head_classes(sizes: dict[str, int], n: int, *, min_size: int = MIN_CLASS_SIZE) -> list[str]:
    """The largest classes worth stratifying over, since a thin class cannot fill its stratum."""
    ranked = sorted((q for q, s in sizes.items() if s >= min_size and q.startswith("Q")),
                    key=lambda q: -sizes[q])
    return ranked[:n] if n else ranked


def _class_where(qid: str) -> str:
    return (f"  ?n0 wdt:P31 wd:{qid} .\n"
            f"  ?a0 schema:about ?n0 ; schema:isPartOf <{ENWIKI}> ; schema:name ?t .")


def class_extent(qid: str, session: requests.Session | None = None) -> int:
    """How many of a class' members have an enwiki article, which is what the offsets span."""
    q = (f"{PREFIXES}\nSELECT (COUNT(DISTINCT ?n0) AS ?c)\nWHERE {{\n{_class_where(qid)}\n}}\n")
    rows = run_sparql(q, url=WDQS_ENUM_URL, timeout_s=WDQS_ENUM_TIMEOUT_S, session=session)
    return int(value_of(rows[0], "c") or 0) if rows else 0


def sample_class(qid: str, n: int, session: requests.Session | None = None,
                 *, offsets: int = SAMPLE_OFFSETS, extent: int = 0) -> list[str]:
    """Heads of one class drawn across the WHOLE extension, never a bare `LIMIT` off the front."""
    per = max(1, -(-n // offsets))
    # QLever orders a DISTINCT result by the selected strings, so spreading offsets over the whole
    # extension is a title-ordered and therefore popularity-neutral draw — see "Conventions".
    span = max((extent or class_extent(qid, session)) - per, 0)
    out: list[str] = []
    for b in range(offsets):
        offset = round(b * span / max(offsets - 1, 1))
        q = (
            f"{PREFIXES}\nSELECT DISTINCT ?t ?n0\nWHERE {{\n{_class_where(qid)}\n}}\n"
            f"LIMIT {per} OFFSET {offset}\n"
        )
        for row in run_sparql(q, url=WDQS_ENUM_URL, timeout_s=WDQS_ENUM_TIMEOUT_S, session=session):
            if qid0 := _qid(value_of(row, "n0") or ""):
                out.append(qid0)
    return out


def draw_extents(classes: Sequence[str], workers: int = 1) -> dict[str, int]:
    """Each class' enwiki extent, which is the population its heads were drawn from and so the one
    a rate observed over them scales by.
    """
    from concurrent.futures import ThreadPoolExecutor

    def one(qid: str) -> tuple[str, int]:
        if not hasattr(_LOCAL, "session"):
            _LOCAL.session = requests.Session()
        try:
            return qid, class_extent(qid, _LOCAL.session)
        except Exception as exc:  # noqa: BLE001 — an unmeasured class is a gap, not an abort
            print(f"[metapath] {qid} extent failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return qid, 0

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return {q: n for q, n in pool.map(one, classes) if n}


def save_extents(extents: dict[str, int], path: Path = CLASS_EXTENTS_CSV) -> int:
    return relgraph.write_rows(path, ({"qid": q, "extent": n} for q, n in sorted(extents.items())),
                               ["qid", "extent"])


def load_extents(path: Path | None = None) -> dict[str, int]:
    """The measured class extents, empty until the pass is run since every reader is fail-soft."""
    src = path or CLASS_EXTENTS_CSV
    if not src.exists():
        return {}
    with relgraph._open_r(src) as fh:
        return {r["qid"]: int(r["extent"] or 0) for r in csv.DictReader(fh)}


def _qid(iri: str) -> str:
    return iri.rsplit("/", 1)[-1] if iri.startswith("http") else iri


def _draw_one(job: tuple[str, int]) -> list[Head]:
    """One class on a worker thread, a failed draw costing that stratum and nothing else."""
    qid, per_class = job
    if not hasattr(_LOCAL, "session"):
        _LOCAL.session = requests.Session()
    try:
        drawn = sample_class(qid, per_class, _LOCAL.session)
    except Exception as exc:  # noqa: BLE001 — a missing stratum is a gap in a sample, not an abort
        print(f"[metapath] {qid} draw failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return []
    print(f"[metapath] {qid} -> {len(drawn):,} heads", file=sys.stderr, flush=True)
    return [Head(qid=h, head_class=qid) for h in drawn]


def draw_heads(sizes: dict[str, int], *, n_classes: int, per_class: int,
               workers: int = 1) -> list[Head]:
    """Equal counts per head class, which attacks the failure one skeleton being several pools
    is.
    """
    from concurrent.futures import ThreadPoolExecutor

    jobs = [(qid, per_class) for qid in head_classes(sizes, n_classes)]
    with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
        return [h for group in pool.map(_draw_one, jobs) for h in group]


# --- stage 2: the walk --------------------------------------------------------
_INVERSE: set[tuple[str, str]] | None = None


def _inverse() -> set[tuple[str, str]]:
    """Wikidata's own declared inverse pairs, read once since every candidate path consults them."""
    global _INVERSE
    if _INVERSE is None:
        _INVERSE = relgraph.load_inverse()
    return _INVERSE


def doubles_back(pids: Sequence[str], inverse: set[tuple[str, str]] | None = None, *,
                 ladders: bool = True) -> str:
    """Why a mined path returns to where it has already been, empty when it does not — the
    structural half of `relgraph.reject_hop`, the schema half being what mining observes instead.
    """
    pairs = _inverse() if inverse is None else inverse
    for a, b in zip(pids, pids[1:], strict=False):
        if a == b and not (ladders and a in relgraph.LADDER_PIDS):
            return f"same_property:{a}"
        if (a, b) in pairs or (b, a) in pairs:
            return f"inverse_pair:{a}>{b}"
    over = sorted(p for p in set(pids)
                  if pids.count(p) > 1
                  and not (ladders and p in relgraph.LADDER_PIDS
                           and pids.count(p) <= relgraph.MAX_LADDER_REPEATS))
    return f"repeat:{over[0]}" if over else ""


def walk_query(qids: Sequence[str], hops: int, *, literal: bool,
               prefixes: Sequence[Sequence[str]] = (),
               sitelink_nodes: Sequence[int] = ()) -> str:
    """One level of the walk over a bounded head batch, grouped on the whole path at once, its
    first `hops - 1` predicates bound to a beam when one is given and its article join reduced to
    `sitelink_nodes` when one is named.
    """
    if bad := [p for p in prefixes if len(p) != hops - 1]:
        raise ValueError(f"a prefix of a {hops}-hop level is {hops - 1} pids, got {bad[0]!r}")
    values = " ".join(f"wd:{q}" for q in qids)
    sel = " ".join(f"?p{i}" for i in range(1, hops + 1))
    lines = [f"  VALUES ?n0 {{ {values} }}"]
    if prefixes:
        pvars = " ".join(f"?p{i}" for i in range(1, hops))
        rows = " ".join("(" + " ".join(f"wdt:{p}" for p in pre) + ")" for pre in prefixes)
        lines.append(f"  VALUES ({pvars}) {{ {rows} }}")
    wants = set(sitelink_nodes or range(1, hops + 1))
    for i in range(1, hops + 1):
        lines.append(f"  ?n{i - 1} ?p{i} ?n{i} .")
        last = i == hops
        if last and literal:
            lines.append(f"  FILTER(isLiteral(?n{i}))")
        elif i in wants:
            lines.append(f"  ?a{i} schema:about ?n{i} ; schema:isPartOf <{ENWIKI}> .")
    body = "\n".join(lines)
    return (
        f"{PREFIXES}\nSELECT {sel} (COUNT(*) AS ?support) (COUNT(DISTINCT ?n0) AS ?heads) "
        f"(COUNT(DISTINCT ?n{hops}) AS ?answers)\nWHERE {{\n{body}\n}}\nGROUP BY {sel}\n"
    )


def walk_batch(heads: Sequence[Head], hops: int, *, literal: bool,
               session: requests.Session | None = None,
               props: dict[str, relgraph.Property] | None = None,
               prefixes: Sequence[Sequence[str]] = (),
               sitelink_nodes: Sequence[int] = ()) -> list[Metapath]:
    """One batch of one class at one depth, a path on an unaskable relation dropped on arrival."""
    if not heads:
        return []
    stamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    qids = [h.qid for h in heads]
    rows = run_sparql(walk_query(qids, hops, literal=literal, prefixes=prefixes,
                                 sitelink_nodes=sitelink_nodes),
                      url=WDQS_ENUM_URL, timeout_s=WDQS_ENUM_TIMEOUT_S, session=session)
    joins = "all" if not sitelink_nodes else "+".join(str(i) for i in sorted(sitelink_nodes))
    out = []
    for row in rows:
        iris = [value_of(row, f"p{i}") or "" for i in range(1, hops + 1)]
        if not all(p.startswith(_WDT) for p in iris):
            continue
        pids = [p[len(_WDT):] for p in iris]
        if relgraph.unaskable(pids) or doubles_back(pids):
            continue
        end = props.get(pids[-1]) if props else None
        # The same usable-relation test `relgraph` applies, so a Fandom id is never a terminal.
        if literal and not (end is not None and end.datatype in relgraph.LITERAL_DTS):
            continue
        dt = end.datatype if end is not None else ""
        out.append(Metapath(
            relations=">".join(pids), head_class=heads[0].head_class,
            support=int(value_of(row, "support") or 0), heads=int(value_of(row, "heads") or 0),
            answers=int(value_of(row, "answers") or 0),
            terminal_dt=dt if literal else "",
            sampled_heads=len(heads), measured_at=stamp, sitelinks=joins,
        ))
    return out


def batches(heads: Sequence[Head], size: int = HEAD_BATCH) -> Iterable[list[Head]]:
    """One class' heads at a time, so the head class is known from the batch, never grouped on."""
    by_class: dict[str, list[Head]] = {}
    for h in heads:
        by_class.setdefault(h.head_class, []).append(h)
    for group in by_class.values():
        for i in range(0, len(group), size):
            yield group[i:i + size]


# --- stage 3: the aggregation -------------------------------------------------
def merge(old: Metapath, new: Metapath) -> Metapath:
    """Two rows on one path added, the two counts that cannot be summed being named instead."""
    return Metapath(
        relations=new.relations,
        # A fold over head classes belongs to no one class and says so, rather than inheriting
        # whichever row arrived first.
        head_class=old.head_class if old.head_class == new.head_class else "",
        support=old.support + new.support, heads=old.heads + new.heads,
        # Distinct answers cannot be summed across strata, since two batches may answer alike.
        answers=max(old.answers, new.answers),
        terminal_dt=old.terminal_dt or new.terminal_dt,
        sampled_heads=old.sampled_heads + new.sampled_heads,
        measured_at=max(old.measured_at, new.measured_at),
        # Two counts of one path under different article joins are one optimistic count, and the
        # row has to say so rather than inherit whichever arrived first.
        sitelinks=old.sitelinks if old.sitelinks == new.sitelinks else "mixed",
    )


def aggregate(rows: Iterable[Metapath], *, by_class: bool = True) -> list[Metapath]:
    """Every batch's rows summed per (path, head class), the batches being disjoint head sets."""
    acc: dict[tuple[str, str], Metapath] = {}
    for m in rows:
        # Re-checked here and not only at walk time, so a table that grew takes effect on a `count`
        # rather than needing the whole walk again — see "Conventions & gotchas".
        if relgraph.unaskable(m.pids) or doubles_back(m.pids):
            continue
        key = (m.relations, m.head_class if by_class else "")
        old = acc.get(key)
        acc[key] = m if old is None else merge(old, m)
    return sorted(acc.values(), key=lambda m: -m.answers)


def heads_walked(rows: Iterable[Metapath]) -> dict[tuple[str, int], int]:
    """How many heads each class was really asked at each depth, which no single row can say —
    `sampled_heads` sums only the batches the path itself turned up in.
    """
    walked: dict[tuple[str, int], int] = {}
    for m in rows:
        key = (m.head_class, m.n_hops)
        walked[key] = max(walked.get(key, 0), m.sampled_heads)
    return walked


def project_heads(strata: Iterable[Metapath], extents: dict[str, int],
                  walked: dict[tuple[str, int], int]) -> float:
    """The whole-graph head count one path's strata project to, each class' observed rate scaled by
    the population it was drawn from — an estimate, and the only entry count a deep path has.
    """
    total = 0.0
    for m in strata:
        asked = walked.get((m.head_class, m.n_hops), 0)
        extent = extents.get(m.head_class, 0)
        if asked and extent:
            total += (m.heads / asked) * extent
    return total


@dataclass(frozen=True)
class Gates:
    """The three observed gates, so a beam extends only what a `count` would have kept."""

    min_support: int = MIN_SUPPORT
    max_fanout: float = MAX_FANOUT
    min_answer_rate: float = MIN_ANSWER_RATE

    def keeps(self, m: Metapath) -> bool:
        return (m.support >= self.min_support and m.fanout <= self.max_fanout
                and m.answer_rate >= self.min_answer_rate)


def frontier(rows: Iterable[Metapath], *, beam: int = BEAM,
             gates: Gates | None = None) -> list[tuple[str, ...]]:
    """The paths one class carries into the next level, ranked the way the board itself ranks."""
    gate = gates or Gates()
    # A literal terminal ends the path, so only an entity one can be extended.
    kept = [m for m in aggregate(rows) if not m.terminal_dt and gate.keeps(m)]
    kept.sort(key=lambda m: (-m.answers, -m.heads))
    return [m.pids for m in (kept[:beam] if beam else kept)]


def has_support(min_support: int = MIN_SUPPORT,
                path: Path = METAPATHS_CSV) -> Callable[[dict], bool]:
    """A `top_skeletons(keep=)` row predicate, so mined support RESTRICTS the ranking and never
    rewrites it — the composition order this file's mining does not get to change.
    """
    counts: dict[tuple[str, ...], int] = {}
    for m in load_metapaths(path):
        counts[m.pids] = counts.get(m.pids, 0) + m.support
    print(f"[metapath] {sum(1 for v in counts.values() if v >= min_support):,} paths with "
          f">= {min_support:,} observations", file=sys.stderr, flush=True)
    return lambda row: counts.get(tuple(row["relations"].split(">")), 0) >= min_support


# --- persistence --------------------------------------------------------------
def _coerce(name: str, raw: str, cls: type) -> object:
    kind = cls.__annotations__[name]
    return int(raw or 0) if kind == "int" else raw


def save_heads(heads: Sequence[Head], path: Path = HEADS_CSV) -> int:
    return relgraph.write_rows(path, (asdict(h) for h in heads), list(_HEAD_FIELDS))


def load_heads(path: Path = HEADS_CSV) -> list[Head]:
    if not path.exists():
        return []
    with relgraph._open_r(path) as fh:
        return [Head(**{n: r.get(n, "") for n in _HEAD_FIELDS}) for r in csv.DictReader(fh)]


def _migrate_header(path: Path) -> None:
    """Rewrite a file written before a column was added, so an append cannot misalign its rows."""
    with path.open(encoding="utf-8", newline="") as fh:
        if next(csv.reader(fh), []) == list(_PATH_FIELDS):
            return
    relgraph.write_rows(path, (asdict(m) for m in load_metapaths(path)), list(_PATH_FIELDS))


def append_metapaths(rows: Sequence[Metapath], path: Path) -> None:
    """Append one batch's rows and flush, so a walltime kill loses at most that batch."""
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not new:
        _migrate_header(path)
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(_PATH_FIELDS))
        if new:
            writer.writeheader()
        for m in rows:
            writer.writerow(asdict(m))
        fh.flush()


def iter_metapaths(path: Path = METAPATHS_CSV) -> Iterator[Metapath]:
    """One file yielded row by row, so a reader that only folds rows never holds it at once."""
    if not path.exists():
        return
    with relgraph._open_r(path) as fh:
        for r in csv.DictReader(fh):
            yield Metapath(**{n: _coerce(n, r.get(n, ""), Metapath)  # type: ignore[arg-type]
                              for n in _PATH_FIELDS})


def load_metapaths(path: Path = METAPATHS_CSV) -> list[Metapath]:
    return list(iter_metapaths(path))


def iter_all_edges(root: Path | None = None) -> Iterator[Metapath]:
    """Every part file streamed as one sequence, the batches being disjoint so none supersedes."""
    base = root or relgraph.RELGRAPH_DIR
    for path in sorted(base.glob(EDGE_GLOB)):
        yield from iter_metapaths(path)


def load_all_edges(root: Path | None = None) -> list[Metapath]:
    return list(iter_all_edges(root))


def _walk(job: tuple[list[Head], int, bool, tuple[tuple[str, ...], ...],
                     tuple[int, ...]]) -> list[Metapath]:
    """One batch on a worker thread, an endpoint failure costing that batch and nothing else."""
    heads, hops, literal, prefixes, sitelink_nodes = job
    if not hasattr(_LOCAL, "session"):
        _LOCAL.session = requests.Session()
        _LOCAL.props = relgraph.load_properties()
    try:
        return walk_batch(heads, hops, literal=literal, session=_LOCAL.session,
                          props=_LOCAL.props, prefixes=prefixes, sitelink_nodes=sitelink_nodes)
    except Exception as exc:  # noqa: BLE001 — a failed batch is a gap in a sample, not an abort
        print(f"[metapath] batch failed at {hops} hops: {type(exc).__name__}: {exc}",
              file=sys.stderr, flush=True)
        return []


def class_batches(heads: Sequence[Head], size: int = HEAD_BATCH) -> dict[str, list[list[Head]]]:
    """One class' batches under its own key, since the beam is carried per head class."""
    out: dict[str, list[list[Head]]] = {}
    for batch in batches(heads, size):
        out.setdefault(batch[0].head_class, []).append(batch)
    return out


def levels_done_from(rows: Iterable[Metapath]) -> dict[str, int]:
    """The deepest level each head class already holds, a walk that stopped mid-level leaving its
    classes at different depths and a file-wide maximum silently dropping the ones behind.
    """
    done: dict[str, int] = {}
    for m in rows:
        if m.n_hops > done.get(m.head_class, 0):
            done[m.head_class] = m.n_hops
    return done


def levels_done(path: Path) -> dict[str, int]:
    """`levels_done_from` over a part file, the resume's view of where each class got to."""
    return levels_done_from(load_metapaths(path))


def seed_frontiers(path: Path, classes: Iterable[str], *, hops: int, beam: int,
                   gates: Gates | None = None) -> dict[str, list[tuple[str, ...]]]:
    """A resumed run's beam, read back off the level the part file already recorded."""
    rows = [m for m in load_metapaths(path) if m.n_hops == hops]
    by: dict[str, list[Metapath]] = {}
    for m in rows:
        by.setdefault(m.head_class, []).append(m)
    return {c: frontier(by.get(c, []), beam=beam, gates=gates) for c in classes}


def prefix_chunks(prefixes: Sequence[tuple[str, ...]],
                  size: int = PREFIX_CHUNK) -> list[tuple[tuple[str, ...], ...]]:
    """A level's beam split across queries, since one VALUES block of it overruns the endpoint."""
    if not prefixes:
        return [()]
    step = size or len(prefixes)
    return [tuple(prefixes[i:i + step]) for i in range(0, len(prefixes), step)]


def level_sitelinks(hops: int, strict_hops: int = STRICT_HOPS,
                    prune_hops: int = PRUNE_HOPS) -> tuple[int, ...]:
    """Which nodes a level asks for an article on — every one, except in the single band where the
    join count still outweighs what filtering every node prunes away.
    """
    return (hops,) if strict_hops < hops <= prune_hops else ()


def run_walk(heads: Sequence[Head], out: Path, *, hops: int, workers: int = 1,
             max_seconds: float = 0.0, free_hops: int = FREE_HOPS, beam: int = BEAM,
             chunk: int = PREFIX_CHUNK, strict_hops: int = STRICT_HOPS,
             deep_batch: int = DEEP_BATCH, gates: Gates | None = None,
             resume: bool = False) -> int:
    """Every depth from 1 to `hops`, unbound while that is affordable and a per-class beam past it,
    entity and literal terminals alike, appended as they land.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    start = time.time()
    groups = class_batches(heads)
    gate = gates or Gates()
    # Each class resumes off ITS OWN deepest level, never the file's, since a run that stopped
    # mid-level left some classes a level behind and a global maximum drops those for good.
    prior = load_metapaths(out) if resume else []
    done = levels_done_from(prior)
    at_level: dict[str, list[Metapath]] = {}
    for m in prior:
        if m.n_hops == done[m.head_class]:
            at_level.setdefault(m.head_class, []).append(m)
    frontiers = {c: frontier(at_level.get(c, []), beam=beam, gates=gate)
                 for c, d in done.items() if d >= free_hops}
    if done:
        print(f"[metapath] resuming {len(done):,} classes past depths "
              f"{min(done.values())}-{max(done.values())} with "
              f"{sum(len(v) for v in frontiers.values()):,} prefixes", file=sys.stderr, flush=True)
    n = 0
    with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
        for k in range(max(min(done.values(), default=0) + 1, 1), hops + 1):
            nodes = level_sitelinks(k, strict_hops)
            sized = groups if k <= strict_hops else class_batches(heads, deep_batch)
            jobs = [(batch, k, lit, pre, nodes)
                    for cls, cbatches in sorted(sized.items())
                    if done.get(cls, 0) < k and (k <= free_hops or frontiers.get(cls))
                    for pre in (prefix_chunks(frontiers.get(cls, ()), chunk)
                                if k > free_hops else [()])
                    for batch in cbatches
                    for lit in (False, True)]
            if not jobs:
                # A class dead-ending at k does not mean the shard is done: another class may
                # already be past k and still have levels left, so skip ahead rather than stop.
                print(f"[metapath] no class carries a beam into depth {k}, skipping",
                      file=sys.stderr, flush=True)
                continue
            level: dict[str, list[Metapath]] = {}
            left = Counter(j[0][0].head_class for j in jobs)
            futures = {pool.submit(_walk, j): j for j in jobs}
            stop = False
            for i, fut in enumerate(as_completed(futures), 1):
                rows = fut.result()
                cls = futures[fut][0][0].head_class
                level.setdefault(cls, []).extend(rows)
                left[cls] -= 1
                # A class lands whole or not at all: `aggregate` sums support over batches it takes
                # to be disjoint, so a half-written class would read as a finished one on resume
                # and carry an under-counted support into the gates.
                if not left[cls]:
                    append_metapaths(level[cls], out)
                    n += len(level[cls])
                print(f"[metapath] depth {k} ({i:,}/{len(jobs):,}) +{len(rows):,} paths, "
                      f"{n:,} committed", file=sys.stderr, flush=True)
                if max_seconds and time.time() - start > max_seconds:
                    print(f"[metapath] stopping at --max-seconds with {len(jobs) - i:,} batches "
                          f"left at depth {k}; {sum(1 for c in left.values() if c):,} part-walked "
                          f"classes are DISCARDED and a --resume rewalks them",
                          file=sys.stderr, flush=True)
                    for pending in futures:
                        pending.cancel()
                    stop = True
                    break
            frontiers.update({cls: frontier(rows, beam=beam, gates=gate)
                              for cls, rows in level.items() if not left[cls]})
            done.update({cls: k for cls in level if not left[cls]})
            if stop:
                break
            print(f"[metapath] depth {k} done: {sum(len(v) for v in frontiers.values()):,} "
                  f"prefixes over {sum(1 for v in frontiers.values() if v):,} classes carry on",
                  file=sys.stderr, flush=True)
    return n


def class_labels(path: Path | None = None) -> dict[str, str]:
    """Head-class names, so two rows on one path are told apart by the pool they were seen in."""
    src = path or relgraph.RELGRAPH_DIR / "class_labels.csv"
    if not src.exists():
        return {}
    with relgraph._open_r(src) as fh:
        return {r["qid"]: r["label"] for r in csv.DictReader(fh)}


def print_table(rows: Sequence[Metapath], labels: dict[str, str], limit: int = 25,
                classes: dict[str, str] | None = None) -> None:
    """The best-answered paths, every count being an observation rather than a class product."""
    print(f"{'answers':>8} {'heads':>7} {'cover':>6} {'fan':>5} {'shape':<8} head class / path")
    for m in rows[:limit]:
        names = " > ".join(labels.get(p, p) for p in m.pids)
        head = (classes or {}).get(m.head_class, m.head_class)
        print(f"{m.answers:>8,} {m.heads:>7,} {m.head_rate:>6.2f} {m.fanout:>5.2f} "
              f"{m.shape:<8} [{head}] {names}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["sample", "walk", "count", "top", "extents"])
    ap.add_argument("--n", type=int, default=50_000, help="heads to draw in total")
    ap.add_argument("--classes", type=int, default=100, help="head classes to stratify over")
    ap.add_argument("--class-file", type=Path, default=None,
                    help="a file of class QIDs, one per line, to stratify over instead of the "
                         "largest --classes")
    ap.add_argument("--stratify", choices=["class"], default="class",
                    help="how heads are drawn, class being free of the popularity axis entirely")
    ap.add_argument("--hops", type=int, default=2, help="how deep the walk goes")
    ap.add_argument("--free-hops", type=int, default=FREE_HOPS,
                    help="depths walked with every predicate unbound, the beam taking over past it")
    ap.add_argument("--beam", type=int, default=BEAM,
                    help="paths carried into the next level per head class, 0 for all of them")
    ap.add_argument("--strict-hops", type=int, default=STRICT_HOPS,
                    help="deepest level asking every node for an article, the terminal alone past "
                         "it")
    ap.add_argument("--deep-batch", type=int, default=DEEP_BATCH,
                    help="heads per query past --strict-hops")
    ap.add_argument("--prefix-chunk", type=int, default=PREFIX_CHUNK,
                    help="prefixes per query, 0 to put a whole level's beam in one VALUES block")
    ap.add_argument("--resume", action="store_true",
                    help="carry on from the deepest level the part file already holds")
    ap.add_argument("--limit", type=int, default=0, help="batches to walk, 0 for all of them")
    ap.add_argument("--workers", type=int, default=1, help="concurrent queries, 8 not 32 here")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--edges", type=Path, default=None,
                    help="directory of walk part files to aggregate, defaulting to data/relgraph/")
    ap.add_argument("--heads", type=Path, default=HEADS_CSV,
                    help="the sampled heads the walk reads, so a smoke run needs no live draw")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--max-seconds", type=float, default=0.0)
    ap.add_argument("--min-support", type=int, default=MIN_SUPPORT)
    ap.add_argument("--max-fanout", type=float, default=MAX_FANOUT,
                    help="values per head past which no single gold exists")
    ap.add_argument("--min-answer-rate", type=float, default=MIN_ANSWER_RATE,
                    help="distinct answers per head under which the answer axis has collapsed")
    args = ap.parse_args()

    if args.stage == "sample":
        sizes = relgraph.load_classes()
        if not sizes:
            sys.exit(f"no class sizes at {relgraph.CLASSES_CSV}; run relgraph's class pass first")
        if args.class_file:
            # An explicit list replaces the size ranking, e.g. to aim a draw at the tail's classes.
            wanted = {ln.split(",")[0].strip() for ln in args.class_file.read_text().splitlines()}
            sizes = {q: max(n, MIN_CLASS_SIZE) for q, n in sizes.items() if q in wanted}
            args.classes = len(sizes)
        heads = draw_heads(sizes, n_classes=args.classes, workers=args.workers,
                           per_class=max(1, args.n // max(args.classes, 1)))
        print(f"wrote {save_heads(heads, args.out or HEADS_CSV):,} heads over "
              f"{len({h.head_class for h in heads}):,} classes -> {args.out or HEADS_CSV}")
        return

    if args.stage == "extents":
        drawn = load_heads(args.heads)
        if not drawn:
            sys.exit(f"no heads at {args.heads}; nothing to measure an extent for")
        extents = draw_extents(sorted({h.head_class for h in drawn}), workers=args.workers)
        out = args.out or CLASS_EXTENTS_CSV
        print(f"wrote {save_extents(extents, out):,} class extents -> {out}")
        return

    if args.stage == "walk":
        heads = load_heads(args.heads)
        if args.free_hops >= args.hops and args.hops > FREE_HOPS:
            print(f"[metapath] --free-hops {args.free_hops} leaves nothing for the beam; an "
                  f"unbound walk past {FREE_HOPS} hops does not return", file=sys.stderr)
        if not heads:
            sys.exit(f"no heads at {args.heads}; run "
                     f"`python -m comptail.data.metapath sample` first")
        # Striding the CLASSES, so every shard walks a whole class rather than a slice of one.
        classes = sorted({h.head_class for h in heads})[args.shard::args.of]
        mine = [h for h in heads if h.head_class in set(classes)]
        if args.limit:
            mine = mine[:args.limit * HEAD_BATCH]
        out = args.out or (EDGES_CSV if args.of <= 1
                           else relgraph.RELGRAPH_DIR / f"metapath_edges.part-{args.shard}.csv")
        print(f"[metapath] {len(mine):,} heads over {len(classes):,} classes, "
              f"shard {args.shard + 1}/{args.of} -> {out}", file=sys.stderr, flush=True)
        n = run_walk(mine, out, hops=args.hops, workers=args.workers,
                     max_seconds=args.max_seconds, free_hops=args.free_hops, beam=args.beam,
                     chunk=args.prefix_chunk, strict_hops=args.strict_hops,
                     deep_batch=args.deep_batch,
                     gates=Gates(args.min_support, args.max_fanout, args.min_answer_rate),
                     resume=args.resume)
        print(f"wrote {n:,} observed paths -> {out}")
        return

    if args.stage == "count":
        rows = aggregate(iter_all_edges(args.edges))
        gates = Gates(args.min_support, args.max_fanout, args.min_answer_rate)
        kept = [m for m in rows if gates.keeps(m)]
        out = args.out or METAPATHS_CSV
        relgraph.write_rows(out, (asdict(m) for m in kept), list(_PATH_FIELDS))
        shapes = Counter(m.shape for m in kept)
        print(f"wrote {len(kept):,} of {len(rows):,} paths at >= {args.min_support:,} "
              f"observations, fanout <= {args.max_fanout:g}, answers/head >= "
              f"{args.min_answer_rate:g} -> {out}")
        for shape, n in shapes.most_common():
            print(f"  {shape:<10} {n:>8,}")
        return

    rows = load_metapaths(args.out or METAPATHS_CSV)
    labels = {p.pid: p.label for p in relgraph.load_properties().values()}
    print_table([m for m in rows if m.support >= args.min_support], labels, args.limit or 25,
                class_labels())


if __name__ == "__main__":
    main()
