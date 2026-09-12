"""The relgraph estimate recomputed live for any chain the browser asks about, so a candidate can
be composed interactively instead of being looked up in the 134 MB skeleton file.
"""

from __future__ import annotations

import csv
import statistics
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import requests

# The freq/eval join is the package's, in `analysis/` where the architectural rule puts it; this
# app only asks for it.
from comptail.analysis.curves import BOTH as BOTH
from comptail.analysis.curves import P_MAX as P_MAX
from comptail.analysis.curves import P_MIN as P_MIN
from comptail.analysis.curves import P_STEP as P_STEP
from comptail.analysis.curves import ZERO_MODES as ZERO_MODES
from comptail.analysis.curves import available_runs as available_runs
from comptail.analysis.curves import curve as curve
from comptail.analysis.curves import load_run as load_run
from comptail.analysis.curves import measures_for as measures_for
from comptail.config import (
    CACHE_DIR,
    DATA_DIR,
    PAGEVIEWS_AGENT,
    PAGEVIEWS_END,
    PAGEVIEWS_FALLBACK_AGENTS,
    PAGEVIEWS_OFFLINE,
    PAGEVIEWS_PROJECT,
    PAGEVIEWS_START,
)
from comptail.data import metapath, pargraph, parmeasure, relgraph, screen
from comptail.data.chains import CHAIN_SPECS, ChainSpec
from comptail.data.chains import KEEPABLE as KEEPABLE
from comptail.data.chains import build_pool as build_pool
from comptail.data.split import dump_multihop_items
from comptail.data.graphs import Combinator

# The measurement itself lives in the package so the batch CLI and this app write one file the same
# way, and the redundant aliases re-export it under the names the app and its tests already use.
from comptail.data.measure import MEASURED_CSV as MEASURED_CSV
from comptail.data.measure import Measurement as Measurement
from comptail.data.measure import append_measurement as append_measurement
from comptail.data.measure import load_all_measurements as load_all_measurements
from comptail.data.measure import load_measurements as load_measurements
from comptail.data.measure import measure_chain as measure_chain
from comptail.data.measure import save_measurements as save_measurements
from comptail.data.measure import seconds_by_hops as seconds_by_hops
from comptail.data.metapath import Gates, Metapath

# The combination's own measurement, re-exported for the same reason the chain one is.
from comptail.data.parmeasure import ParallelMeasurement as ParallelMeasurement
from comptail.data.parmeasure import append_parallel as append_parallel
from comptail.data.parmeasure import load_all_parallel as load_all_parallel
from comptail.data.parmeasure import measure_parallel as measure_parallel
from comptail.data.paths import freq_table_base, items_path
from comptail.data.progress import PhaseReporter, noop

# The estimate itself is `relgraph.build_skeletons`' arithmetic generalized to any chain length,
# and it lives in the package so the `extend` pass and this app compose one number the same way.
from comptail.data.relgraph import (
    MIN_DISTINCT_OBJECTS,
    MIN_PROPERTY_ROWS,
    MIN_SINGLE_FRAC,
    ChainTerms,
    Property,
    Skeleton,
    reach,
)
from comptail.data.relgraph import chain_rejects as _rejects
from comptail.data.relgraph import estimate_chain as estimate_chain
from comptail.data.screen import TARGET_PER_CELL, load_report
from comptail.data.templated import SCHEMAS
from comptail.freq.cache import CountCache
from comptail.freq.pageviews import (
    PageviewsClient,
    PageviewsOfflineError,
    ZeroOnMiss,
    pageview_title,
)
from comptail.freq.pvtable import build_multihop_table

# Where the class labels the template generator needs are cached, since relgraph writes none.
CLASS_LABELS_CSV = relgraph.RELGRAPH_DIR / "class_labels.csv"
SCREEN_REPORT_CSV = DATA_DIR / "screen_report.csv"
# Rows a ranked scan returns by default, well under the ~1,800 it computes in ~40 ms.
DEFAULT_LIMIT = 60
# How a ranked scan is ordered unless the UI asks otherwise, i.e. by the biggest measured pool.
DEFAULT_SORT = "measured"
# Chain length the UI allows, one past the skeleton file so the app can reach where it cannot.
MAX_HOPS = 8
# Chains drawn for the popularity pass, held at the CLI's default so a row written here is
# comparable with every row already in the report.
SCREEN_SAMPLE_N = 400
# Chains one length's board shows, enough that the head of a length is readable without paging.
LEADERBOARD_LIMIT = 25
# Children one node of the walk graph draws, at the median branching of the gated mined tree.
WALK_BEAM = 6
# How deep the walk graph reaches below its root, the mining itself having gone eight hops.
WALK_DEPTH = 12
# The walk tree's own depth ceiling, independent of the composer's MAX_HOPS: the mining now reaches
# 12 hops and the tree must be able to draw every level it produced.
WALK_MAX_DEPTH = 12
# Properties the root picker offers, ranked, since 632 of them start a mined walk.
WALK_ROOTS = 120
# Nodes one graph draws whatever the beam asks for, a browser laying out more than this being the
# thing that makes an expandable tree unusable.
WALK_MAX_NODES = 400
# Levels drawn ABOVE the root, i.e. the hops that arrive at it, since a walk read forwards alone
# makes you guess what its head is and where a longer chain could have started.
WALK_BACK = 2
# Head classes a node names as where it starts, enough to read "a publisher hop starts at a book"
# without listing every stratum the walk was stratified over.
WALK_ORIGINS = 4
# Rows one page of the whole-walk board holds, since the board ranks every mined path under a root
# and there are 497,473 of them at the forest.
WALK_BOARD_LIMIT = 50
# Bin edges the curves page asks for by default: one per decade, which is what the CLI figure uses.
CURVE_BINS = "decade"
# Items a bin needs before it is drawn, the figure's own floor -- a sparser bin is all interval.
CURVE_MIN_BIN = 10


@dataclass
class Graph(ChainTerms):
    """The estimate's per-property terms plus what only the app reads, precomputed once per server
    process.
    """

    subj_sigs: relgraph.Signature = field(default_factory=dict)
    obj_sigs: relgraph.Signature = field(default_factory=dict)
    class_sizes: dict[str, int] = field(default_factory=dict)
    known: dict[tuple[str, ...], list[dict]] = field(default_factory=dict)
    measured: dict[tuple[str, ...], Measurement] = field(default_factory=dict)
    # Combinations measured for real, keyed on `(legs, combinator)` as `parmeasure` writes them.
    parallel: dict[tuple[str, str], ParallelMeasurement] = field(default_factory=dict)
    # The one-hop pair rendezvous `shapes.py` counted, which is a shortcut and not a substitute.
    rendezvous: dict[tuple[str, str], int] = field(default_factory=dict)


def load() -> Graph:
    """Read the four relgraph csvs and precompute the per-property terms of every estimate."""
    props = relgraph.load_properties()
    subj_sigs, obj_sigs = relgraph.load_signatures()
    class_sizes = relgraph.load_classes()
    graph = Graph.build(props, subj_sigs, obj_sigs, class_sizes, relgraph.load_inverse())
    graph.subj_sigs, graph.obj_sigs, graph.class_sizes = subj_sigs, obj_sigs, class_sizes
    graph.known = known_chains()
    # Every part file too, so a sharded batch run's rows are visible without a merge step.
    graph.measured = load_all_measurements()
    graph.parallel = load_all_parallel()
    graph.rendezvous = pargraph.measured_rendezvous()
    return graph


def chain_detail(g: Graph, pids: list[str]) -> dict:
    """One chain as the UI reads it: the skeleton, its per-hop rows, and any junction that fails."""
    chain = g.chain(pids)
    skel = estimate_chain(g, pids)
    junctions = [
        {"from": a.pid, "to": b.pid,
         "reach": reach(g.obj_fracs[a.pid], g.hits[b.pid]), "reject": r}
        for (a, b), r in zip(zip(chain, chain[1:], strict=False), _rejects(g, chain),
                             strict=True)
    ]
    measured = g.measured.get(tuple(pids))
    return {
        "skeleton": _skel_row(skel),
        "hops": [property_row(g, p) for p in chain],
        "junctions": junctions,
        "known": g.known.get(tuple(pids), []),
        "measured": measurement_row(measured) if measured else None,
        # What the estimate was wrong by here, which is the only honest way to read it elsewhere.
        "ratio": (measured.pool / skel.est_pool
                  if measured and not measured.error and skel.est_pool > 0 else None),
        "can_extend": chain[-1].entity_valued and len(chain) < MAX_HOPS,
    }


# --- ranked scans -------------------------------------------------------------
def leg_extendable(g: Graph, pids: Sequence[str]) -> bool:
    """Whether this leg can still grow, which is what decides whether its verdict is final.

    Every parallel gate judges a leg's TERMINAL, and an entity terminal can be extended into one
    the combinator accepts — so a half-built leg failing a gate is unfinished, not a dead end.
    """
    end = g.props.get(pids[-1]) if pids else None
    return bool(end and end.entity_valued and len(pids) < MAX_HOPS)


@dataclass(frozen=True)
class Branch:
    """The parallel context a ranked scan is run inside, so a candidate hop is offered only where
    the combinator could use it or be extended into using it.
    """

    legs: tuple[tuple[str, ...], ...] = ()
    focus: int = 0
    combinator: Combinator = Combinator.COMPARE

    @property
    def parallel(self) -> bool:
        return len(self.legs) > 1

    def with_leg(self, pids: list[str]) -> list[list[str]]:
        """Every leg with the focused one replaced by this candidate."""
        return [list(pids) if j == self.focus else list(leg)
                for j, leg in enumerate(self.legs)]

    def reject(self, g: Graph, pids: list[str], pools: dict[tuple[str, ...], int]) -> str:
        """Why this candidate leg could not stand beside the others, empty when it can."""
        if not self.parallel:
            return ""
        return pargraph.reject_candidate_leg(
            g, self.combinator, self.with_leg(pids), self.focus, pools, require_pool=False)

    def verdict(self, g: Graph, pids: list[str],
                pools: dict[tuple[str, ...], int]) -> tuple[str, bool]:
        """This candidate's reason and whether it is still only PENDING, i.e. fixable by another
        hop.
        """
        reason = self.reject(g, pids, pools)
        return reason, bool(reason) and leg_extendable(g, pids)

    def waives(self, g: Graph, pids: list[str], reject: str) -> bool:
        """Whether a LINEAR reject is this combinator's requirement rather than a defect.

        `relgraph.reject_hop` drops every multi-valued property, which is exactly what an
        intersection's rendezvous has to be — the carve-out `intersect_leg_pools` makes for the
        same reason, and without it no hop can ever finish an intersect leg.
        """
        if reject != "multi_valued" or self.combinator is not Combinator.INTERSECT:
            return False
        end = g.props.get(pids[-1])
        if end is None or end.single_frac >= pargraph.MAX_INTERSECT_SINGLE_FRAC:
            return False
        # Only the leg's LAST hop may be multi-valued; mid-chain it breaks the gold rule outright.
        return len(pids) < 2 or not estimate_chain(g, pids[:-1]).reject


def branch_from(legs: list[list[str]], focus: int, combinator: str) -> Branch:
    """The scan's parallel context as the URL spells it, defaulting to the plain linear composer."""
    return Branch(legs=tuple(tuple(leg) for leg in legs), focus=focus,
                  combinator=Combinator(combinator or Combinator.COMPARE.value))


def rank_next(
    g: Graph, pids: list[str], *, limit: int = DEFAULT_LIMIT, rejected: bool = False,
    query: str = "", sort: str = DEFAULT_SORT, branch: Branch | None = None,
) -> list[dict]:
    """Every property the chain's tail could compose onto, ranked by the pool it would project."""
    if not g.chain(pids)[-1].entity_valued or len(pids) >= MAX_HOPS:
        return []
    return _rank(g, [pids + [p.pid] for p in _askable_candidates(g, query)], limit, rejected,
                 sort, -1, branch)


def _junction_reach(g: Graph, pids: list[str], at: int) -> float:
    """The reach across the junction the added hop introduced, which is what it contributed."""
    a, b = (pids[-2], pids[-1]) if at == -1 else (pids[0], pids[1])
    return reach(g.obj_fracs[a], g.hits[b])


def rank_prev(
    g: Graph, pids: list[str], *, limit: int = DEFAULT_LIMIT, rejected: bool = False,
    query: str = "", sort: str = DEFAULT_SORT, branch: Branch | None = None,
) -> list[dict]:
    """Every property that could lead INTO the chain's head, which is how a bridge finds its
    heads.
    """
    if len(pids) >= MAX_HOPS:
        return []
    heads = [p for p in _askable_candidates(g, query) if p.entity_valued]
    return _rank(g, [[p.pid] + pids for p in heads], limit, rejected, sort, 0, branch)


def _candidates(g: Graph, query: str) -> list[Property]:
    return _matching(g.usable(), query)


def _askable_candidates(g: Graph, query: str) -> list[Property]:
    """What a ranked scan offers, which is never an unaskable hop — `show rejected` is for chains
    a structural gate refused, not for questions nobody can ask.

    A discouraged-but-askable hop (`P131`) is also left out of an unprompted browse; typing a
    query that matches it is "asking for it", so `_candidates` has already filtered by then and
    `askable` alone applies.
    """
    pool = relgraph.askable(_candidates(g, query))
    return relgraph.suggestable(pool) if not query.strip() else pool


def _matching(props: Iterable[Property], query: str) -> list[Property]:
    """Properties whose label contains the query, or whose pid is exactly it."""
    q = query.strip().lower()
    return [p for p in props if not q or q in p.label.lower() or q == p.pid.lower()]


# The measured pool is the default because `comptail.data.measure` fills the file in bulk; a chain
# nobody has measured yet falls back to `est_pool`, which orders it but is never displayed.
_SORTS = {"measured": lambda r: (r["measured"] is None, -(r["measured"] or 0), -r["est_pool"]),
          "est_pool": lambda r: -r["est_pool"],
          "reach": lambda r: -r["reach"], "objects": lambda r: -r["min_objects"],
          "rows": lambda r: -r["n_rows"], "single": lambda r: -r["single_frac"],
          "label": lambda r: r["label"].lower()}


def _rank(
    g: Graph, chains: list[list[str]], limit: int, rejected: bool, sort: str, at: int,
    branch: Branch | None = None,
) -> list[dict]:
    """Estimate every candidate chain and return the best, each tagged with the hop it added.

    A candidate is judged against the OTHER legs too, so branching restricts the options — but
    only DEAD ENDS are dropped, since a leg whose terminal is still an entity can be extended into
    one the combinator accepts.
    """
    rows = []
    # Hoisted, since building it inside the loop is the quadratic `estimate_parallel` warns about.
    pools = _leg_pools(g, branch.combinator) if branch and branch.parallel else {}
    for pids in chains:
        skel = estimate_chain(g, pids)
        waived = bool(skel.reject) and bool(branch) and branch.waives(g, pids, skel.reject)
        if skel.reject and not waived and not rejected:
            continue
        reason, pending = branch.verdict(g, pids, pools) if branch else ("", False)
        if reason and not pending and not rejected:
            continue
        prop = g.props[pids[at]]
        rows.append({**_skel_row(skel), **{
            "pid": prop.pid, "label": prop.label, "datatype": prop.datatype,
            "single_frac": prop.single_frac, "obj_sitelink_frac": prop.obj_sitelink_frac,
            "n_objects": prop.n_objects, "n_rows": prop.n_rows,
            "reach": _junction_reach(g, pids, at),
            "known": g.known.get(tuple(pids), []),
            "measured": _measured_pool(g, pids),
            "parallel_reject": reason,
            # True when the hop leaves a leg the combinator cannot use YET, so the row is offered
            # as a step towards one rather than as a completion.
            "parallel_pending": pending,
            # True when the linear reject shown beside it is what this combinator asked for.
            "waived": waived,
        }})
    order = _SORTS.get(sort, _SORTS[DEFAULT_SORT])
    # The hops that finish the question lead, and the ones that only grow towards it follow; a
    # single-leg scan has no pending rows, so its ordering is untouched.
    rows.sort(key=lambda r: (r["parallel_pending"], order(r)))
    return rows[:limit]


def _measured_pool(g: Graph, pids: list[str]) -> int | None:
    """The real pool for a candidate, once someone has spent the query on it."""
    m = g.measured.get(tuple(pids))
    return None if m is None or m.error else m.pool


def _skel_row(s: Skeleton) -> dict:
    return {
        "relations": s.relations, "labels": s.labels, "n_hops": s.n_hops,
        "est_pool": s.est_pool, "est_rows": s.est_rows, "reach_min": s.reach_min,
        "single_min": s.single_min, "sitelink_min": s.sitelink_min, "head_rows": s.head_rows,
        "head_class": s.head_class, "min_objects": s.min_objects,
        "terminal_literal": s.terminal_literal, "reject": s.reject,
    }


# --- properties ---------------------------------------------------------------
def property_row(g: Graph, prop: Property) -> dict:
    """One property with the three fractions that decide whether it can carry a hop."""
    return {
        "pid": prop.pid, "label": prop.label, "datatype": prop.datatype,
        "n_rows": prop.n_rows, "n_subjects": prop.n_subjects, "n_objects": prop.n_objects,
        "single_frac": prop.single_frac, "fanout": prop.fanout,
        "subj_sitelink_frac": prop.subj_sitelink_frac,
        "obj_sitelink_frac": prop.obj_sitelink_frac,
        "counted": prop.counted, "entity_valued": prop.entity_valued,
        "head_class": g.head_class.get(prop.pid, ""),
        "flags": property_flags(prop),
    }


def property_flags(prop: Property) -> list[str]:
    """The reasons this property alone would reject any chain it appears in."""
    flags = []
    if relgraph.unaskable_pid(prop.pid):
        flags.append("unaskable")
    if relgraph.discouraged_pid(prop.pid):
        flags.append("discouraged")
    if prop.n_rows < MIN_PROPERTY_ROWS:
        flags.append("thin_property")
    if not prop.counted:
        flags.append("not_measured")
    elif prop.single_frac < MIN_SINGLE_FRAC:
        flags.append("multi_valued")
    if prop.counted and prop.n_objects < MIN_DISTINCT_OBJECTS:
        flags.append("low_diversity")
    return flags


def search_properties(
    g: Graph, query: str, limit: int = 0, usable_only: bool = True, askable: bool = True
) -> dict:
    """Properties matching a label or pid, most-used first, the whole list when `limit` is 0.

    Unaskable relations are counted rather than silently shed, since half of what the graph
    defines is now ruled out and a panel that dropped them would read as a much smaller list. A
    discouraged-but-askable relation (`P131`) is shed the same way on an unqualified browse, and
    reappears the moment a query names it — searching for it IS asking for it.
    """
    pool = _candidates(g, query) if usable_only else _matching(g.props.values(), query)
    hidden = sum(1 for p in pool if relgraph.unaskable_pid(p.pid))
    if askable:
        pool = relgraph.askable(pool)
        if not query.strip():
            pool = relgraph.suggestable(pool)
    rows = sorted(pool, key=lambda p: -p.n_rows)
    return {"rows": [property_row(g, p) for p in (rows[:limit] if limit else rows)],
            "matched": len(rows), "unaskable_hidden": hidden if askable else 0}


def signature(g: Graph, pid: str, side: str, top: int = 12) -> list[dict]:
    """The `P31` class distribution of one side of one property, which is what tells you a
    skeleton is really several pools.
    """
    counts = (g.subj_sigs if side == "subj" else g.obj_sigs).get(pid, {})
    total = sum(counts.values())
    rows = sorted(counts.items(), key=lambda kv: -kv[1])[:top]
    return [{"qid": q, "n": n, "share": n / total if total else 0.0,
             "class_size": g.class_sizes.get(q, 0)} for q, n in rows]


# --- the measurement, which is the estimate's whole point ---------------------
def measurement_row(m: Measurement) -> dict:
    """One measurement as the UI reads it, the estimate's ratio left to the caller."""
    return {**asdict(m), "flags": m.flags}


def combination_row(m: ParallelMeasurement) -> dict:
    """One measured combination as the shape board reads it, its derived numbers included."""
    return {**asdict(m), "pool": m.pool, "survival": m.survival,
            "head_counts": list(m.head_counts)}


# --- the biggest measured pools at every chain length -------------------------
def _stamp(m: Measurement) -> float:
    """A measurement's time as a number, so newest-first sorts beside the numeric keys."""
    try:
        return datetime.fromisoformat(m.measured_at).timestamp()
    except ValueError:
        return 0.0


def _last(x: float) -> float:
    """An unmeasured fraction sorts to the back rather than comparing false against every gate."""
    return x if x == x else float("inf")


_LEADER_SORTS = {
    "pool": lambda m: -m.pool, "heads": lambda m: -m.heads, "rows": lambda m: -m.rows,
    "bridges": lambda m: -m.bridges, "answers": lambda m: -m.answers,
    "concentration": lambda m: _last(m.top5_bridge_share), "recent": lambda m: -_stamp(m),
}


def _chain_labels(g: Graph, pids: tuple[str, ...]) -> list[str]:
    return [g.props[p].label if p in g.props else p for p in pids]


def _parent_pool(g: Graph, pids: tuple[str, ...]) -> int | None:
    """The same chain one hop shorter, whose pool bounds this one from above."""
    return _measured_pool(g, list(pids[:-1])) if len(pids) > 1 else None


def _leader_row(g: Graph, m: Measurement) -> dict:
    """One measured chain as the board reads it, with what the hop before it cost."""
    pids = tuple(m.relations.split(">"))
    parent = _parent_pool(g, pids)
    return {**measurement_row(m), "n_hops": len(pids), "pids": list(pids),
            "labels": _chain_labels(g, pids), "known": g.known.get(pids, []),
            "parent_pool": parent, "retention": m.pool / parent if parent else None}


def _chain_matches(g: Graph, pids: tuple[str, ...], query: str) -> bool:
    """Whether any hop of the chain answers the filter, by pid or by label substring."""
    q = query.strip().lower()
    if not q:
        return True
    return any(q == p.lower() or q in (g.props[p].label.lower() if p in g.props else "")
               for p in pids)


def leaderboard(
    g: Graph, *, limit: int = LEADERBOARD_LIMIT, query: str = "", sort: str = "pool",
    clean: bool = False, hops: int = 0, min_pool: int = 0, askable: bool = True,
) -> dict:
    """The biggest measured pools at every chain length, longest chains first, since the estimate
    cannot rank across lengths and this file can.
    """
    kept: dict[int, list[Measurement]] = {}
    errors: dict[int, int] = {}
    hidden = 0
    discouraged_hidden = 0
    for pids, m in g.measured.items():
        n = len(pids)
        if (hops and n != hops) or not _chain_matches(g, pids, query):
            continue
        # Counted rather than dropped, since 34.8% of what was measured is unaskable and a board
        # that silently shed a third of itself would read as a much thinner file than it is.
        if askable and m.unaskable:
            hidden += 1
            continue
        # A discouraged relation (`P131`) stays measured, but the board that ranks the biggest
        # pools for the taking is exactly the "unprompted" surface it should stay off of; a
        # non-empty query naming it is the one way to ask for it, same as everywhere else.
        if not query.strip() and any(relgraph.discouraged_pid(p) for p in pids):
            discouraged_hidden += 1
            continue
        if m.error:
            errors[n] = errors.get(n, 0) + 1
        elif m.pool >= min_pool and not (clean and m.flags):
            kept.setdefault(n, []).append(m)
    key = _LEADER_SORTS.get(sort, _LEADER_SORTS["pool"])
    groups = []
    for n in sorted(kept, reverse=True):
        rows = sorted(kept[n], key=key)
        pools = [m.pool for m in kept[n]]
        groups.append({
            "n_hops": n, "measured": len(rows), "errors": errors.get(n, 0),
            "best": max(pools), "median": statistics.median(pools),
            "over_target": sum(1 for p in pools if p >= TARGET_PER_CELL),
            "clean": sum(1 for m in kept[n] if not m.flags),
            "rows": [_leader_row(g, m) for m in rows[:limit]],
        })
    # The frontier reads the other way round, shortest first, because it is a decay with depth, and
    # it is drawn from every kept chain rather than from one board's truncated head.
    frontier = []
    for n in sorted(kept):
        best = max(kept[n], key=lambda m: m.pool)
        pids = tuple(best.relations.split(">"))
        frontier.append({"n_hops": n, "best": best.pool, "measured": len(kept[n]),
                         "median": statistics.median(m.pool for m in kept[n]),
                         "relations": best.relations, "pids": list(pids),
                         "labels": _chain_labels(g, pids)})
    return {"groups": groups, "frontier": frontier,
            "matched": sum(g["measured"] for g in groups), "unaskable_hidden": hidden,
            "discouraged_hidden": discouraged_hidden,
            "total": len(g.measured), "sort": sort, "limit": limit}


# --- the mined walks, which OBSERVE a path where the leaderboard measures one --
@dataclass
class Walks:
    """Every mined path indexed as the prefix tree the walk actually built, so a node's children are
    a dict lookup rather than another pass over the part files.
    """

    rows: dict[tuple[str, ...], dict[str, Metapath]] = field(default_factory=dict)
    kids: dict[tuple[str, ...], list[tuple[str, ...]]] = field(default_factory=dict)
    # The same walk indexed by each path MINUS ITS FIRST HOP, which is what lets the tree be read
    # backwards: the hops arriving at a node are the paths one longer whose tail is it.
    leads: dict[tuple[str, ...], list[tuple[str, ...]]] = field(default_factory=dict)
    classes: dict[str, str] = field(default_factory=dict)
    class_rows: dict[str, int] = field(default_factory=dict)
    sizes: dict[str, dict[tuple[str, ...], int]] = field(default_factory=dict)
    walked: dict[tuple[str, int], int] = field(default_factory=dict)
    asked_under: dict[tuple[tuple[str, ...], int], int] = field(default_factory=dict)
    extents: dict[str, int] = field(default_factory=dict)
    loaded_at: str = ""

    def asked(self, pids: tuple[str, ...], head_class: str = "") -> int:
        """Heads that could have shown this path: one class' whole draw, or — folded — the draw of
        every class that walked its PARENT, since past the free levels a class only walks the
        prefixes its own beam carried.
        """
        n_hops = len(pids)
        if head_class:
            return self.walked.get((head_class, n_hops), 0)
        key = (pids[:-1], n_hops)
        hit = self.asked_under.get(key)
        if hit is None:
            walkers = {c for sib in self.kids.get(pids[:-1], ()) for c in self.rows[sib] if c}
            hit = sum(self.walked.get((c, n_hops), 0) for c in walkers)
            self.asked_under[key] = hit
        return hit

    def strata(self, pids: tuple[str, ...], head_class: str = "") -> list[Metapath]:
        """The per-class rows behind a node, which is what a projection scales and a fold hides."""
        return [m for c, m in self.rows.get(pids, {}).items()
                if c and (not head_class or c == head_class)]

    def projected(self, pids: tuple[str, ...], head_class: str = "") -> float:
        """The whole-graph head count this node projects to, 0.0 when no extent has been
        measured.
        """
        return metapath.project_heads(self.strata(pids, head_class), self.extents, self.walked)

    def row(self, pids: Sequence[str], head_class: str = "") -> Metapath | None:
        """One node under one head class, the empty class being the fold over every one of them."""
        return self.rows.get(tuple(pids), {}).get(head_class)

    def children(self, pids: Sequence[str], head_class: str = "") -> list[tuple[str, ...]]:
        """The paths one hop longer that the walk actually observed under this head class."""
        return [k for k in self.kids.get(tuple(pids), ()) if head_class in self.rows[k]]

    def predecessors(self, pids: Sequence[str], head_class: str = "") -> list[tuple[str, ...]]:
        """The paths one hop longer that ARRIVE at this one, i.e. the same walk read backwards."""
        return [k for k in self.leads.get(tuple(pids), ()) if head_class in self.rows[k]]

    def origins(self, pids: Sequence[str], head_class: str = "") -> list[tuple[str, int]]:
        """What kind of entity a path starts at, which is the class its walked heads belong to."""
        strata = [(c, m.heads) for c, m in self.rows.get(tuple(pids), {}).items()
                  if c and (not head_class or c == head_class)]
        return sorted(strata, key=lambda pair: -pair[1])

    def subtree_sizes(self, head_class: str = "") -> dict[tuple[str, ...], int]:
        """How many mined paths run through each node, memoized per class since it is a whole pass
        over the tree and the page asks for it on every request.
        """
        cached = self.sizes.get(head_class)
        if cached is None:
            cached = {}
            for pids, strata in self.rows.items():
                if head_class not in strata:
                    continue
                for i in range(1, len(pids) + 1):
                    cached[pids[:i]] = cached.get(pids[:i], 0) + 1
            self.sizes[head_class] = cached
        return cached


def _walk_edges(base: Path, on_phase: PhaseReporter | None) -> Iterator[Metapath]:
    """`metapath.iter_all_edges` with a phase per part file, since `aggregate` only folds it."""
    for i, path in enumerate(sorted(base.glob(metapath.EDGE_GLOB))):
        if on_phase:
            on_phase(f"part-{i}")
        yield from metapath.iter_metapaths(path)


def load_walks(root: Path | None = None,
               on_phase: PhaseReporter | None = None) -> Walks:
    """Every walk part file streamed once into the prefix tree, which is why the server does it
    lazily and keeps the result.
    """
    base = root or relgraph.RELGRAPH_DIR
    w = Walks(classes=metapath.class_labels(base / "class_labels.csv"),
              extents=metapath.load_extents(base / "class_extents.csv"),
              loaded_at=datetime.now().isoformat(timespec="seconds"))
    for m in metapath.aggregate(_walk_edges(base, on_phase)):
        w.rows.setdefault(m.pids, {})[m.head_class] = m
        w.class_rows[m.head_class] = w.class_rows.get(m.head_class, 0) + 1
        # A class' draw at one depth is what its most-seen path there sums to, since every batch was
        # asked about every path — a rarer row saw only the batches it turned up in.
        key = (m.head_class, m.n_hops)
        w.walked[key] = max(w.walked.get(key, 0), m.sampled_heads)
    if on_phase:
        on_phase("fold")
    for pids, strata in w.rows.items():
        # The cross-class fold is stored beside the strata under the empty key, since it is the
        # page's default view and folding per request would refold it for every ranked child.
        strata[""] = metapath.aggregate(list(strata.values()), by_class=False)[0]
        w.kids.setdefault(pids[:-1], []).append(pids)
        w.leads.setdefault(pids[1:], []).append(pids)
    return w


_WALK_SORTS = {
    "answers": lambda m: (-m.answers, -m.heads),
    "heads": lambda m: (-m.heads, -m.answers),
    "support": lambda m: (-m.support, -m.heads),
    "fanout": lambda m: (m.fanout, -m.answers),
}


def _walk_key(w: Walks, sort: str, head_class: str,
              sizes: dict[tuple[str, ...], int]) -> Callable[[Metapath], tuple]:
    """The one ranking the beam and the root picker share; the three counts a single row cannot
    carry — coverage, projection, walk beyond — are computed against the index instead.
    """
    if sort == "paths":
        return lambda m: (-sizes.get(m.pids, 0), -m.answers)
    if sort == "projected":
        return lambda m: (-w.projected(m.pids, head_class), -m.answers)
    if sort == "coverage":
        return lambda m: (-_coverage(w, m, head_class), -m.answers)
    return _WALK_SORTS.get(sort, _WALK_SORTS["answers"])


def _coverage(w: Walks, m: Metapath, head_class: str) -> float:
    """The share of the heads that could have shown this path which do."""
    asked = w.asked(m.pids, head_class)
    return m.heads / asked if asked else 0.0


def _walk_row(w: Walks, g: Graph, m: Metapath, head_class: str, gate: Gates,
              sizes: dict[tuple[str, ...], int], *, back: bool = False) -> dict:
    """One mined node as the graph draws it, carrying what this repo already knows about it."""
    pids = m.pids
    measured = g.measured.get(pids)
    labels = _chain_labels(g, pids)
    # A node drawn to the LEFT of the root reads by the hop it PREPENDS, which is its first; drawn
    # by its last, a column of lead-ins would all be labelled with the hop they lead into.
    lead = 0 if back else -1
    return {
        "id": m.relations, "pids": list(pids), "labels": labels, "hop": labels[lead],
        "pid": pids[lead], "n_hops": m.n_hops, "parent": ">".join(pids[:-1]),
        "back": back,
        # What arrives at this path and what the walk says it starts at, which is the half of the
        # tree a forwards-only read leaves you guessing.
        "leads_in": len(w.predecessors(pids, head_class)), "drawn_before": 0,
        "origins": [{"qid": c, "label": w.classes.get(c, c), "heads": n}
                    for c, n in w.origins(pids, head_class)[:WALK_ORIGINS]],
        "support": m.support, "heads": m.heads, "answers": m.answers,
        "sampled_heads": m.sampled_heads, "fanout": m.fanout, "answer_rate": m.answer_rate,
        "head_rate": _coverage(w, m, head_class), "shape": m.shape, "terminal_dt": m.terminal_dt,
        "sitelinks": m.sitelinks, "head_class": m.head_class,
        "strata": sum(1 for k in w.rows[pids] if k), "paths": sizes.get(pids, 0),
        # Three entry counts, and they are not interchangeable: heads observed out of heads walked,
        # the whole-graph projection off that rate, and the exact pool where one was measured.
        "walked": w.asked(pids, head_class), "projected": w.projected(pids, head_class) or None,
        # Past the free levels only the classes whose beam carried the parent walked it at all, so
        # the projection there is a floor over those strata rather than an estimate over the graph.
        "projection_floor": len(pids) > metapath.FREE_HOPS,
        "kept": gate.keeps(m), "children": len(w.children(pids, head_class)), "drawn": 0,
        "pool": measured.pool if measured is not None and not measured.error else None,
        "built": [k["key"] for k in g.known.get(pids, []) if k.get("built")],
    }


def _walk_leads_somewhere(w: Walks, pids: tuple[str, ...], head_class: str, gate: Gates,
                          depth_left: int, *, back: bool = False) -> bool:
    """Whether a node the gates drop still leads to one they keep, since 78 kept paths have a parent
    the gates drop and a tree that hid it would strand them.
    """
    kin = w.predecessors(pids, head_class) if back else w.children(pids, head_class)
    return depth_left > 0 and any(gate.keeps(w.rows[k][head_class]) for k in kin)


def walk_roots(w: Walks, g: Graph, *, head_class: str = "", query: str = "",
               limit: int = 0, sort: str = "answers") -> list[dict]:
    """Every property a mined walk starts at, ranked by how much walk hangs off it, which is what
    the page's property picker offers.
    """
    sizes = w.subtree_sizes(head_class)
    key = _walk_key(w, sort, head_class, sizes)
    found: list[tuple[Metapath, dict]] = []
    for pids in w.kids.get((), ()):
        m = w.rows[pids].get(head_class)
        if m is None or not _chain_matches(g, pids, query):
            continue
        if not query.strip() and relgraph.discouraged_pid(pids[0]):
            continue
        found.append((m, {"pid": pids[0], "label": _chain_labels(g, pids)[0],
                          "paths": sizes.get(pids, 0), "answers": m.answers, "heads": m.heads,
                          "support": m.support, "projected": w.projected(pids, head_class) or None,
                          "children": len(w.children(pids, head_class))}))
    found.sort(key=lambda pair: key(pair[0]))
    rows = [row for _, row in found]
    return rows[:limit] if limit else rows


def walk_classes(w: Walks) -> list[dict]:
    """The head classes the walk was stratified over, since a path's counts are per class and the
    default view folds them.
    """
    rows = [{"qid": qid, "label": w.classes.get(qid, qid), "rows": n}
            for qid, n in w.class_rows.items() if qid]
    return sorted(rows, key=lambda r: -r["rows"])


def walks(
    w: Walks, g: Graph, *, root: Sequence[str] = (), head_class: str = "", depth: int = WALK_DEPTH,
    beam: int = WALK_BEAM, sort: str = "answers", gated: bool = True, query: str = "",
    back: int = WALK_BACK,
) -> dict:
    """The mined walks under one root as a node-link graph, the beam being what keeps a tree whose
    nodes branch six ways at the median readable.
    """
    gate = Gates()
    sizes = w.subtree_sizes(head_class)
    key = _walk_key(w, sort, head_class, sizes)
    base = tuple(root)
    depth = max(1, min(depth, WALK_MAX_DEPTH))
    back = max(0, min(back, WALK_MAX_DEPTH))
    # The picker and the class list travel with a refusal too, or a filter that empties the tree
    # would leave the page with nothing to click its way back out through.
    shell = {
        "root": None, "nodes": [], "links": [], "levels": [], "truncated": 0,
        "before": [], "before_links": [], "back": back,
        "roots": walk_roots(w, g, head_class=head_class, query=query, limit=WALK_ROOTS, sort=sort),
        "classes": walk_classes(w), "sort": sort, "beam": beam, "depth": depth, "gated": gated,
        "head_class": head_class, "paths": len(w.rows), "strata": sum(w.class_rows.values()),
        "extents": len(w.extents), "loaded_at": w.loaded_at,
    }
    if base and w.row(base, head_class) is None:
        return {**shell, "error": f"no mined walk for {'>'.join(base)}"
                + (f" in {w.classes.get(head_class, head_class)}" if head_class else "")}
    nodes: list[dict] = []
    links: list[dict] = []
    levels: list[dict] = []
    truncated = 0
    # The lead-in is drawn first because it shares the node budget: a tree read from a root nobody
    # picked is the one thing this half is for, so it must not be what the cap eats.
    before, before_links, trimmed_back = _walk_back(
        w, g, base, head_class=head_class, gate=gate, key=key, beam=beam, back=back, gated=gated,
        sizes=sizes)
    truncated += trimmed_back
    frontier = [base]
    for step in range(depth):
        nxt: list[tuple[str, ...]] = []
        offered = 0
        # Every candidate this level offers, beam-limited or not — what "what each level offers"
        # reads its stats from, since the beam trims what is DRAWN, not what exists.
        level_kids: list[Metapath] = []
        for prefix in frontier:
            kids = [w.rows[k][head_class] for k in w.children(prefix, head_class)]
            if gated:
                kids = [m for m in kids if gate.keeps(m)
                        or _walk_leads_somewhere(w, m.pids, head_class, gate, depth - step - 1)]
            # The search box narrows the forest's first level, where a root is what it names.
            explicit_root = not base and not step and bool(query.strip())
            if not base and not step:
                kids = [m for m in kids if _chain_matches(g, m.pids, query)]
            # A discouraged hop (`P131`) is suppressed as an unprompted CHILD suggestion at every
            # level, the same "hidden until asked for" rule the property panels apply — unless the
            # query at the root explicitly named it, which is the tree's only way to ask for one.
            if not explicit_root:
                kids = [m for m in kids if not relgraph.discouraged_pid(m.pids[-1])]
            kids.sort(key=key)
            level_kids.extend(kids)
            shown = kids[:beam] if beam else kids
            # The cap is on the whole graph and not the beam, since a wide level reaches it long
            # before a deep one does.
            shown = shown[:max(WALK_MAX_NODES - len(nodes) - len(before), 0)]
            offered += len(kids)
            truncated += len(kids) - len(shown)
            for m in shown:
                nodes.append(_walk_row(w, g, m, head_class, gate, sizes))
                links.append({"source": ">".join(prefix), "target": m.relations,
                              "support": m.support, "heads": m.heads})
                nxt.append(m.pids)
        if level_kids:
            drawn = [n for n in nodes if n["n_hops"] == len(base) + step + 1]
            levels.append({"n_hops": len(base) + step + 1, "drawn": len(drawn), "offered": offered,
                           "kept": sum(1 for m in level_kids if gate.keeps(m)),
                           "best": max(m.answers for m in level_kids),
                           "median": statistics.median(m.heads for m in level_kids),
                           "terminal": sum(1 for m in level_kids if m.terminal_dt)})
        frontier = nxt
    fanned: dict[str, int] = {}
    for link in links:
        fanned[link["source"]] = fanned.get(link["source"], 0) + 1
    # A lead-in edge is counted onto the node it ARRIVES at, so `drawn` stays the forward fan and a
    # node says separately how many of the hops into it the beam had room for.
    fanned_back: dict[str, int] = {}
    for link in before_links:
        fanned_back[link["target"]] = fanned_back.get(link["target"], 0) + 1
    for n in nodes + before:
        n["drawn"] = fanned.get(n["id"], 0)
        n["drawn_before"] = fanned_back.get(n["id"], 0)
    head = w.row(base, head_class)
    root_row = _walk_row(w, g, head, head_class, gate, sizes) if head is not None else None
    if root_row is not None:
        root_row["drawn"] = fanned.get(root_row["id"], 0)
        root_row["drawn_before"] = fanned_back.get(root_row["id"], 0)
    return {
        **shell, "nodes": nodes, "links": links, "levels": levels, "truncated": truncated,
        "before": before, "before_links": before_links, "root": root_row,
    }


def _walk_back(w: Walks, g: Graph, base: tuple[str, ...], *, head_class: str, gate: Gates,
               key: Callable[[Metapath], tuple], beam: int, back: int, gated: bool,
               sizes: dict[tuple[str, ...], int]) -> tuple[list[dict], list[dict], int]:
    """The hops that ARRIVE at the root, expanded by the same beam and gates as its continuations
    so backtracking to a longer chain is one read of the same tree rather than a guess.
    """
    before: list[dict] = []
    links: list[dict] = []
    trimmed = 0
    # The forest view has no root to arrive at, and every 1-hop path is already drawn there.
    frontier = [base] if base and back else []
    for step in range(back):
        nxt: list[tuple[str, ...]] = []
        for tail in frontier:
            kin = [w.rows[k][head_class] for k in w.predecessors(tail, head_class)]
            if gated:
                kin = [m for m in kin if gate.keeps(m)
                       or _walk_leads_somewhere(w, m.pids, head_class, gate, back - step - 1,
                                                back=True)]
            # A discouraged hop is suppressed as an unprompted suggestion in both directions.
            kin = [m for m in kin if not relgraph.discouraged_pid(m.pids[0])]
            kin.sort(key=key)
            shown = kin[:beam] if beam else kin
            shown = shown[:max(WALK_MAX_NODES - len(before), 0)]
            trimmed += len(kin) - len(shown)
            for m in shown:
                before.append(_walk_row(w, g, m, head_class, gate, sizes, back=True))
                links.append({"source": m.relations, "target": ">".join(tail),
                              "support": m.support, "heads": m.heads})
                nxt.append(m.pids)
        frontier = nxt
    return before, links, trimmed


def walk_board(
    w: Walks, g: Graph, *, root: Sequence[str] = (), head_class: str = "", sort: str = "hops",
    gated: bool = True, query: str = "", hops: int = 0, limit: int = WALK_BOARD_LIMIT,
    offset: int = 0,
) -> dict:
    """EVERY mined path under one root, ranked and paged, since the tree draws only what the beam
    had room for and a level of it is not the level that was mined.
    """
    gate = Gates()
    base = tuple(root)
    sizes = w.subtree_sizes(head_class)
    limit = max(1, min(limit, WALK_BOARD_LIMIT))
    rows: list[Metapath] = []
    lengths: dict[int, int] = {}
    hidden = 0
    for pids, strata in w.rows.items():
        # Strictly BELOW the root, the root itself being the thing the tree already draws.
        if len(pids) <= len(base) or pids[:len(base)] != base:
            continue
        m = strata.get(head_class)
        if m is None or (gated and not gate.keeps(m)) or not _chain_matches(g, pids, query):
            continue
        # A discouraged hop stays off an unprompted board the same way it stays out of the tree,
        # and is counted rather than dropped — but only below the root, which was asked for.
        if not query.strip() and any(relgraph.discouraged_pid(pid) for pid in pids[len(base):]):
            hidden += 1
            continue
        # The length histogram is counted before the length filter, or the picker could not say
        # what picking another length would show.
        lengths[m.n_hops] = lengths.get(m.n_hops, 0) + 1
        if not hops or m.n_hops == hops:
            rows.append(m)
    rows.sort(key=_walk_board_key(w, g, sort, head_class, sizes))
    page = rows[offset:offset + limit]
    return {
        "rows": [_walk_row(w, g, m, head_class, gate, sizes) for m in page],
        "total": len(rows), "offset": offset, "limit": limit, "sort": sort, "hops": hops,
        "lengths": [{"n_hops": n, "paths": lengths[n]} for n in sorted(lengths)],
        "discouraged_hidden": hidden, "gated": gated, "head_class": head_class,
        "root": ">".join(base), "extents": len(w.extents),
    }


def _walk_board_key(w: Walks, g: Graph, sort: str, head_class: str,
                    sizes: dict[tuple[str, ...], int]) -> Callable[[Metapath], tuple]:
    """The board's own orderings, which are the tree's plus the two the tree has no use for: the
    chain length it ranks by default, and the pool where one was really counted.
    """
    if sort == "hops":
        return lambda m: (-m.n_hops, -m.answers, -m.heads)
    if sort == "short":
        return lambda m: (m.n_hops, -m.answers, -m.heads)
    if sort == "pool":
        return lambda m: (-_measured_pool_of(g, m.pids), -m.n_hops, -m.answers)
    key = _walk_key(w, sort, head_class, sizes)
    return lambda m: key(m)


def _measured_pool_of(g: Graph, pids: tuple[str, ...]) -> int:
    """A counted pool, an error row and an unmeasured chain all being different things — the last
    two sort together at the back because neither is a number.
    """
    m = g.measured.get(pids)
    return m.pool if m is not None and not m.error else 0


def _measured_pools(g: Graph) -> dict[tuple[str, ...], int]:
    """Every chain measurement that counted something, a pool of 0 being no number to offer."""
    return {k: m.pool for k, m in g.measured.items() if not m.error and m.pool}


def _leg_pools(g: Graph, combinator: Combinator) -> dict[tuple[str, ...], int]:
    """Where a combinator's leg pools come from, which for an intersection cannot be `measured.csv`
    ALONE — see "Conventions & gotchas".

    The intersect source used to be the 1-hop property counts and nothing else, which left every
    leg of two hops or more with no number at all and no way to earn one; a real measurement of
    the leg's own chain is the better number wherever someone has paid for it, so the two sources
    are unioned with a COUNTED measurement winning and `leg_pool_source` saying which each leg got.
    """
    if combinator is Combinator.INTERSECT:
        return {**pargraph.intersect_leg_pools(g), **_measured_pools(g)}
    return _measured_pools(g)


def leg_pool_source(g: Graph, pids: Sequence[str],
                    property_keys: Collection[tuple[str, ...]]) -> str:
    """Which of the three provenances this leg's pool came from, never merged into one column."""
    key = tuple(pids)
    m = g.measured.get(key)
    if m is not None and not m.error and m.pool:
        return "measured"
    return "property" if key in property_keys else ""


def _leg_row(g: Graph, pids: list[str], combo: Combinator, n_legs: int, index: int,
             pools: dict[tuple[str, ...], int],
             property_keys: Collection[tuple[str, ...]] = ()) -> dict:
    """One leg as the composer reads it: what it is, where it ends, and what its role is."""
    end = g.props.get(pids[-1]) if pids else None
    return {
        "relations": ">".join(pids),
        "pids": list(pids),
        "labels": [g.props[p].label if p in g.props else p for p in pids],
        "n_hops": len(pids),
        "measured": _measured_pool(g, list(pids)),
        # The number this combinator's own gates read, which for an intersection may be a bare
        # subject count rather than a four-query measurement — see "Conventions & gotchas".
        "pool": pools.get(tuple(pids)),
        # Empty when nobody has paid for this leg yet, which is a gap the measure button fills and
        # never the same thing as a combinator refusing it.
        "pool_source": leg_pool_source(g, pids, property_keys),
        "terminal": {"pid": end.pid, "label": end.label, "datatype": end.datatype,
                     "single_frac": end.single_frac} if end else None,
        # A join's last leg is the free one, whose head is the answer and so is never named.
        "free": pargraph.is_free_leg(combo, index, n_legs),
        # An entity terminal can still grow, so this leg's verdict is not final yet.
        "extendable": leg_extendable(g, pids),
        # The structural verdict, which is the one a candidate leg can be judged on before anyone
        # has spent a query on it.
        "reject": pargraph.reject_leg(
            g, combo, pids, pools, free=pargraph.is_free_leg(combo, index, n_legs),
            require_pool=False),
        "pool_reject": pargraph.reject_leg(
            g, combo, pids, pools, free=pargraph.is_free_leg(combo, index, n_legs)),
    }


def parallel_template(g: Graph, legs: list[list[str]], combo: Combinator,
                      labels: ClassLabels, order: str = "min") -> dict:
    """The PROVISIONAL surfaces this parallel candidate would be built with, generated rather than
    left as the TODOs a human could not read a question off.
    """
    tmpl = pargraph.parallel_template(
        g, combo, [spec_for(g, pids, labels) for pids in legs], order=order)
    return {
        "question": tmpl.question,
        "combine_q": tmpl.combine_q,
        "combine_note": tmpl.combine_note,
        "order": tmpl.order,
        "generic": list(tmpl.generic),
        "legs": [{"pool": spec.key, "question": spec.question_tmpl,
                  "sub_questions": list(spec.sub_q_tmpls)} for spec in tmpl.legs],
        "questions": [{"label": lab, "question": q} for lab, q in
                      pargraph.template_questions(tmpl)],
        "source": pargraph.template_source(tmpl),
        "valid": tmpl.spec is not None,
    }


def parallel_detail(g: Graph, legs: list[list[str]], combinator: str,
                    labels: ClassLabels | None = None, order: str = "min") -> dict:
    """One candidate parallel question: its per-leg chains, the combination's estimate, the
    question it would ask, and why each combinator is or is not available for these legs.
    """
    combo = Combinator(combinator)
    # Built once per request, since rebuilding a 70K-row pool dict per leg is the same quadratic
    # `estimate_parallel` already hoists its own out of.
    pools = {c: _leg_pools(g, c) for c in Combinator}
    property_keys = set(pargraph.intersect_leg_pools(g)) if combo is Combinator.INTERSECT else set()
    skel = pargraph.estimate_parallel(
        g, combo, legs, g.measured, pools=pools[combo],
        leg_source="property" if combo is Combinator.INTERSECT else "measured",
        # The rendezvous `shapes.py` already counted for a one-hop pair, which the composer used to
        # project over even where the real number was sitting on disk.
        rendezvous=g.rendezvous,
    )
    # A measurement of THIS shape beats every estimate in it, and beats the one-hop pair shortcut.
    measured = g.parallel.get((pargraph.legs_key(legs), combo.value))
    skel = parmeasure.apply(skel, measured)
    rows = [_leg_row(g, pids, combo, len(legs), j, pools[combo], property_keys)
            for j, pids in enumerate(legs)]
    reject = pargraph.reject_pair(g, combo, legs, pools[combo], require_pool=False)
    return {
        "skeleton": {**asdict(skel), "viable": skel.viable},
        "combinator": combo.value,
        "legs": rows,
        # The combination measured for real, which is the one number no arithmetic over the legs
        # can produce; None until someone has spent the query on it.
        "combination": combination_row(measured) if measured else None,
        # The structural verdict on the whole question, which is what the composer restricts on.
        "reject": reject,
        # Whether that verdict is only PENDING — a leg can still grow into one that meets the
        # others, so the question is unfinished rather than impossible.
        "pending": bool(reject) and any(leg["extendable"] for leg in rows),
        "rendezvous": pargraph.reject_rendezvous(g, combo, legs) if len(legs) > 1 else "single_leg",
        "template": parallel_template(g, legs, combo, labels, order) if labels else None,
        # One reason per combinator, so the picker can grey an option and say why.
        "compat": {
            c.value: (
                pargraph.reject_pair(g, c, legs, pools[c], require_pool=False)
                if len(legs) > 1 else "single_leg"
            )
            for c in Combinator
        },
    }


def screen_chain(
    spec: ChainSpec, *, sample_n: int = SCREEN_SAMPLE_N,
    session: requests.Session | None = None, client: PageviewsClient | None = None,
    on_phase: PhaseReporter | None = None,
) -> dict:
    """Run the screener's whole per-candidate pass, pageviews included, and record it in the same
    report the CLI writes so an app-run screen is indistinguishable from a command-line one.
    """
    rep = screen.screen_or_error(spec, sample_n=sample_n, session=session, client=client,
                                 on_phase=on_phase)
    screen.append_report(SCREEN_REPORT_CSV, rep)
    return {**asdict(rep), "failures": list(rep.failures), "passed": rep.passed}


# --- the calibration the projected pool has to be read against ----------------
def known_chains() -> dict[tuple[str, ...], list[dict]]:
    """Pools this repo has already built or screened, as a LIST per relation tuple — one skeleton
    can be several pools, which a head screen splits and the relation tuple cannot.
    """
    out: dict[tuple[str, ...], list[dict]] = {}

    def entry(pids: tuple[str, ...], key: str) -> dict:
        bucket = out.setdefault(pids, [])
        found = next((e for e in bucket if e["key"] == key), None)
        if found is None:
            found = {"key": key, "built": False}
            bucket.append(found)
        return found

    for key, spec in CHAIN_SPECS.items():
        entry(tuple(spec.relations), key)["built"] = True
    for key, rep in load_report(SCREEN_REPORT_CSV).items():
        entry(tuple(rep.relations.split(" -> ")), key).update({
            "screened": True, "pool": rep.pool, "per_cell": rep.per_cell,
            "per_cell_lo": rep.per_cell_lo, "per_cell_hi": rep.per_cell_hi,
            "min_level_gap": rep.min_level_gap, "min_path_median": rep.min_path_median,
            "tail_frac": rep.tail_frac, "zero_pv_frac": rep.zero_pv_frac,
            "top5_bridge_share": rep.top5_bridge_share,
            "colliding_head_frac": rep.colliding_head_frac, "sample_n": rep.sample_n,
            "failures": list(rep.failures), "calibration": rep.calibration,
            "passed": rep.passed and not rep.error, "error": rep.error,
        })
    return out


def calibration(g: Graph) -> list[dict]:
    """Screened pools with both numbers side by side, since the estimate runs orders of magnitude
    low and is an ordering rather than a count.
    """
    rows = []
    for pids, entries in g.known.items():
        if any(p not in g.props for p in pids):
            continue
        est = estimate_chain(g, list(pids)).est_pool
        for known in entries:
            if not known.get("screened") or not known.get("pool"):
                continue
            rows.append({"key": known["key"], "relations": ">".join(pids), "est_pool": est,
                         "pool": known["pool"], "per_cell": known["per_cell"],
                         "ratio": known["pool"] / est if est else float("inf"),
                         "built": known.get("built", False),
                         "calibration": known.get("calibration", False),
                         "passed": known.get("passed", False)})
    # The pools whose realised per-cell count is known come first, since those are the anchors an
    # estimate is read against.
    return sorted(rows, key=lambda r: (not r["calibration"], not r["built"], not r["passed"],
                                       -r["pool"]))


# --- provisional templates ----------------------------------------------------
class ClassLabels:
    """The English class labels the template generator names a head after, cached to disk because
    relgraph writes none.
    """

    def __init__(self, path: Path = CLASS_LABELS_CSV, online: bool = True) -> None:
        self.path = path
        self.online = online
        self.cache: dict[str, str] = {}
        if path.exists():
            with path.open(encoding="utf-8", newline="") as fh:
                self.cache = {r["qid"]: r["label"] for r in csv.DictReader(fh)}

    def resolve(self, qids: list[str]) -> dict[str, str]:
        """Labels for these classes, fetching and caching whatever is missing when online."""
        missing = sorted({q for q in qids if q and q not in self.cache})
        if missing and self.online:
            try:
                self.cache.update(relgraph.fetch_class_labels(missing))
            except Exception as exc:  # noqa: BLE001 — a label is a nicety, not a measurement
                print(f"[webapp] class labels unavailable: {type(exc).__name__}: {exc}")
            else:
                self._save()
        return {q: self.cache.get(q, "") for q in qids if q}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["qid", "label"])
            writer.writeheader()
            writer.writerows({"qid": q, "label": lab} for q, lab in sorted(self.cache.items()))


def spec_for(g: Graph, pids: list[str], labels: ClassLabels) -> ChainSpec:
    """The PROVISIONAL `ChainSpec` a chain would be screened as, never one to build a pool from."""
    skel = estimate_chain(g, pids)
    return relgraph.spec_from_skeleton(
        skel, g.props, labels.resolve([skel.head_class]), g.obj_sigs
    )


def spec_source(spec: ChainSpec) -> str:
    """The spec as the python that would be pasted into `screen._UNBUILT`."""
    lines = [
        "ChainSpec(",
        f"    relations={spec.relations!r},",
        f"    node_names={spec.node_names!r},",
        f"    question_tmpl={spec.question_tmpl!r},",
        "    sub_q_tmpls=(",
        *[f"        {t!r}," for t in spec.sub_q_tmpls],
        "    ),",
    ]
    if spec.prefix_q_tmpls:
        lines += ["    prefix_q_tmpls=(",
                  *[f"        {t!r}," for t in spec.prefix_q_tmpls], "    ),"]
    lines += [f"    reasoning_type={spec.reasoning_type!r},",
              f"    terminal_literal={spec.terminal_literal!r},", ")"]
    return "\n".join(lines)


def _slot(agent: str) -> str:
    return (f"pageviews|{PAGEVIEWS_PROJECT}|all-access|{agent}"
            f"|{PAGEVIEWS_START}-{PAGEVIEWS_END}")


def pageview_axis() -> dict:
    """Which popularity instrument this process reads, and how much of it the local cache holds."""
    index = _slot(PAGEVIEWS_AGENT)
    stocked, others = False, []
    # A fallback slot is a different measurement, so the footer names the ones actually stocked.
    fallbacks = []
    try:
        cache = CountCache(CACHE_DIR / "pageviews.sqlite")
        try:
            stocked = cache.has_prefix(index + "|views|")
            # Naming the slots the cache DOES hold is what makes a mismatched agent visible here
            # rather than as a build that fails on every title.
            others = [s.split("|")[3] for s in cache.index_slots() if s != index]
            fallbacks = [a for a in PAGEVIEWS_FALLBACK_AGENTS
                         if cache.has_prefix(_slot(a) + "|views|")]
        finally:
            cache.close()
    except Exception:  # noqa: BLE001 — a missing cache is a line the footer omits, not a crash
        pass
    return {"agent": PAGEVIEWS_AGENT, "project": PAGEVIEWS_PROJECT,
            "window": f"{PAGEVIEWS_START}-{PAGEVIEWS_END}", "offline": PAGEVIEWS_OFFLINE,
            "stocked": stocked, "other_agents": others, "fallback_agents": fallbacks}


def thresholds() -> dict:
    """The floors every gate in the UI is drawn against."""
    return {
        "min_property_rows": MIN_PROPERTY_ROWS, "min_single_frac": MIN_SINGLE_FRAC,
        "min_distinct_objects": MIN_DISTINCT_OBJECTS, "target_per_cell": TARGET_PER_CELL,
        "max_hops": MAX_HOPS,
    }


# --- building a pool from the composer ----------------------------------------
def registered_specs(pids: Sequence[str]) -> list[ChainSpec]:
    """Every reviewed spec on exactly these relations, which one skeleton can be several of."""
    return [s for s in CHAIN_SPECS.values() if tuple(s.relations) == tuple(pids)]


def is_registered(spec: ChainSpec) -> bool:
    """Whether this spec is the reviewed one in `CHAIN_SPECS` rather than a generated stand-in."""
    return any(s is spec for s in CHAIN_SPECS.values())


def registered_relations(key: str) -> tuple[str, ...] | None:
    """The chain a slug already names, over both pool registries, or None when it is free."""
    spec = CHAIN_SPECS.get(key)
    if spec is not None:
        return tuple(spec.relations)
    schema = SCHEMAS.get(key)
    return (schema.r1_pid, schema.r2_pid) if schema is not None else None


def generic_relations(spec: ChainSpec) -> list[str]:
    """The hops whose phrasing is generated because `relgraph.PHRASINGS` has none for them."""
    return [p for p in spec.relations if p not in relgraph.PHRASINGS]


def build_spec_for(g: Graph, pids: list[str], labels: ClassLabels, key: str = "") -> ChainSpec:
    """The spec a build would run: the reviewed one when the chain is registered, the composer's
    provisional one otherwise.
    """
    known = registered_specs(pids)
    if key:
        chosen = next((s for s in known if s.key == key), None)
        if chosen is None:
            raise ValueError(f"{key!r} is not a registered spec on {'>'.join(pids)}")
        return chosen
    if len(known) > 1:
        names = ", ".join(s.key for s in known)
        raise ValueError(f"{'>'.join(pids)} is {len(known)} pools ({names}), so a build has to "
                         "name one")
    return known[0] if known else spec_for(g, pids, labels)


# Line counts of frozen item files, keyed on size and mtime so a 100k-item pool is read once.
_ITEM_COUNTS: dict[tuple[str, int, int], int] = {}


def count_items(path: Path) -> int:
    """How many items a frozen jsonl holds, cached because the file can be hundreds of MB."""
    stat = path.stat()
    key = (str(path), stat.st_size, int(stat.st_mtime))
    if key not in _ITEM_COUNTS:
        with path.open("rb") as fh:
            _ITEM_COUNTS[key] = sum(1 for line in fh if line.strip())
    return _ITEM_COUNTS[key]


def _repo_relative(path: Path) -> str:
    """A path as the repo reads it, falling back to the absolute one for a root outside it."""
    try:
        return str(path.relative_to(DATA_DIR.parent))
    except ValueError:
        return str(path)


def pool_state(key: str, root: Path | str | None = None) -> dict:
    """What is on disk for a pool slug, since a built split is a file rather than a registry
    entry.
    """
    path = items_path(key, root=root)
    row = {"key": key, "path": _repo_relative(path), "exists": path.exists()}
    if not row["exists"]:
        return row
    stat = path.stat()
    return {**row, "items": count_items(path), "bytes": stat.st_size,
            "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds")}


def build_blockers(g: Graph, pids: list[str], spec: ChainSpec) -> list[dict]:
    """Every reason this build should not simply run, each saying which flag may waive it."""
    out: list[dict] = []
    reject = estimate_chain(g, pids).reject
    if relgraph.fatal_reject(reject):
        out.append({"reason": "rejected", "waiver": "",
                    "detail": f"this chain cannot be enumerated at all: {reject}"})
    elif reject:
        # Waivable because every remaining reason is a PRIOR read off the property table, and the
        # estimate behind it runs 3.6x-75x low in general and ~2,000x low on the human-to-human
        # family — so a gate refusing a chain is a reason to measure it, not to hide it.
        out.append({"reason": "rejected", "waiver": "unviable",
                    "detail": f"the property table's prior refuses this chain: {reject}"})
    if len(spec.relations) < 2:
        out.append({"reason": "single_hop", "waiver": "",
                    "detail": "a one-hop chain composes nothing and cannot state its own hop count "
                              "in a slug"})
    clash = registered_relations(spec.key)
    if clash is not None and clash != tuple(spec.relations):
        out.append({"reason": "slug_taken", "waiver": "",
                    "detail": f"{spec.key} is already the pool {' -> '.join(clash)}, so this build "
                              "would file itself under another chain's name"})
    if not is_registered(spec):
        generic = generic_relations(spec)
        out.append({"reason": "provisional", "waiver": "confirm",
                    "detail": "these templates are GENERATED and unreviewed"
                              + (f", and {len(generic)} hop(s) ({', '.join(generic)}) fall back to "
                                 "the bare phrasing" if generic else "")})
    pool = pool_state(spec.key)
    if pool["exists"]:
        out.append({"reason": "exists", "waiver": "overwrite",
                    "detail": f"{pool['path']} already holds {pool['items']:,} items from "
                              f"{pool['modified']}"})
    return out


# Titles between progress callbacks, matching the pageview table's own interval — a cache probe
# is one sqlite read, so reporting each one would cost more than the probe.
_PROBE_ROWS = 500


def missing_titles(items: Sequence[object], client: PageviewsClient, examples: int = 5,
                   on_row: Callable[[int, int], None] | None = None) -> tuple[int, int, list[str]]:
    """How many of a pool's titles the local pageview cache has never seen, since the popularity
    axis is cache-only and a build should say how big the gap is rather than name one title.
    """
    titles = sorted({pageview_title(node) for item in items
                     for node in item.entity_nodes()})  # type: ignore[attr-defined]
    absent = []
    for n, title in enumerate(titles, start=1):
        if client.cached(title) is None:
            absent.append(title)
        if on_row and n % _PROBE_ROWS == 0:
            on_row(n, len(titles))
    if on_row:
        on_row(len(titles), len(titles))
    return len(absent), len(titles), absent[:examples]


def build_split(
    spec: ChainSpec, *, session: requests.Session | None = None,
    keep: Iterable[str] = (), overwrite: bool = False, root: Path | str | None = None,
    on_phase: PhaseReporter | None = None, zero_missing: bool = False,
) -> dict:
    """Run the templated build for one spec, then its pageview table, so one webapp build leaves
    the whole pipeline a reasoning sweep needs — including `pv_geomean`'s source columns.
    """
    out = items_path(spec.key, root=root)
    if out.exists() and not overwrite:
        raise FileExistsError(f"{spec.key}: {out} already exists")
    phase = on_phase or noop
    build = build_pool(spec, session=session, keep=keep, on_phase=phase)
    freq_rows = 0
    freq_status = "empty"
    freq_note = ""
    freq_missing: tuple[int, int, list[str]] = (0, 0, [])
    # An empty pool is reported rather than written, so a failed build cannot shadow a real one.
    if build.items:
        phase("write", 0, len(build.items))
        dump_multihop_items(build.items, items_path(spec.key, create=True, root=root))
        phase("write", len(build.items), len(build.items))
        # Cache-only: the popularity axis is the local pvdump and nothing about a build may leave
        # this host, so a title the cache has never seen is reported rather than fetched.
        pv_client = ZeroOnMiss() if zero_missing else PageviewsClient()
        try:
            # Counted up front rather than raised on the first one, since "4 of 1,940 titles are
            # not in the cache" is the number that decides what to do and one name is not.
            phase("probe")
            freq_missing = missing_titles(build.items, pv_client,
                                          on_row=lambda d, n: phase("probe", d, n))
            if freq_missing[0] and not zero_missing:
                freq_status = "missing"
            else:
                phase("pageviews", 0, len(build.items))
                freq_df = build_multihop_table(
                    build.items, freq_table_base(spec.key, create=True, root=root), pv_client,
                    on_row=lambda d, n: phase("pageviews", d, n),
                )
                freq_rows = len(freq_df)
                freq_status = "ok_with_zeros" if freq_missing[0] else "ok"
        except PageviewsOfflineError as exc:
            # The items are already on disk, so a missing axis is a warning on a finished build.
            freq_status = "missing"
            freq_note = str(exc)
        finally:
            pv_client.close()
    with_alias, measurable = build.alias_coverage
    return {
        "key": spec.key, "hops": spec.n_hops, "items": len(build.items),
        "rows": build.n_rows, "heads": build.n_heads, "gold": build.n_gold,
        "screens": [asdict(s) for s in build.screens], "lines": build.lines,
        "wrote": bool(build.items), "registered": is_registered(spec),
        "pool": pool_state(spec.key, root=root),
        "alias_coverage": {"with_alias": with_alias, "entities": measurable},
        "freq_rows": freq_rows, "freq_status": freq_status, "freq_note": freq_note,
        "freq_missing": {"titles": freq_missing[0], "of": freq_missing[1],
                         "examples": freq_missing[2]},
        "freq_axis": pageview_axis(),
        "freq_fix": f"python -m comptail.freq.pvtable --split {spec.key}",
        "examples": [{"item_id": i.item_id, "question": i.question, "answer": i.answer.name}
                     for i in build.items[:5]],
    }
