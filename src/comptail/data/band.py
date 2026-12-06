"""The popularity-band screen: whether a candidate chain's items span a target range of pageview
decades, sampled from the graph before any pool is built (see CLAUDE.md's "Popularity band").
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from comptail.config import DATA_DIR, WDQS_ENUM_TIMEOUT_S, WDQS_ENUM_URL
from comptail.data import metapath, relgraph, screen
from comptail.data.chains import ChainSpec, _titles_map_qlever
from comptail.data.paths import freq_table_base, freq_table_path, items_path
from comptail.data.sparql import ENWIKI, PREFIXES, qid_from_uri, run_sparql, value_of
from comptail.data.split import sniff_item_kind
from comptail.freq.pageviews import ZeroOnMiss
from comptail.freq.pvtable import geomean_freq

# The decade window the design wants every split to span, 10^3 to 10^7 inclusive of both ends.
BAND = (3, 6)
# Decades a report carries columns for, covering everything the corpus has ever shown.
DECADES = tuple(range(0, 9))
# Items one split owes each decade of a 10-split design whose bucket budget is 60.
MIN_PER_DECADE = 6
# Chains drawn per candidate, the same order as `screen.py`'s pageview sample.
SAMPLE_N = 400
# Offsets spread across the result so the draw spans the whole chain population, not its head.
SAMPLE_BATCHES = 8
# A shard writes its own part file, since concurrent appends to one csv are not safe on a shared FS.
BAND_CSV = relgraph.RELGRAPH_DIR / "band.csv"
PART_GLOB = "band*.csv"
# Every mined walk edge folded per (path, head class), written once and read by every screen run.
BOARD_CSV = relgraph.RELGRAPH_DIR / "metapath_board.csv"
# Every candidate the screen found and the build shipped, with the question it renders.
PROMOTED_CSV = relgraph.RELGRAPH_DIR / "band_promoted.csv"
# Each relation's own node popularity, the offline prior that orders candidates before a sample.
RELPOP_CSV = relgraph.RELGRAPH_DIR / "relpop.csv"
RELPOP_GLOB = "relpop*.csv"
# Nodes drawn per relation for that prior, enough for a median and a spread but not a distribution.
RELPOP_N = 300
# Past this depth a candidate is joined on its head and terminal articles alone, since ~10 enwiki
# joins push QLever onto its greedy planner and time out — see CLAUDE.md's `STRICT_HOPS` note.
REDUCED_HOPS = 4
# A candidate that answers at all answers in 0.9-25 s, and a timeout is no transient fault, so a
# screen gives up at 25 s without retrying and a resume re-asks every errored row.
SCREEN_TIMEOUT_S = 25.0
SCREEN_RETRIES = 0
# The fallback plan answers in 0.1-1.9 s wherever it answers at all, so it gets a deadline of its
# own rather than the full one — it is a second chance, not a second budget.
FALLBACK_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class BandReport:
    """One candidate's measured popularity profile, as counts rather than as a verdict."""

    key: str
    relations: str
    head_class: str = ""
    n_hops: int = 0
    terminal_literal: bool = False
    pool: int = 0
    # Whether the pool was counted under a reduced article join, which runs 1.5x-2.3x optimistic.
    reduced: bool = False
    # Whether the head-type screen had to be re-asked as a membership test to answer at all.
    head_filter: bool = False
    sampled: int = 0
    titled: int = 0
    valid: int = 0
    uncounted: int = 0
    p05_log: float = float("nan")
    p50_log: float = float("nan")
    p95_log: float = float("nan")
    n_d0: int = 0
    n_d1: int = 0
    n_d2: int = 0
    n_d3: int = 0
    n_d4: int = 0
    n_d5: int = 0
    n_d6: int = 0
    n_d7: int = 0
    n_d8: int = 0
    seconds: float = 0.0
    measured_at: str = ""
    error: str = ""

    @property
    def counts(self) -> dict[int, int]:
        """Sampled chains per `pv_geomean` decade, keyed by the decade's exponent."""
        return {d: int(getattr(self, f"n_d{d}")) for d in DECADES}

    @property
    def span_dex(self) -> float:
        """The sample's own p95-p05 popularity range in orders of magnitude."""
        return self.p95_log - self.p05_log

    def projected(self) -> dict[int, float]:
        """Each decade's sampled share scaled to the measured pool, which is the item count a
        build would land there.
        """
        if not self.valid:
            return {d: float("nan") for d in DECADES}
        return {d: n / self.valid * self.pool for d, n in self.counts.items()}

    def spans(self, band: tuple[int, int] = BAND, floor: int = MIN_PER_DECADE) -> bool:
        """Whether every decade of the window projects at least `floor` items."""
        proj = self.projected()
        return not self.error and all(
            proj[d] >= floor for d in range(band[0], band[1] + 1) if d in proj
        )

    def weakest(self, band: tuple[int, int] = BAND) -> float:
        """The window's thinnest decade, which is what a per-split rectangle is bounded by."""
        proj = self.projected()
        inside = [proj[d] for d in range(band[0], band[1] + 1) if d in proj]
        return min(inside) if inside else float("nan")


_FIELDS = tuple(f.name for f in fields(BandReport))


def counts_from_logs(logs: np.ndarray) -> dict[int, int]:
    """A log10 popularity sample binned into the decade columns a report carries."""
    out = {d: 0 for d in DECADES}
    for d, n in zip(*np.unique(np.floor(logs).astype(int), return_counts=True), strict=True):
        out[int(np.clip(d, DECADES[0], DECADES[-1]))] += int(n)
    return out


def sample_chain_qids(
    spec: ChainSpec, rows_total: int, n: int, session: requests.Session | None = None,
    timeout_s: float = WDQS_ENUM_TIMEOUT_S, retries: int | None = None,
    head_filter: bool = False,
) -> list[tuple[str, ...]]:
    """QIDs for `n` chains drawn across the whole result, selecting EVERY entity node rather than
    only the ones the pattern joins an article on.
    """
    sel = " ".join(f"?n{i}" for i in range(spec.n_entity_nodes))
    per = max(1, -(-n // SAMPLE_BATCHES))
    span = max(rows_total - per, 0)
    where = "\n".join(spec.where_lines(titles=False, head_filter=head_filter))
    out: list[tuple[str, ...]] = []
    for b in range(SAMPLE_BATCHES):
        offset = round(b * span / max(SAMPLE_BATCHES - 1, 1))
        query = (
            f"{PREFIXES}\nSELECT DISTINCT {sel}\nWHERE {{\n{where}\n}}\n"
            f"LIMIT {per} OFFSET {offset}\n"
        )
        extra = {} if retries is None else {"retries": retries}
        for row in run_sparql(
            query, url=WDQS_ENUM_URL, timeout_s=timeout_s, session=session, **extra
        ):
            qids = tuple(
                qid_from_uri(value_of(row, f"n{i}") or "") or "" for i in range(spec.n_entity_nodes)
            )
            out.append(qids)
    return out


def titled_chains(
    chains: Sequence[tuple[str, ...]], session: requests.Session | None = None,
) -> list[tuple[str, ...]]:
    """Each sampled chain as enwiki titles, dropping any chain a node of which has no article —
    which is the same rule a build enforces, so the sample measures the pool a build would ship.
    """
    titles = _titles_map_qlever(sorted({q for chain in chains for q in chain if q}), session)
    out = []
    for chain in chains:
        named = tuple(titles.get(q, ("", ""))[0] for q in chain)
        if all(named):
            out.append(named)
    return out


def counted_pool(
    spec: ChainSpec, session: requests.Session | None, timeout_s: float, retries: int,
) -> tuple[int, bool]:
    """The chain's unambiguous-gold head count, re-asked with the head-type screen as a membership
    test when the leading-triple form cannot answer — the two plans win in opposite regimes, so a
    candidate is given both before it is written off as unmeasurable.
    """
    try:
        return screen.pool_size(spec, session, timeout_s, retries)[1], False
    except Exception:
        if not spec.head_type_include:
            raise
    fallback = min(FALLBACK_TIMEOUT_S, timeout_s)
    return screen.pool_size(spec, session, fallback, retries, head_filter=True)[1], True


def band_report(
    spec: ChainSpec, client: ZeroOnMiss, *, head_class: str = "", sample_n: int = SAMPLE_N,
    session: requests.Session | None = None, pool: int = 0,
    timeout_s: float = SCREEN_TIMEOUT_S, retries: int = SCREEN_RETRIES,
) -> BandReport:
    """One candidate sampled, its nodes' pageviews read from the local dump, and the decade
    histogram of the `pv_geomean` those nodes make.
    """
    started = datetime.now()
    base = dict(
        key=spec.key, relations=">".join(spec.relations), head_class=head_class,
        n_hops=spec.n_hops, terminal_literal=spec.terminal_literal,
        reduced=bool(spec.sitelink_nodes),
    )
    head_filter = False
    try:
        if not pool:
            pool, head_filter = counted_pool(spec, session, timeout_s, retries)
        if not pool:
            return BandReport(**base, seconds=_since(started), measured_at=_now(), error="no_pool")
        chains = sample_chain_qids(spec, pool, sample_n, session, timeout_s, retries,
                                   head_filter=head_filter)
        named = titled_chains(chains, session)
        before = client.uncounted
        frame = screen.pageview_frame(named, client)
        if frame.empty:
            return BandReport(**base, pool=pool, sampled=len(chains), seconds=_since(started),
                              measured_at=_now(), error="no_titles")
        # A head the closed pageview window never counted is a measurement gap, not a rare item.
        valid = frame["pv_node0"] > 0
        logs = np.log10(geomean_freq(frame)[valid].clip(lower=1.0).to_numpy())
        counts = counts_from_logs(logs)
        return BandReport(
            **base, pool=pool, head_filter=head_filter, sampled=len(chains),
            titled=len(named), valid=int(valid.sum()),
            uncounted=client.uncounted - before,
            p05_log=_pct(logs, 5), p50_log=_pct(logs, 50), p95_log=_pct(logs, 95),
            **{f"n_d{d}": counts[d] for d in DECADES},
            seconds=_since(started), measured_at=_now(),
        )
    except Exception as exc:  # noqa: BLE001 - an endpoint failure is a row, never an abort
        return BandReport(**base, pool=pool, seconds=_since(started), measured_at=_now(),
                          error=f"{type(exc).__name__}: {exc}"[:200])


def _pct(logs: np.ndarray, q: float) -> float:
    return float(np.percentile(logs, q)) if len(logs) else float("nan")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _since(started: datetime) -> float:
    return (datetime.now() - started).total_seconds()


# --- the built corpus, read off its frozen tables rather than sampled ---------
def built_report(split: str) -> BandReport:
    """A pool already on disk scored on the same axis as a candidate, so the two rank together."""
    freq = pd.read_csv(freq_table_path(split))
    with items_path(split).open(encoding="utf-8") as fh:
        frozen = {json.loads(line)["item_id"] for line in fh if line.strip()}
    freq = freq[freq.item_id.isin(frozen)]
    head = next((c for c in ("pv_node0", "pv_head") if c in freq.columns), None)
    valid = freq[head] > 0 if head else pd.Series(True, index=freq.index)
    logs = np.log10(geomean_freq(freq)[valid].clip(lower=1.0).to_numpy())
    counts = counts_from_logs(logs)
    return BandReport(
        key=split, relations="", n_hops=split.count("_"), pool=len(freq), sampled=len(freq),
        titled=len(freq), valid=int(valid.sum()),
        p05_log=_pct(logs, 5), p50_log=_pct(logs, 50), p95_log=_pct(logs, 95),
        **{f"n_d{d}": counts[d] for d in DECADES}, measured_at=_now(),
    )


# --- the per-relation prior ---------------------------------------------------
@dataclass(frozen=True)
class RelPop:
    """One relation's node popularity, traversal-weighted the way a chain would meet it."""

    pid: str
    label: str = ""
    n: int = 0
    subj_p50_log: float = float("nan")
    obj_p05_log: float = float("nan")
    obj_p50_log: float = float("nan")
    obj_p95_log: float = float("nan")
    measured_at: str = ""
    error: str = ""


_RELPOP_FIELDS = tuple(f.name for f in fields(RelPop))


def _edge_pattern(pid: str) -> str:
    return (
        f"  ?s wdt:{pid} ?o .\n"
        f"  ?sArticle schema:about ?s ; schema:isPartOf <{ENWIKI}> .\n"
        f"  ?oArticle schema:about ?o ; schema:isPartOf <{ENWIKI}> .\n"
    )


def sitelinked_rows(pid: str, session: requests.Session | None = None) -> int:
    """How many of a relation's rows have an enwiki article at BOTH ends, which is the population
    an offset has to be spread over — a property's own row count overshoots it by up to 100x and
    every batch past the real end comes back empty.
    """
    query = f"{PREFIXES}\nSELECT (COUNT(*) AS ?n)\nWHERE {{\n{_edge_pattern(pid)}}}\n"
    rows = run_sparql(query, url=WDQS_ENUM_URL, timeout_s=WDQS_ENUM_TIMEOUT_S, session=session)
    return int(value_of(rows[0], "n") or 0) if rows else 0


def sample_edges(
    pid: str, rows_total: int, n: int, session: requests.Session | None = None,
) -> list[tuple[str, str]]:
    """`(subject, object)` QIDs for one relation, drawn across its whole extent so the sample is
    traversal-weighted rather than one draw per distinct object.
    """
    per = max(1, -(-n // SAMPLE_BATCHES))
    span = max(rows_total - per, 0)
    out = []
    for b in range(SAMPLE_BATCHES):
        offset = round(b * span / max(SAMPLE_BATCHES - 1, 1))
        query = (
            f"{PREFIXES}\nSELECT ?s ?o\nWHERE {{\n{_edge_pattern(pid)}}}\n"
            f"LIMIT {per} OFFSET {offset}\n"
        )
        for row in run_sparql(
            query, url=WDQS_ENUM_URL, timeout_s=WDQS_ENUM_TIMEOUT_S, session=session
        ):
            subj = qid_from_uri(value_of(row, "s") or "")
            obj = qid_from_uri(value_of(row, "o") or "")
            if subj and obj:
                out.append((subj, obj))
    return out


def relpop_report(
    pid: str, prop: relgraph.Property | None, client: ZeroOnMiss,
    n: int = RELPOP_N, session: requests.Session | None = None,
) -> RelPop:
    """One relation's subject and object popularity, measured on the same instrument as a chain."""
    label = prop.label if prop else ""
    try:
        edges = sample_edges(pid, sitelinked_rows(pid, session), n, session)
        named = titled_chains(edges, session)
        if not named:
            return RelPop(pid=pid, label=label, measured_at=_now(), error="no_titles")
        views = np.array([[client.views(t) for t in pair] for pair in named], dtype=float)
        logs = np.log10(np.maximum(views, 1.0))
        return RelPop(
            pid=pid, label=label, n=len(named),
            subj_p50_log=_pct(logs[:, 0], 50), obj_p05_log=_pct(logs[:, 1], 5),
            obj_p50_log=_pct(logs[:, 1], 50), obj_p95_log=_pct(logs[:, 1], 95),
            measured_at=_now(),
        )
    except Exception as exc:  # noqa: BLE001 - an endpoint failure is a row, never an abort
        return RelPop(pid=pid, label=label, measured_at=_now(),
                      error=f"{type(exc).__name__}: {exc}"[:200])


def relpop_part(shard: int, of: int) -> Path:
    return RELPOP_CSV if of <= 1 else relgraph.RELGRAPH_DIR / f"relpop.part-{shard}.csv"


def load_relpop(root: Path | None = None) -> dict[str, RelPop]:
    """Every relpop part file as one view, a real measurement beating an error row."""
    out: dict[str, RelPop] = {}
    for path in sorted((root or relgraph.RELGRAPH_DIR).glob(RELPOP_GLOB)):
        for row in csv.DictReader(path.open(encoding="utf-8")):
            rep = _relpop_from_row(row)
            old = out.get(rep.pid)
            if old is None or (old.error and not rep.error):
                out[rep.pid] = rep
    return out


def _relpop_from_row(row: dict[str, str]) -> RelPop:
    return RelPop(
        pid=row["pid"], label=row["label"], n=int(row["n"] or 0),
        **{k: float(row[k] or "nan")
           for k in ("subj_p50_log", "obj_p05_log", "obj_p50_log", "obj_p95_log")},
        measured_at=row["measured_at"], error=row["error"],
    )


def literal_pids(props: dict[str, relgraph.Property] | None = None) -> frozenset[str]:
    """The relations whose object is a literal, which carries no node and so no pageview."""
    props = props if props is not None else relgraph.load_properties()
    return frozenset(p for p, prop in props.items() if prop.datatype in relgraph.LITERAL_DTS)


def predicted_center(
    pids: Sequence[str], pops: dict[str, RelPop], literals: frozenset[str] = frozenset()
) -> float:
    """Where a path's `pv_geomean` should sit, its nodes' own median popularities averaged in log
    space exactly as `geomean_freq` averages them — a literal terminal contributing no node at all.
    """
    head = pops.get(pids[0])
    nodes = [head.subj_p50_log if head else float("nan")]
    nodes += [
        pops[p].obj_p50_log if p in pops else float("nan") for p in pids if p not in literals
    ]
    return float(np.mean(nodes))


# --- candidates ---------------------------------------------------------------
def build_board(out: Path = BOARD_CSV, edges: Path | None = None) -> Path:
    """Fold every mined walk edge into one (path, head class) board, the deep candidate source."""
    rows = metapath.aggregate(metapath.load_all_edges(edges))
    frame = pd.DataFrame([
        {
            "relations": m.relations, "head_class": m.head_class, "n_hops": m.n_hops,
            "support": m.support, "heads": m.heads, "answers": m.answers,
            "terminal_dt": m.terminal_dt, "sampled_heads": m.sampled_heads,
            "sitelinks": m.sitelinks, "fanout": m.fanout, "answer_rate": m.answer_rate,
        }
        for m in rows if metapath.Gates().keeps(m)
    ])
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.sort_values(["n_hops", "answers"], ascending=[True, False]).to_csv(out, index=False)
    return out


def prerank(
    frame: pd.DataFrame, pops: dict[str, RelPop], target: float,
    literals: frozenset[str] = frozenset(),
) -> pd.DataFrame:
    """Paths ordered by how near their predicted `pv_geomean` centre sits to the band's middle,
    which is the one thing the mined board's own ranking by answers ignores.
    """
    centre = frame.relations.map(lambda r: predicted_center(r.split(">"), pops, literals))
    scored = frame.assign(centre=centre, miss=(centre - target).abs())
    # An unpredictable path is kept, ranked last, rather than silently dropped.
    return scored.sort_values(["miss", "answers"], ascending=[True, False], na_position="last")


def board_specs(
    hops: int, limit: int, board: Path = BOARD_CSV, *, pops: dict[str, RelPop] | None = None,
    target: float = (BAND[0] + BAND[1] + 1) / 2,
) -> list[tuple[ChainSpec, str]]:
    """The mined board's best paths at one depth as screenable specs, each pinned to its own head
    class the way the walk observed it.
    """
    frame = pd.read_csv(board)
    frame = frame[(frame.n_hops == hops) & frame.head_class.notna()]
    frame = (prerank(frame, pops, target, literal_pids()) if pops
             else frame.sort_values(["answers", "heads"], ascending=False)).head(limit)
    props = relgraph.load_properties()
    labels = relgraph.fetch_class_labels(sorted(set(frame.head_class)))
    out: list[tuple[ChainSpec, str]] = []
    seen: set[str] = set()
    for row in frame.to_dict("records"):
        skel = relgraph.Skeleton(
            relations=row["relations"], labels="", n_hops=int(row["n_hops"]),
            est_rows=0.0, est_pool=0.0, reach_min=0.0, single_min=0.0, sitelink_min=0.0,
            head_rows=int(row["heads"]), head_class=row["head_class"], min_objects=0,
            terminal_literal=str(row["terminal_dt"] or "") in relgraph.LITERAL_DTS,
            reject="",
        )
        try:
            spec = relgraph.spec_from_skeleton(skel, props, labels)
        except (KeyError, ValueError):
            continue
        spec = replace(spec, head_type_include=(row["head_class"],))
        if spec.n_hops > REDUCED_HOPS:
            spec = replace(spec, sitelink_nodes=(0, spec.n_entity_nodes - 1))
        while spec.key in seen:
            spec = replace(spec, node_names=(*spec.node_names[:-1], spec.node_names[-1] + "2"))
        seen.add(spec.key)
        out.append((spec, row["head_class"]))
    return out


# --- promotion: a spanning candidate becomes a built split -------------------
@dataclass(frozen=True)
class Promotion:
    """What a promoted candidate turned into, including the question it actually renders — the
    template is GENERATED and so provisional, and this row is what makes it reviewable after.
    """

    key: str
    relations: str
    n_hops: int
    projected_pool: int = 0
    items: int = 0
    freq_rows: int = 0
    uncounted_titles: int = 0
    question: str = ""
    seconds: float = 0.0
    promoted_at: str = ""
    error: str = ""


_PROMO_FIELDS = tuple(f.name for f in fields(Promotion))


def question_defects(spec: ChainSpec) -> tuple[str, ...]:
    """Why a candidate's GENERATED surface is not shippable, empty meaning it reads cleanly — a
    pool must not be built on an unreviewed template, and the question is baked into items.jsonl,
    so a defect found afterwards costs the whole build.
    """
    out = []
    # A relation this repo declares unanswerable in English cannot be asked about at any depth.
    if bad := sorted({p for p in spec.relations if relgraph.unaskable((p,))}):
        out.append("unaskable:" + ",".join(bad))
    pairs = list(zip(spec.relations, spec.relations[1:], strict=False))
    # A phrase said twice running is a defect only where the RELATIONS do not say it twice, since a
    # hop repeating renders as a phrase repeating by construction.
    ladder = any(a == b for a, b in pairs)
    if not ladder and (repeated := _repeated_phrase(spec.question_tmpl)):
        out.append(f"repeated_phrase:{repeated}")
    return tuple(out)


def _repeated_phrase(question: str, span: int = 3) -> str:
    """An adjacent phrase the template says twice in a row, e.g. "of the office of the office"."""
    words = question.lower().replace("?", "").split()
    for i in range(len(words) - 2 * span + 1):
        if words[i : i + span] == words[i + span : i + 2 * span]:
            return " ".join(words[i : i + 2 * span])
    return ""


def buildable(spec: ChainSpec) -> ChainSpec:
    """The screened spec as a BUILD spec: a reduced article join is a measurement shortcut, and a
    build needs every entity node's title to name it by.
    """
    return replace(spec, sitelink_nodes=())


def promote_candidate(
    spec: ChainSpec, rep: BandReport, session: requests.Session | None = None,
    fresh: bool = False,
) -> Promotion:
    """Enumerate a spanning candidate in full, write its items and its pageview table, so one call
    leaves both halves a design needs.
    """
    from comptail.data.chains import build_pool
    from comptail.data.split import dump_multihop_items
    from comptail.freq.pvtable import build_multihop_table

    started = datetime.now()
    base = dict(key=spec.key, relations=">".join(spec.relations), n_hops=spec.n_hops,
                projected_pool=rep.pool)
    try:
        # Always staged: a mined candidate carries a head-type screen, and the one-query form
        # plans that P31/P279* closure from an unbound ?n0 and dies at the 300 s server cap even
        # at four entity nodes, where the node-count heuristic would not have staged it.
        build = build_pool(buildable(spec), session=session, staged=True)
        if not build.items:
            return Promotion(**base, seconds=_since(started), promoted_at=_now(),
                             error="empty_build")
        dump_multihop_items(build.items, items_path(spec.key, create=True))
        client = ZeroOnMiss()
        try:
            frame = build_multihop_table(
                build.items, freq_table_base(spec.key, create=True), client, fresh=fresh)
        finally:
            client.close()
        return Promotion(
            **base, items=len(build.items), freq_rows=len(frame),
            uncounted_titles=client.uncounted, question=build.items[0].question,
            seconds=_since(started), promoted_at=_now(),
        )
    except Exception as exc:  # noqa: BLE001 - a failed build is a row, never an abort
        return Promotion(**base, seconds=_since(started), promoted_at=_now(),
                         error=f"{type(exc).__name__}: {exc}"[:200])


def load_promotions(path: Path = PROMOTED_CSV) -> dict[str, Promotion]:
    if not path.exists():
        return {}
    out = {}
    for row in csv.DictReader(path.open(encoding="utf-8")):
        out[row["key"]] = Promotion(
            key=row["key"], relations=row["relations"], n_hops=int(row["n_hops"] or 0),
            projected_pool=int(row["projected_pool"] or 0), items=int(row["items"] or 0),
            freq_rows=int(row["freq_rows"] or 0),
            uncounted_titles=int(row["uncounted_titles"] or 0), question=row["question"],
            seconds=float(row["seconds"] or 0), promoted_at=row["promoted_at"],
            error=row["error"],
        )
    return out


def append_promotion(path: Path, promo: Promotion) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(_PROMO_FIELDS))
        if new:
            writer.writeheader()
        writer.writerow(asdict(promo))


def stale_question(key: str, spec: ChainSpec) -> str:
    """The question a built pool would render NOW if it differs from the one on disk, else "" —
    a PHRASINGS fix does not reach a pool already built, since the surface is written into
    items.jsonl at build time.
    """
    path = items_path(key)
    if not path.exists():
        return ""
    with path.open(encoding="utf-8") as fh:
        first = next((line for line in fh if line.strip()), "")
    if not first:
        return ""
    item = json.loads(first)
    rendered = spec.question_tmpl.format(
        **{spec.node_names[0]: item["nodes"][0]["name"],
           **({spec.qualifier_field: item.get("head_qualifier") or ""}
              if spec.qualifier_field else {})}
    )
    return rendered if rendered != item["question"] else ""


def archive_stale_items(key: str) -> Path | None:
    """Move a superseded items file aside rather than deleting it, the way a retired pool's build
    was kept as the one record of what the old surface produced.
    """
    path = items_path(key)
    if not path.exists():
        return None
    out = path.with_suffix(path.suffix + f".stale-{datetime.now():%Y%m%d-%H%M%S}")
    path.rename(out)
    return out


def promotable(
    floor: int = MIN_PER_DECADE, root: Path | None = None, band: tuple[int, int] = BAND,
) -> list[BandReport]:
    """Every sampled candidate that spans the band and is not already a split on disk, strongest
    weakest-decade first.
    """
    built = {s for s, _ in built_splits()}
    done = load_promotions()
    # A build that timed out is a gap, not a verdict, so a rerun re-asks it — but a SURFACE
    # rejection is a judgement about the template and re-deciding it every run is just noise.
    settled = {k for k, p in done.items() if not p.error or p.error.startswith("surface:")}
    out = [
        r for r in load_reports(root).values()
        if r.relations and r.spans(band, floor) and r.key not in built and r.key not in settled
    ]
    return sorted(out, key=lambda r: -r.weakest(band))


def part_path(shard: int, of: int) -> Path:
    return BAND_CSV if of <= 1 else relgraph.RELGRAPH_DIR / f"band.part-{shard}.csv"


def migrate_header(path: Path) -> None:
    """Rewrite a report written before a column existed, so appending a wider row cannot shear it
    against a narrower header — the same rule `screen.append_report` already follows.
    """
    if not path.exists():
        return
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, [])
        if header == list(_FIELDS):
            return
        # A row written under the wider fieldnames is read back by POSITION, so the old header's
        # width cannot be trusted; pad or trim each row to the fields it really carries.
        rows = [r for r in reader if r]
    known = [f for f in _FIELDS if f in header] if header else []
    out = []
    for row in rows:
        names = list(_FIELDS) if len(row) == len(_FIELDS) else (known or list(_FIELDS))
        out.append({k: v for k, v in zip(names, row, strict=False)})
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(_FIELDS), restval="")
        writer.writeheader()
        writer.writerows(asdict(report_from_row(r)) for r in out)


def append_report(path: Path, rep: BandReport) -> None:
    """One row appended the moment a candidate finishes, so a walltime kill keeps what it paid
    for.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    migrate_header(path)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(_FIELDS))
        if new:
            writer.writeheader()
        writer.writerow(asdict(rep))


def load_reports(root: Path | None = None) -> dict[str, BandReport]:
    """Every part file read as one view, a real measurement beating an error row from any shard."""
    out: dict[str, BandReport] = {}
    for path in sorted((root or relgraph.RELGRAPH_DIR).glob(PART_GLOB)):
        for row in csv.DictReader(path.open(encoding="utf-8")):
            rep = report_from_row(row)
            old = out.get(rep.key)
            if old is None or (old.error and not rep.error):
                out[rep.key] = rep
    return out


def report_from_row(row: dict[str, str]) -> BandReport:
    """Rebuild a report from its csv row, an empty cell reading as the field's own default."""
    kinds = {f.name: f.type for f in fields(BandReport)}
    values: dict[str, object] = {}
    for name in _FIELDS:
        raw = row.get(name) or ""
        kind = kinds[name]
        if raw == "" and kind != "str":
            values[name] = float("nan") if kind == "float" else (0 if kind == "int" else False)
        elif kind == "int":
            values[name] = int(float(raw))
        elif kind == "float":
            values[name] = float(raw)
        elif kind == "bool":
            values[name] = raw == "True"
        else:
            values[name] = raw
    return BandReport(**values)  # type: ignore[arg-type]


# --- CLI ----------------------------------------------------------------------
def interleave(groups: Sequence[list]) -> list:
    """One list taking a candidate from each depth in turn, so a shard that is killed early has
    made the same progress at every depth rather than finishing the first and starting the next.
    """
    out = []
    for row in zip_longest(*groups):
        out.extend(p for p in row if p is not None)
    return out


def _block(pairs: list, shard: int, of: int) -> list:
    """One shard's contiguous slice of the candidate list, a pure function of the list and the
    index so re-sharding can never change what a shard owns.
    """
    if of <= 1:
        return pairs
    size = -(-len(pairs) // of)
    return pairs[shard * size : (shard + 1) * size]


def _screen(args: argparse.Namespace) -> None:
    out = args.out or part_path(args.shard, args.of)
    if args.fresh:
        out.unlink(missing_ok=True)
    pops = load_relpop() if args.prerank else None
    # Several depths INTERLEAVED rather than one per process: the endpoint is fastest at ~4
    # concurrent screens, so covering eight depths needs each shard to carry all of them.
    pairs = interleave([board_specs(h, args.top, args.board, pops=pops, target=args.target)
                        for h in args.hops])
    # Sorting by prefix shares QLever's cached sub-results but hands one shard a whole relation
    # family, which once took a run from 110 measurements an hour to none, so it is off by default.
    if args.prefix_order:
        pairs.sort(key=lambda pair: pair[0].relations)
    # Shards stride the whole ranking before anything done is skipped, or they would not partition
    # the candidate list and one shard could draw only the hard candidates.
    mine = (_block(pairs, args.shard, args.of) if args.prefix_order
            else pairs[args.shard :: args.of] if args.of > 1 else pairs)
    done = load_reports()
    # An endpoint failure is a row so the run can finish, and a resume re-asks it rather than
    # keeping the gap forever — but under a short deadline most errors are candidates the planner
    # simply cannot answer for, so a bulk pass skips them and a later run picks them back up.
    todo = [(s, c) for s, c in mine
            if s.key not in done or (done[s.key].error and args.retry_errors)]
    depths = ",".join(str(h) for h in args.hops)
    print(f"[band] {len(pairs)} candidates at {depths} hops, shard {args.shard + 1}/{args.of} "
          f"takes {len(mine)}, {len(mine) - len(todo)} already measured -> {out}",
          file=sys.stderr, flush=True)
    client = ZeroOnMiss()
    session = requests.Session()
    try:
        for i, (spec, head_class) in enumerate(todo, start=1):
            rep = band_report(spec, client, head_class=head_class, sample_n=args.sample_n,
                              session=session, timeout_s=args.timeout, retries=args.retries)
            append_report(out, rep)
            proj = rep.projected()
            shape = " ".join(f"d{d}={proj[d]:,.0f}" for d in range(BAND[0], BAND[1] + 1))
            print(f"[band] ({i}/{len(todo)}) {rep.key}: pool={rep.pool:,} {shape} "
                  f"{'SPANS' if rep.spans() else (rep.error or 'no')}", file=sys.stderr, flush=True)
    finally:
        session.close()
        client.close()


def _relpop(args: argparse.Namespace) -> None:
    board = pd.read_csv(args.board)
    pids = sorted({p for r in board.relations for p in r.split(">")})
    props = relgraph.load_properties()
    out = args.out or relpop_part(args.shard, args.of)
    done = load_relpop()
    # The stride comes BEFORE the done-check, or the shards do not partition the relation list.
    todo = [p for p in pids[args.shard :: args.of] if p not in done or done[p].error]
    print(f"[relpop] {len(pids)} relations on the board, {len(todo)} to measure -> {out}",
          file=sys.stderr, flush=True)
    client, session = ZeroOnMiss(), requests.Session()
    new = not out.exists()
    try:
        with out.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(_RELPOP_FIELDS))
            if new:
                writer.writeheader()
            for i, pid in enumerate(todo, start=1):
                rep = relpop_report(pid, props.get(pid), client, args.sample_n, session)
                writer.writerow(asdict(rep))
                fh.flush()
                print(f"[relpop] ({i}/{len(todo)}) {pid} {rep.label[:28]:<28} "
                      f"subj={rep.subj_p50_log:.2f} obj={rep.obj_p50_log:.2f} n={rep.n}"
                      f" {rep.error}", file=sys.stderr, flush=True)
    finally:
        session.close()
        client.close()


def built_splits() -> list[tuple[str, int]]:
    """Every LINEAR pool on disk with a freq table, and the hop count its directory files it
    under, read off the tree since most built splits were never registered in `CHAIN_SPECS`.
    """
    out = []
    for path in sorted(Path(DATA_DIR).glob("*-hop/*/items.jsonl")):
        if sniff_item_kind(path) not in ("chain", "twohop"):
            continue
        split = path.parent.name
        if freq_table_path(split).exists():
            out.append((split, int(path.parent.parent.name.split("-")[0])))
    return out


def _built(args: argparse.Namespace) -> None:
    out = args.out
    if args.fresh:
        out.unlink(missing_ok=True)
    done = load_reports()
    splits = built_splits()
    todo = [(s, h) for s, h in splits if s not in done or done[s].error]
    print(f"[band] {len(splits)} built pools, {len(todo)} to read -> {out}",
          file=sys.stderr, flush=True)
    for i, (split, hops) in enumerate(todo, start=1):
        try:
            rep = replace(built_report(split), n_hops=hops)
        except Exception as exc:  # noqa: BLE001 - a broken table is a row, never an abort
            rep = BandReport(key=split, relations="", measured_at=_now(),
                             error=f"{type(exc).__name__}: {exc}"[:200])
        append_report(out, rep)
        print(f"[band] ({i}/{len(todo)}) {rep.key}: {rep.pool:,} items "
              f"{'SPANS' if rep.spans() else (rep.error or 'no')}", file=sys.stderr, flush=True)


def progress_frame(target: int = 0, root: Path | None = None) -> pd.DataFrame:
    """Per hop: what the screen has measured, what it cost and what it found, read off the part
    files themselves so a killed or detached run still reports.
    """
    rows = []
    built = _screened(root).pipe(lambda f: f[f.relations == ""])
    built_spans = built[built.spans_band].groupby("n_hops").size()
    sampled = _screened(root, sampled_only=True)
    # Every hop either source knows about, or a depth nobody has screened yet reads as absent
    # rather than as zero built pools.
    by_hop = dict(list(sampled.groupby("n_hops")))
    for hops in sorted(set(by_hop) | set(built.n_hops)):
        group = by_hop.get(hops, sampled.iloc[0:0])
        done = group[group.error == ""]
        stamps = pd.to_datetime(group.measured_at, errors="coerce").dropna()  # noqa: PD011
        elapsed = (stamps.max() - stamps.min()).total_seconds() if len(stamps) > 1 else 0.0
        rate = len(group) / elapsed * 3600 if elapsed else float("nan")
        rows.append({
            "hops": int(hops), "screened": len(group), "errors": int((group.error != "").sum()),
            "new_spans": int(group.spans_band.sum()),
            "built_spans": int(built_spans.get(hops, 0)),
            "best_weakest": float(done.weakest_proj.max()) if len(done) else float("nan"),
            "median_s": float(group.seconds.median()),
            "per_hour": rate,
            "eta_h": (target - len(group)) / rate if target and rate == rate and rate else
                     float("nan"),
        })
    return pd.DataFrame(rows).sort_values("hops")


def _screened(root: Path | None = None, sampled_only: bool = False) -> pd.DataFrame:
    """Every band report on disk as a frame, with the two derived columns a reader wants — a
    built pool carries no `relations`, which is what separates it from a sampled candidate.
    """
    reports = list(load_reports(root).values())
    if not reports:
        return pd.DataFrame(columns=[*_FIELDS, "spans_band", "weakest_proj"])
    frame = pd.DataFrame([asdict(r) for r in reports])
    frame["spans_band"] = [r.spans() for r in reports]
    frame["weakest_proj"] = [r.weakest() for r in reports]
    return frame[frame.relations != ""] if sampled_only else frame


def _progress(args: argparse.Namespace) -> None:
    frame = progress_frame(args.target)
    if frame.empty:
        print("nothing screened yet")
        return
    print(frame.round(2).to_string(index=False))
    print(f"\n{frame.screened.sum():,} candidates sampled, {frame.new_spans.sum()} of them span "
          f"10^{BAND[0]}-10^{BAND[1] + 1} at >= {MIN_PER_DECADE} items a decade, "
          f"{frame.errors.sum()} endpoint errors; "
          f"{frame.built_spans.sum()} already-built pools span it")
    hits = _screened(sampled_only=True)
    hits = hits[hits.spans_band].sort_values("weakest_proj", ascending=False)
    if len(hits):
        print("\nNEW candidates that span, best first:")
        for row in hits.head(args.limit).to_dict("records"):
            cells = " ".join(
                f"d{d}={row[f'n_d{d}'] / max(row['valid'], 1) * row['pool']:,.0f}"
                for d in range(BAND[0], BAND[1] + 1)
            )
            print(f"  {row['n_hops']:>2}h {row['key'][:64]:<64} pool={row['pool']:>8,} {cells}")


def _promote(args: argparse.Namespace) -> None:
    window = tuple(args.band)
    todo = promotable(args.floor, band=window)
    if args.rebuild:
        todo = _stale_reports(args) + todo
    if args.only:
        # A sampled screen cannot resolve a tail of a few items in a large pool, so a candidate
        # the window rejects may still span once built and is named directly.
        wanted = {k.strip() for k in args.only if k.strip()}
        by_key = {r.key: r for r in load_reports().values() if r.relations}
        todo = [by_key[k] for k in wanted if k in by_key]
        for k in sorted(wanted - set(by_key)):
            print(f"[promote] {k}: no screened report", file=sys.stderr, flush=True)
    if args.max_hops:
        todo = [r for r in todo if r.n_hops <= args.max_hops]
    print(f"[promote] {len(todo)} spanning candidate(s) not yet built", file=sys.stderr, flush=True)
    if args.dry_run:
        for r in todo[: args.limit or None]:
            proj = r.projected()
            print(f"  {r.n_hops:>2}h {r.key[:64]:<64} pool~{r.pool:,} "
                  + " ".join(f"d{d}={proj[d]:,.0f}" for d in range(window[0], window[1] + 1)))
        return
    # Every candidate's spec is rebuilt from the board it was screened off, so a promotion builds
    # exactly the chain the screen measured.
    pops = load_relpop() if args.prerank else None
    session = requests.Session()
    try:
        built = 0
        for i, rep in enumerate(todo, start=1):
            # A candidate the board cannot serve was never promoted, so it must not spend the
            # limit, or a run whose board covers one depth builds nothing at all.
            if args.limit and built >= args.limit:
                break
            spec = _spec_for(rep, pops, args.board, args.top, args.target)
            if spec is None:
                print(f"[promote] ({i}/{len(todo)}) {rep.key}: not in the top {args.top} of the "
                      f"board, raise --top to reach it",
                      file=sys.stderr, flush=True)
                continue
            # A pool must not be built on an unreviewed template, and the question is written
            # into items.jsonl, so the surface is checked BEFORE the build is paid for.
            if defects := question_defects(spec):
                append_promotion(PROMOTED_CSV, Promotion(
                    key=spec.key, relations=">".join(spec.relations), n_hops=spec.n_hops,
                    projected_pool=rep.pool, question=spec.question_tmpl,
                    promoted_at=_now(), error="surface:" + "; ".join(defects)))
                print(f"[promote] ({i}/{len(todo)}) {rep.key}: SKIPPED, {'; '.join(defects)}",
                      file=sys.stderr, flush=True)
                continue
            print(f"[promote] ({i}/{len(todo)}) {rep.key} ({rep.n_hops} hops) building…",
                  file=sys.stderr, flush=True)
            was_stale = bool(stale_question(spec.key, spec))
            if was_stale:
                print(f"[promote]   superseded surface -> {archive_stale_items(spec.key)}",
                      file=sys.stderr, flush=True)
            promo = promote_candidate(spec, rep, session, fresh=was_stale)
            append_promotion(PROMOTED_CSV, promo)
            if promo.error:
                print(f"[promote]   {promo.error}", file=sys.stderr, flush=True)
                continue
            built += 1
            print(f"[promote]   {promo.items:,} items, {promo.freq_rows:,} freq rows, "
                  f"{promo.uncounted_titles} uncounted titles, {promo.seconds:.0f}s",
                  file=sys.stderr, flush=True)
            # The template is GENERATED, so the question it renders is printed for review rather
            # than left to be discovered in a sweep.
            print(f"[promote]   asks: {promo.question}", file=sys.stderr, flush=True)
    finally:
        session.close()


def _stale_reports(args: argparse.Namespace) -> list[BandReport]:
    """Every built pool whose surface the current templates no longer render, as the reports that
    built them, so a rebuild goes through exactly the promotion path the first build did.
    """
    pops = load_relpop() if args.prerank else None
    reps = {r.key: r for r in load_reports().values() if r.relations}
    out = []
    for key, promo in load_promotions().items():
        if promo.error or key not in reps:
            continue
        spec = _spec_for(reps[key], pops, args.board, args.top, args.target)
        if spec is not None and stale_question(key, spec):
            out.append(reps[key])
    return out


def _spec_for(
    rep: BandReport, pops: dict[str, RelPop] | None, board: Path, top: int,
    target: float = (BAND[0] + BAND[1] + 1) / 2,
) -> ChainSpec | None:
    """The screened candidate's own spec, found on the board by the key the screen recorded — so
    `top` has to be at least the `--top` that screen ran with, or the candidate is outside the
    window this call regenerates and cannot be matched.
    """
    for spec, _ in board_specs(rep.n_hops, top, board, pops=pops, target=target):
        if spec.key == rep.key:
            return spec
    return None


def _rank(args: argparse.Namespace) -> None:
    reports = [r for r in load_reports().values() if not args.hops or r.n_hops == args.hops]
    rows = sorted(reports, key=lambda r: -_sort_key(r))
    print(f"{'key':<58} {'hops':>4} {'pool':>9} {'dex':>5} "
          + " ".join(f"{'d' + str(d):>8}" for d in range(BAND[0], BAND[1] + 1)) + "  spans")
    for rep in rows[: args.limit]:
        proj = rep.projected()
        cells = " ".join(f"{proj[d]:>8,.0f}" for d in range(BAND[0], BAND[1] + 1))
        print(f"{rep.key[:58]:<58} {rep.n_hops:>4} {rep.pool:>9,} {rep.span_dex:>5.2f} {cells}"
              f"  {'yes' if rep.spans() else ''}")
    print(f"\n{sum(1 for r in reports if r.spans())} of {len(reports)} span "
          f"10^{BAND[0]}-10^{BAND[1] + 1} at >= {MIN_PER_DECADE} items a decade")


def _sort_key(rep: BandReport) -> float:
    weakest = rep.weakest()
    return weakest if math.isfinite(weakest) else -1.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("board", help="fold the mined walk edges into the candidate board")
    b.add_argument("--out", type=Path, default=BOARD_CSV)
    b.add_argument("--edges", type=Path, default=None,
                   help="directory of walk part files to fold, defaulting to data/relgraph/")

    s = sub.add_parser("screen", help="sample candidates and record their decade histogram")
    s.add_argument("--hops", type=int, nargs="+", required=True,
                   help="one or more chain depths, interleaved so a shard advances all of them")
    s.add_argument("--top", type=int, default=200, help="mined paths to take at this depth")
    s.add_argument("--sample-n", type=int, default=SAMPLE_N)
    s.add_argument("--board", type=Path, default=BOARD_CSV)
    s.add_argument("--shard", type=int, default=0)
    s.add_argument("--of", type=int, default=1)
    s.add_argument("--out", type=Path, default=None)
    s.add_argument("--fresh", action="store_true")
    s.add_argument("--retry-errors", action=argparse.BooleanOptionalAction, default=True,
                   help="re-ask candidates a previous run recorded an endpoint error for")
    s.add_argument("--timeout", type=float, default=SCREEN_TIMEOUT_S,
                   help="seconds one query may take before this candidate is given up on")
    s.add_argument("--retries", type=int, default=SCREEN_RETRIES)
    s.add_argument("--prefix-order", action=argparse.BooleanOptionalAction, default=False,
                   help="screen candidates sharing a relation prefix together, for a warm cache; "
                        "measured SLOWER than the default stride, since a block can be all hard")
    s.add_argument("--prerank", action=argparse.BooleanOptionalAction, default=True,
                   help="order candidates by the per-relation prior before spending a sample")
    s.add_argument("--target", type=float, default=(BAND[0] + BAND[1] + 1) / 2,
                   help="where the prerank aims, the band's middle by default; a run after "
                        "one END of the axis aims there instead")

    rp = sub.add_parser("relpop", help="measure every board relation's own node popularity")
    rp.add_argument("--board", type=Path, default=BOARD_CSV)
    rp.add_argument("--out", type=Path, default=None)
    rp.add_argument("--sample-n", type=int, default=RELPOP_N)
    rp.add_argument("--shard", type=int, default=0)
    rp.add_argument("--of", type=int, default=1)

    bu = sub.add_parser("built", help="read every pool already on disk onto the same axis")
    bu.add_argument("--out", type=Path, default=relgraph.RELGRAPH_DIR / "band.built.csv")
    bu.add_argument("--fresh", action="store_true")

    pr = sub.add_parser("progress", help="what the screen has measured so far, per hop")
    pr.add_argument("--target", type=int, default=0, help="candidates per hop, for an ETA")
    pr.add_argument("--limit", type=int, default=20)

    pm = sub.add_parser("promote", help="build every spanning candidate")
    pm.add_argument("--floor", type=int, default=MIN_PER_DECADE,
                    help="items a split must project into EVERY window decade to be promoted")
    pm.add_argument("--band", type=int, nargs=2, default=list(BAND), metavar=("LO", "HI"),
                    help="decade window a split must span, as two exponents")
    pm.add_argument("--only", nargs="+", metavar="KEY",
                    help="build exactly these screened candidates, whatever the window says")
    pm.add_argument("--limit", type=int, default=0, help="promote at most this many this run")
    pm.add_argument("--max-hops", type=int, default=0)
    pm.add_argument("--board", type=Path, default=BOARD_CSV)
    pm.add_argument("--top", type=int, default=500,
                    help="board window to regenerate specs from; at least the screen's own --top")
    pm.add_argument("--prerank", action=argparse.BooleanOptionalAction, default=True)
    pm.add_argument("--target", type=float, default=(BAND[0] + BAND[1] + 1) / 2,
                    help="where the prerank aims, the band's middle by default; a run after "
                         "one END of the axis aims there instead")
    pm.add_argument("--rebuild", action="store_true",
                    help="also rebuild pools whose question the current templates no longer render")
    pm.add_argument("--dry-run", action="store_true", help="list what would be built")

    r = sub.add_parser("rank", help="what has been screened, ranked by its weakest window decade")
    r.add_argument("--hops", type=int, default=0)
    r.add_argument("--limit", type=int, default=40)

    args = ap.parse_args()
    if args.cmd == "board":
        print(f"wrote {build_board(args.out, args.edges)}")
    elif args.cmd == "screen":
        _screen(args)
    elif args.cmd == "relpop":
        _relpop(args)
    elif args.cmd == "built":
        _built(args)
    elif args.cmd == "progress":
        _progress(args)
    elif args.cmd == "promote":
        _promote(args)
    else:
        _rank(args)


if __name__ == "__main__":
    main()
