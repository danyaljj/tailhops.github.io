"""Automated candidate screening: whether a chain skeleton has the pool, the tail and the spread to
fill a factorial design, measured before any pageview pass or GPU sweep is paid for.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from comptail.analysis.stats import wilson
from comptail.analysis.stratification import TAIL_Q, assign_scenarios, axes_for
from comptail.config import DATA_DIR, WDQS_ENUM_TIMEOUT_S, WDQS_ENUM_URL
from comptail.data import relgraph
from comptail.data.chains import CHAIN_SPECS, ChainSpec, predicate_path
from comptail.data.progress import PhaseReporter, noop
from comptail.data.schema import Entity
from comptail.data.templated import _PREFIXES, _val, run_sparql
from comptail.freq.pageviews import PageviewsClient

# The design contract a candidate has to be able to fill, per cell of the balanced factorial.
TARGET_PER_CELL = 1000
# A pool where a handful of bridges carry everything measures memorization of those few facts.
MAX_TOP5_BRIDGE_SHARE = 0.15
# Ambiguous head surfaces are only tolerable where a qualifier disambiguates them.
MAX_COLLIDING_HEAD_FRAC = 0.05
# Zero pageviews mean "not measured in the window", which is a floor rather than a count.
MAX_ZERO_PV_FRAC = 0.15
# One answer carrying the pool is a guessing floor, not a knowledge reading — see "Conventions".
MAX_TOP1_ANSWER_SHARE = 0.15
# Answer entropy in bits, 5.0 being an effective N of 32 distinct answers.
MIN_ANSWER_ENTROPY = 5.0
# Mean log10 popularity gap between the tail and dense levels, on the weakest axis.
MIN_LEVEL_GAP = 1.0
# Offsets spread across the result so the sample spans the popularity range, not its head.
_SAMPLE_BATCHES = 8


@dataclass(frozen=True)
class CandidateReport:
    """Everything measured about one skeleton, plus why it failed if it did."""

    key: str
    relations: str
    n_hops: int
    heads: int = 0
    pool: int = 0
    bridges: int = 0
    answers: int = 0
    top5_bridge_share: float = float("nan")
    colliding_head_frac: float = float("nan")
    top1_answer_share: float = float("nan")
    answer_entropy: float = float("nan")
    disambiguated: bool = False
    sample_n: int = 0
    axis_medians: str = ""
    min_level_gap: float = float("nan")
    min_path_median: float = float("nan")
    tail_frac: float = float("nan")
    zero_pv_frac: float = float("nan")
    per_cell: float = float("nan")
    per_cell_lo: float = float("nan")
    per_cell_hi: float = float("nan")
    calibration: bool = False
    failures: tuple[str, ...] = field(default_factory=tuple)
    # Why the endpoint could not answer for this candidate, empty when it did.
    error: str = ""

    @property
    def passed(self) -> bool:
        return not self.failures


def _answer_var(spec: ChainSpec) -> str:
    """The SPARQL variable holding the composed answer, which may be a literal terminal."""
    return f"?n{spec.n_hops}" if spec.terminal_literal else f"?n{spec.n_entity_nodes - 1}"


def _ask(query: str, session: requests.Session | None = None) -> list[dict]:
    """Run one screening query against the enumeration endpoint."""
    return run_sparql(query, url=WDQS_ENUM_URL, timeout_s=WDQS_ENUM_TIMEOUT_S, session=session)


def _where(spec: ChainSpec, *, titles: bool = False) -> str:
    """The candidate's graph pattern, taken from the spec so the screen counts what the build
    would.
    """
    return "\n".join(spec.where_lines(titles=titles))


def bridge_concentration(
    spec: ChainSpec, session: requests.Session | None = None
) -> tuple[int, int, float]:
    """`(chain rows, distinct first bridges, top-5 share)`, the axis a prolific bridge would
    dominate.
    """
    q = (
        f"{_PREFIXES}\nSELECT ?n1 (COUNT(*) AS ?c)\nWHERE {{\n"
        f"  {{ SELECT DISTINCT ?n0 ?n1 {_answer_var(spec)} WHERE {{\n{_where(spec)}\n  }} }}\n"
        f"}}\nGROUP BY ?n1\n"
    )
    counts = sorted((int(_val(r, "c") or 0) for r in _ask(q, session)), reverse=True)
    total = sum(counts)
    if not total:
        return 0, 0, float("nan")
    return total, len(counts), sum(counts[:5]) / total


def pool_size(spec: ChainSpec, session: requests.Session | None = None) -> tuple[int, int]:
    """`(heads, unambiguous-gold heads)` — the second now reads hop 0's TRUE Wikidata out-degree
    over the head population, not just what a completed chain happened to show.
    """
    inner = f"SELECT DISTINCT ?n0 ?n1 {_answer_var(spec)} WHERE {{\n{_where(spec)}\n}}"
    path0 = predicate_path(spec.relations[0])
    q = (
        f"{_PREFIXES}\nSELECT (COUNT(*) AS ?heads) (SUM(IF(?k = 1, 1, 0)) AS ?pool)\nWHERE {{\n"
        f"  {{ SELECT ?n0 (COUNT(DISTINCT ?n1t) AS ?k) WHERE {{\n"
        f"    ?n0 {path0} ?n1t .\n"
        f"    {{ {inner} }}\n"
        f"  }} GROUP BY ?n0 }}\n}}\n"
    )
    row = _ask(q, session)[0]
    return int(_val(row, "heads") or 0), int(_val(row, "pool") or 0)


def distinct_answers(spec: ChainSpec, session: requests.Session | None = None) -> int:
    """How many distinct values the composed answer takes, which bounds what the last hop can
    test.
    """
    q = (
        f"{_PREFIXES}\nSELECT (COUNT(DISTINCT {_answer_var(spec)}) AS ?n)\n"
        f"WHERE {{\n{_where(spec)}\n}}\n"
    )
    return int(_val(_ask(q, session)[0], "n") or 0)


def answer_concentration(
    spec: ChainSpec, session: requests.Session | None = None
) -> tuple[int, float, float]:
    """`(distinct answers, top-1 share, entropy in bits)`, since a count alone cannot tell a wide
    answer axis from one value carrying it.
    """
    var = _answer_var(spec)
    q = (
        f"{_PREFIXES}\nSELECT {var} (COUNT(*) AS ?c)\nWHERE {{\n"
        f"  {{ SELECT DISTINCT ?n0 ?n1 {var} WHERE {{\n{_where(spec)}\n  }} }}\n"
        f"}}\nGROUP BY {var}\n"
    )
    counts = [int(_val(r, "c") or 0) for r in _ask(q, session)]
    total = sum(counts)
    if not total:
        return 0, float("nan"), float("nan")
    shares = np.array(counts, dtype=float) / total
    return len(counts), float(shares.max()), float(-(shares * np.log2(shares)).sum())


def colliding_head_fraction(
    spec: ChainSpec, heads: int, session: requests.Session | None = None
) -> float:
    """The share of heads whose English label another head shares, i.e. the remake problem."""
    q = (
        f"{_PREFIXES}\nSELECT (SUM(?c) AS ?affected)\nWHERE {{\n"
        f"  {{ SELECT ?lab (COUNT(DISTINCT ?n0) AS ?c) WHERE {{\n{_where(spec)}\n"
        f'    ?n0 rdfs:label ?lab . FILTER(LANG(?lab) = "en")\n  }} GROUP BY ?lab }}\n'
        f"  FILTER(?c > 1)\n}}\n"
    )
    return int(_val(_ask(q, session)[0], "affected") or 0) / max(heads, 1)


def sample_titles(
    spec: ChainSpec, rows_total: int, n: int, session: requests.Session | None = None,
    on_batch: Callable[[int, int], None] | None = None,
) -> list[tuple[str, ...]]:
    """Enwiki titles for `n` chains drawn across the whole result, which QLever orders by label
    rather than QID so the draw is popularity-neutral.
    """
    sel = " ".join(f"?n{i}Title" for i in spec.sitelink_indices)
    per = max(1, -(-n // _SAMPLE_BATCHES))
    span = max(rows_total - per, 0)
    out: list[tuple[str, ...]] = []
    if on_batch:
        on_batch(0, _SAMPLE_BATCHES)
    for b in range(_SAMPLE_BATCHES):
        offset = round(b * span / max(_SAMPLE_BATCHES - 1, 1))
        q = (
            f"{_PREFIXES}\nSELECT DISTINCT {sel}\nWHERE {{\n{_where(spec, titles=True)}\n}}\n"
            f"LIMIT {per} OFFSET {offset}\n"
        )
        for row in _ask(q, session):
            titles = tuple(_val(row, f"n{i}Title") or "" for i in spec.sitelink_indices)
            if all(titles):
                out.append(titles)
        if on_batch:
            on_batch(b + 1, _SAMPLE_BATCHES)
    return out


def pageview_frame(chains: list[tuple[str, ...]], client: PageviewsClient,
                   on_row: Callable[[int, int], None] | None = None) -> pd.DataFrame:
    """One `pv_node{i}` column per measurable node, fetched cache-first."""
    cache: dict[str, int] = {}
    rows = []
    for n, titles in enumerate(chains, start=1):
        for title in titles:
            if title not in cache:
                cache[title] = client.views_for_entity(Entity(name=title, wiki_title=title))
        rows.append({f"pv_node{i}": cache[t] for i, t in enumerate(titles)})
        if on_row:
            on_row(n, len(chains))
    return pd.DataFrame(rows)


def _log10(values: np.ndarray) -> np.ndarray:
    return np.log10(np.maximum(values.astype(float), 1.0))


def level_gaps(df: pd.DataFrame) -> list[float]:
    """Mean log10 popularity gap between the dense and tail levels, per axis, which is the
    contrast the factorial design actually spends its items on.
    """
    gaps = []
    for axis in axes_for(df):
        values = df[axis].to_numpy(dtype=float)
        cut = float(np.quantile(values, TAIL_Q))
        low, high = _log10(values[values <= cut]), _log10(values[values > cut])
        gaps.append(float(high.mean() - low.mean()) if len(low) and len(high) else float("nan"))
    return gaps


def project_per_cell(df: pd.DataFrame, pool: int) -> tuple[float, float, float]:
    """Project the binding all-tail cell from the sample's own quartile cut, with a Wilson
    interval.
    """
    tagged = assign_scenarios(df)
    all_tail = "t" * len(axes_for(df))
    hits = int((tagged["scenario"] == all_tail).sum())
    p, lo, hi = wilson(hits, len(tagged))
    return p * pool, lo * pool, hi * pool


def gate(
    *,
    per_cell: float,
    top5_bridge_share: float,
    colliding_head_frac: float,
    disambiguated: bool,
    zero_pv_frac: float,
    min_level_gap: float,
    top1_answer_share: float,
    answer_entropy: float,
) -> tuple[str, ...]:
    """Every reason this candidate cannot carry the study, empty when it can."""
    failures = []
    # Written as `not (x >= t)` so an unmeasured NaN fails the gate instead of passing it.
    if not (per_cell >= TARGET_PER_CELL):
        failures.append(f"per_cell<{TARGET_PER_CELL}")
    if not (top5_bridge_share <= MAX_TOP5_BRIDGE_SHARE):
        failures.append("bridge_concentration")
    if not (top1_answer_share <= MAX_TOP1_ANSWER_SHARE):
        failures.append("answer_concentration")
    if not (answer_entropy >= MIN_ANSWER_ENTROPY):
        failures.append("flat_answers")
    # A head qualifier is what makes an otherwise ambiguous label answerable.
    if colliding_head_frac > MAX_COLLIDING_HEAD_FRAC and not disambiguated:
        failures.append("head_collisions")
    if not (zero_pv_frac <= MAX_ZERO_PV_FRAC):
        failures.append("zero_pageviews")
    if not (min_level_gap >= MIN_LEVEL_GAP):
        failures.append("flat_axis")
    return tuple(failures)


def screen_candidate(
    spec: ChainSpec,
    *,
    sample_n: int = 400,
    calibration: bool = False,
    session: requests.Session | None = None,
    client: PageviewsClient | None = None,
    on_phase: PhaseReporter | None = None,
) -> CandidateReport:
    """Measure one skeleton end to end and gate it against the design contract."""
    owned = client is None
    client = client or PageviewsClient()
    # A named step for whoever is drawing a progress bar; every CLI path leaves it None.
    phase = on_phase or noop
    try:
        # The four structural queries are named one by one rather than as a single "structure"
        # step, since each is minutes on a heavy chain and a bar that cannot see the boundary
        # between them cannot move for the length of all four.
        phase("bridges")
        rows_total, bridges, top5 = bridge_concentration(spec, session)
        phase("pool")
        heads, pool = pool_size(spec, session)
        phase("answers")
        answers, top1_answer, entropy = answer_concentration(spec, session)
        phase("collisions")
        colliding = colliding_head_fraction(spec, heads, session)
        phase("sample")
        chains = sample_titles(spec, rows_total, sample_n, session,
                               on_batch=lambda d, n: phase("sample", d, n))
        phase("pageviews", 0, len(chains))
        df = pageview_frame(chains, client, on_row=lambda d, n: phase("pageviews", d, n))
        phase("gates")
    finally:
        if owned:
            client.close()

    axes = axes_for(df) if len(df) else ()
    gaps = level_gaps(df) if len(df) else []
    paths = df[list(axes)].min(axis=1).to_numpy(dtype=float) if len(df) else np.array([])
    per_cell, lo, hi = project_per_cell(df, pool) if len(df) else (np.nan, np.nan, np.nan)
    zero_frac = float((df[list(axes)] == 0).to_numpy().mean()) if len(df) else float("nan")
    min_gap = float(min(gaps)) if gaps else float("nan")

    failures = gate(
        per_cell=per_cell, top5_bridge_share=top5, colliding_head_frac=colliding,
        disambiguated=spec.head_qualifier is not None, zero_pv_frac=zero_frac,
        min_level_gap=min_gap, top1_answer_share=top1_answer, answer_entropy=entropy,
    )
    return CandidateReport(
        key=spec.key,
        relations=" -> ".join(spec.relations),
        n_hops=spec.n_hops,
        heads=heads,
        pool=pool,
        bridges=bridges,
        answers=answers,
        top5_bridge_share=top5,
        colliding_head_frac=colliding,
        top1_answer_share=top1_answer,
        answer_entropy=entropy,
        disambiguated=spec.head_qualifier is not None,
        sample_n=len(df),
        axis_medians="/".join(f"{df[a].median():,.0f}" for a in axes),
        min_level_gap=min_gap,
        min_path_median=float(np.median(paths)) if len(paths) else float("nan"),
        tail_frac=float((paths < 1000).mean()) if len(paths) else float("nan"),
        zero_pv_frac=zero_frac,
        per_cell=per_cell,
        per_cell_lo=lo,
        per_cell_hi=hi,
        calibration=calibration,
        failures=failures,
    )


# --- the candidate registry --------------------------------------------------
# Skeletons worth screening but not yet worth building; a passing one is promoted into
# `CHAIN_SPECS` unchanged, which is why a candidate is a full `ChainSpec` rather than a PID pair.
_UNBUILT: tuple[ChainSpec, ...] = (
    ChainSpec(
        relations=("P175", "P19"),
        node_names=("album", "performer", "birthplace"),
        question_tmpl="Where was the performer of the {head_year} album {album} born?",
        sub_q_tmpls=(
            "Who performed the {head_year} album {album}?",
            "Where was {performer} born?",
        ),
        reasoning_type="2hop_template",
        head_qualifier=("P577", "year"),
    ),
    ChainSpec(
        relations=("P86", "P19"),
        node_names=("composition", "composer", "birthplace"),
        question_tmpl="Where was the composer of {composition} born?",
        sub_q_tmpls=("Who composed {composition}?", "Where was {composer} born?"),
        reasoning_type="2hop_template",
    ),
    ChainSpec(
        relations=("P170", "P19"),
        node_names=("artwork", "creator", "birthplace"),
        question_tmpl="Where was the creator of {artwork} born?",
        sub_q_tmpls=("Who created {artwork}?", "Where was {creator} born?"),
        reasoning_type="2hop_template",
    ),
    ChainSpec(
        relations=("P57", "P69", "P571"),
        node_names=("film", "director", "school", "year"),
        question_tmpl=(
            "In what year was the school founded where the director of the {head_year} film "
            "{film} studied?"
        ),
        sub_q_tmpls=(
            "Who directed the {head_year} film {film}?",
            "Where did {director} study?",
            "In what year was {school} founded?",
        ),
        prefix_q_tmpls=("Where did the director of the {head_year} film {film} study?",),
        terminal_literal=True,
        head_type_include=("Q11424",),
        head_qualifier=("P577", "year"),
    ),
)

# The 2-hop pool as a chain, screened only so every report carries a row whose realised per-cell
# count (2,170) is already known.
_CALIBRATION: tuple[ChainSpec, ...] = (
    ChainSpec(
        relations=("P50", "P19"),
        node_names=("work", "author", "birthplace"),
        question_tmpl="Where was the author of {work} born?",
        sub_q_tmpls=("Who was the author of {work}?", "Where was {author} born?"),
        reasoning_type="2hop_template",
    ),
)

SCREEN_CANDIDATES: dict[str, ChainSpec] = {
    **{s.key: s for s in _CALIBRATION},
    **CHAIN_SPECS,
    **{s.key: s for s in _UNBUILT},
}
CALIBRATION_KEYS = frozenset(s.key for s in _CALIBRATION)


# Each column is `(header, width, how to render one report)`.
_COLUMNS: list[tuple[str, int, Callable[[CandidateReport], str]]] = [
    ("candidate", 36, lambda r: r.key),
    ("hops", 4, lambda r: str(r.n_hops)),
    ("pool", 9, lambda r: f"{r.pool:,}"),
    ("per-cell", 9, lambda r: f"{r.per_cell:,.0f}"),
    ("lo", 8, lambda r: f"{r.per_cell_lo:,.0f}"),
    ("hi", 8, lambda r: f"{r.per_cell_hi:,.0f}"),
    ("path-med", 9, lambda r: f"{r.min_path_median:,.0f}"),
    ("gap", 5, lambda r: f"{r.min_level_gap:.2f}"),
    ("top5", 6, lambda r: f"{r.top5_bridge_share:.1%}"),
    ("collide", 8, lambda r: f"{r.colliding_head_frac:.1%}"),
]


def screen_or_error(spec: ChainSpec, **kwargs: object) -> CandidateReport:
    """`screen_candidate`, but an endpoint failure becomes a recorded row rather than an abort."""
    try:
        return screen_candidate(spec, **kwargs)  # type: ignore[arg-type]
    except Exception as exc:  # noqa: BLE001 — one bad candidate must not end the registry
        return CandidateReport(
            key=spec.key,
            relations=" -> ".join(spec.relations),
            n_hops=spec.n_hops,
            calibration=bool(kwargs.get("calibration")),
            failures=("screen_error",),
            error=f"{type(exc).__name__}: {exc}"[:200],
        )


def _coerce(name: str, raw: str) -> object:
    """One CSV cell back to its dataclass type, so a resumed run can print what it skipped."""
    if name == "failures":
        return tuple(f for f in raw.split(";") if f)
    if name == "calibration" or name == "disambiguated":
        return raw == "True"
    field_type = CandidateReport.__annotations__[name]
    # An errored candidate writes its unreached gates as empty cells, which read back as the
    # dataclass' own "unmeasured" rather than aborting the load.
    if field_type == "int":
        return int(raw or 0)
    if field_type == "float":
        return float(raw) if raw else float("nan")
    return raw


def report_from_row(row: dict[str, str]) -> CandidateReport:
    """Rebuild a report from its csv row."""
    return CandidateReport(**{k: _coerce(k, v) for k, v in row.items()})  # type: ignore[arg-type]


def load_report(path: Path) -> dict[str, CandidateReport]:
    """Candidates already screened into `path`, keyed by candidate, empty when there is no
    report.
    """
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as fh:
        return {row["key"]: report_from_row(row) for row in csv.DictReader(fh)}


def _row(rep: CandidateReport) -> dict[str, object]:
    return {**asdict(rep), "failures": ";".join(rep.failures)}


def _migrate_header(path: Path, fields: list[str]) -> None:
    """Rewrite a report written before a column was added, so resuming does not lose its rows."""
    with path.open(encoding="utf-8", newline="") as fh:
        header = next(csv.reader(fh), [])
    if header == fields:
        return
    existing = load_report(path)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(_row(r) for r in existing.values())


def append_report(path: Path, rep: CandidateReport) -> None:
    """Append one finished candidate and flush, so a kill loses at most the in-flight one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(asdict(rep))
    new = not path.exists()
    if not new:
        _migrate_header(path, fields)
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerow(_row(rep))
        fh.flush()


def _rank(rep: CandidateReport) -> float:
    """Sort key putting the richest projection first and any unmeasured candidate last."""
    return -rep.per_cell if rep.per_cell == rep.per_cell else float("inf")


def print_table(reports: list[CandidateReport]) -> None:
    """Rank candidates by projected per-cell yield, calibration rows marked rather than judged."""
    head = "  ".join(f"{name:<{w}}" if i == 0 else f"{name:>{w}}"
                     for i, (name, w, _) in enumerate(_COLUMNS))
    print(head)
    print("-" * len(head))
    for rep in sorted(reports, key=_rank):
        cells = [f"{fn(rep):<{w}}" if i == 0 else f"{fn(rep):>{w}}"
                 for i, (_, w, fn) in enumerate(_COLUMNS)]
        verdict = "CALIB" if rep.calibration else ("PASS" if rep.passed else "FAIL")
        note = f" [{', '.join(rep.failures)}]" if rep.failures and not rep.calibration else ""
        print("  ".join(cells) + f"  {verdict}{note}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", nargs="+", default=["all"],
                    help=f"one or more of {sorted(SCREEN_CANDIDATES)}, or 'all'")
    ap.add_argument("--sample-n", type=int, default=400,
                    help="chains to draw for the pageview depth estimate")
    ap.add_argument("--out", type=Path, default=None,
                    help="override the report csv path")
    ap.add_argument("--fresh", action="store_true",
                    help="rescreen candidates already in the report instead of resuming")
    # A str rather than a Path, so the bare flag's empty sentinel does not become Path(".").
    ap.add_argument("--from-skeletons", type=str, nargs="?", const="", default=None,
                    help="also screen the best-projecting relgraph skeletons")
    ap.add_argument("--top", type=int, default=25, help="how many skeletons to take")
    ap.add_argument("--cover", type=int, default=0, metavar="N",
                    help="take N skeletons SPANNING the candidate space instead of --top of its "
                         "highest-scoring corner, which is one semantic family")
    ap.add_argument("--hops", type=int, default=0, help="restrict skeletons to one chain length")
    ap.add_argument("--skip", type=int, default=0, help="skeleton ranks to pass over first")
    ap.add_argument("--extends-measured", type=int, default=0, metavar="POOL",
                    help="keep only skeletons extending a chain measured at POOL items or more")
    ap.add_argument("--prefix-hops", type=int, default=2,
                    help="chain length the --extends-measured pool is read at")
    ap.add_argument("--registry", action=argparse.BooleanOptionalAction, default=True,
                    help="also screen the hand-written registry under --candidates all")
    args = ap.parse_args()

    registry = dict(SCREEN_CANDIDATES)
    generated: list[str] = []
    if args.from_skeletons is not None:
        skeletons = Path(args.from_skeletons) if args.from_skeletons else None
        # Deferred because `data.measure` imports this module for the screener's gates.
        from comptail.data.measure import extends_measured

        keep = (extends_measured(args.extends_measured, args.prefix_hops)
                if args.extends_measured else None)
        for spec in relgraph.candidate_specs(skeletons, args.top, args.hops, skip=args.skip,
                                             keep=keep, cover=args.cover):
            registry[spec.key] = spec
            generated.append(spec.key)
        print(f"[screen] {len(generated)} skeleton candidates from "
              f"{skeletons or relgraph.skeleton_path_for(args.hops)}",
              file=sys.stderr, flush=True)

    # The calibration row survives --no-registry, since a projection only means something read
    # against a pool whose realised per-cell count is known.
    hand = sorted(SCREEN_CANDIDATES if args.registry else CALIBRATION_KEYS)
    keys = hand + generated if args.candidates == ["all"] else args.candidates
    unknown = [k for k in keys if k not in registry]
    if unknown:
        raise SystemExit(f"unknown candidate(s) {unknown}, expected {sorted(registry)}")

    out = args.out or DATA_DIR / "screen_report.csv"
    if args.fresh:
        out.unlink(missing_ok=True)
    done = load_report(out)
    # An endpoint failure is a row so the run can finish, but it is not a measurement, so a resume
    # retries it rather than keeping the gap forever.
    todo = [k for k in keys if k not in done or done[k].error]
    print(f"[screen] {len(keys)} candidate(s), {len(keys) - len(todo)} already in {out.name}, "
          f"{sum(1 for k in keys if k in done and done[k].error)} retried after an error",
          file=sys.stderr, flush=True)

    client = PageviewsClient()
    try:
        for i, key in enumerate(todo, start=1):
            print(f"[screen] ({i}/{len(todo)}) {key}…", file=sys.stderr, flush=True)
            rep = screen_or_error(
                registry[key], sample_n=args.sample_n,
                calibration=key in CALIBRATION_KEYS, client=client,
            )
            # Append as each finishes, so a walltime kill keeps everything already paid for.
            append_report(out, rep)
            done[key] = rep
            verdict = rep.error or ("PASS" if rep.passed else "FAIL " + ",".join(rep.failures))
            print(f"[screen] {key}: per_cell={rep.per_cell:,.0f} {verdict}",
                  file=sys.stderr, flush=True)
    finally:
        client.close()

    print()
    print_table([done[k] for k in keys if k in done])
    print(f"\n[screen] gate: >= {TARGET_PER_CELL} items in the all-tail cell -> {out}")


if __name__ == "__main__":
    main()
