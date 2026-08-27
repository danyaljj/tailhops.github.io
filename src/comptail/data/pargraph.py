"""Parallel-composition candidates: every way two measured chains can meet, scored by the pool the
combination would project, so the webapp and the screener rank a rendezvous nobody had to think of.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, fields
from itertools import combinations
from pathlib import Path

from comptail.data import measure, relgraph
from comptail.data.chains import ChainSpec
from comptail.data.graphs import FULL_HOP, Combinator, GraphSpec, Leg, head_field, value_field
from comptail.data.relgraph import ChainTerms, Property

PARALLEL_CSV = relgraph.RELGRAPH_DIR / "parallel.csv"

# A leg thinner than this cannot fill a design however well it composes.
MIN_LEG_POOL = 1_000
# Below this share of single-valued subjects a terminal is multi-valued, which is what INTERSECT
# needs and every other combinator rejects.
MAX_INTERSECT_SINGLE_FRAC = 0.5
# Rendezvous nodes under which a counted pair has no answer axis worth pairing heads over.
MIN_RENDEZVOUS = 50
# A pair the endpoint could not answer for, which is NOT the same as one counted and found empty.
UNMEASURABLE = -1
# Above this share of subjects-per-object a JOIN's free leg identifies its head, read backwards.
MIN_JOIN_INJECTIVITY = 0.5
# How many distinct terminal values a comparison needs before ties stop eating the pool.
MIN_COMPARE_VALUES = 50
# Measured on `cmp2_work_author_school_year`: 0.53% real ties against 0.22% predicted from 452
# distinct years, because the values cluster rather than spread uniformly.
TIE_CLUSTERING = 2.4


@dataclass(frozen=True)
class ParallelSkeleton:
    """One candidate parallel question, its legs named by their `>`-joined relation tuples."""

    legs: str
    combinator: str
    n_legs: int
    n_edges: int
    est_pool: int = 0
    leg_pool_min: int = 0
    tie_rate: float = float("nan")
    overlap: float = float("nan")
    injectivity: float = float("nan")
    guessing_floor: float = float("nan")
    terminal_dt: str = ""
    homogeneous: bool = False
    # Where `leg_pool_min` came from: a real 4-query measurement, or a bare property subject count
    # for the multi-valued legs `measured.csv` can never hold — see "Conventions & gotchas".
    leg_source: str = "measured"
    # How many nodes both legs actually reach, counted rather than estimated, 0 when unmeasured.
    rendezvous: int = 0
    reject: str = ""

    @property
    def viable(self) -> bool:
        return not self.reject

    @property
    def chains(self) -> tuple[tuple[str, ...], ...]:
        return tuple(tuple(leg.split(">")) for leg in self.legs.split("|"))


_FIELDS = [f.name for f in fields(ParallelSkeleton)]


def leg_key(pids: Sequence[str]) -> str:
    return ">".join(pids)


def legs_key(chains: Sequence[Sequence[str]]) -> str:
    return "|".join(leg_key(c) for c in chains)


def terminal_property(terms: ChainTerms, pids: Sequence[str]) -> Property | None:
    """The property a leg ends on, which is what decides whether two legs can meet at all."""
    return terms.props.get(pids[-1])


def class_overlap(terms: ChainTerms, a: Sequence[str], b: Sequence[str]) -> float:
    """How much two legs' terminal objects share a class, which is INTERSECT's rendezvous chance.

    This is a class-signature dot product and so assumes independence, which is exactly wrong for
    a hub rendezvous — read it as an ordering, never as a count; see "Conventions & gotchas".
    """
    fa = terms.obj_fracs.get(a[-1], {})
    fb = terms.obj_fracs.get(b[-1], {})
    return sum(share * fb.get(qid, 0.0) for qid, share in fa.items())


def injectivity(prop: Property) -> float:
    """How nearly a property identifies its subject when read backwards, i.e. objects per row."""
    return prop.n_objects / prop.n_rows if prop.n_rows else 0.0


def tie_rate(n_values: int, n_legs: int) -> float:
    """The share of k-tuples a comparison cannot order, inflated for how values actually cluster."""
    if n_values <= 0:
        return 1.0
    distinct = 1.0
    for i in range(n_legs):
        distinct *= max(0.0, 1.0 - i / n_values)
    return min(1.0, (1.0 - distinct) * TIE_CLUSTERING)


def reject_leg(
    terms: ChainTerms,
    combinator: Combinator,
    chain: Sequence[str],
    pools: dict[tuple[str, ...], int],
    *,
    free: bool = False,
    min_pool: int = MIN_LEG_POOL,
    require_pool: bool = True,
) -> str:
    """Why one leg alone cannot serve this combinator, empty when it can.

    Every reason here is per-leg, which is what lets the enumeration reject before it pairs — the
    pairwise cross product is otherwise 143M rows.
    """
    key = tuple(chain)
    # First and before the pool, since a one-hop leg never reaches `relgraph.reject_hop`.
    if reason := relgraph.unaskable(chain):
        return reason
    # An interactive composer asks the structural question of legs nobody has measured yet.
    if require_pool:
        if key not in pools:
            return "not_measured"
        if pools[key] < min_pool:
            return "thin_leg"
    end = terminal_property(terms, chain)
    if end is None:
        return "not_measured"
    if combinator is Combinator.COMPARE:
        if end.datatype not in relgraph.LITERAL_DTS:
            return "uncomparable_terminal"
    elif not end.entity_valued:
        return "nonentity_rendezvous"
    if combinator is Combinator.INTERSECT and end.single_frac >= MAX_INTERSECT_SINGLE_FRAC:
        # A single-valued leg answers on its own, so only a multi-valued one needs the other.
        return "degenerate_single_valued"
    # Only the FREE leg of a join has to identify its head when read backwards.
    if combinator is Combinator.JOIN and free and injectivity(end) < MIN_JOIN_INJECTIVITY:
        return "free_leg_not_unique"
    return ""


def reject_rendezvous(
    terms: ChainTerms,
    combinator: Combinator,
    chains: Sequence[Sequence[str]],
) -> str:
    """Why two individually-eligible legs still cannot meet, empty when they can."""
    if len(chains) < 2:
        return "single_leg"
    ends = [p for c in chains if (p := terminal_property(terms, c)) is not None]
    if len(ends) != len(chains):
        return "not_measured"
    # Two legs ordered on different datatypes are not one comparison.
    if combinator is Combinator.COMPARE and len({p.datatype for p in ends}) != 1:
        return "mixed_terminal"
    # Every pair has to be able to meet, which at two legs is the one comparison it always was.
    if combinator is Combinator.INTERSECT and any(
        class_overlap(terms, a, b) <= 0 for a, b in combinations(chains, 2)
    ):
        return "no_rendezvous"
    return ""


def is_free_leg(combinator: Combinator, index: int, n_legs: int) -> bool:
    """Whether this leg is the one a join leaves free, i.e. the leg whose head is the answer."""
    return combinator is Combinator.JOIN and index == n_legs - 1


def leg_rejects(
    terms: ChainTerms,
    combinator: Combinator,
    chains: Sequence[Sequence[str]],
    pools: dict[tuple[str, ...], int],
    *,
    min_pool: int = MIN_LEG_POOL,
    require_pool: bool = True,
) -> list[str]:
    """One reason per leg, so a composer can say WHICH leg is the problem rather than just that
    one is.
    """
    return [
        reject_leg(terms, combinator, chain, pools,
                   free=is_free_leg(combinator, i, len(chains)),
                   min_pool=min_pool, require_pool=require_pool)
        for i, chain in enumerate(chains)
    ]


def reject_pair(
    terms: ChainTerms,
    combinator: Combinator,
    chains: Sequence[Sequence[str]],
    pools: dict[tuple[str, ...], int],
    *,
    min_pool: int = MIN_LEG_POOL,
    require_pool: bool = True,
) -> str:
    """Why these legs cannot make this kind of question, empty when they can."""
    if len(chains) < 2:
        return "single_leg"
    for reason in leg_rejects(terms, combinator, chains, pools, min_pool=min_pool,
                              require_pool=require_pool):
        if reason:
            return reason
    return reject_rendezvous(terms, combinator, chains)


def reject_candidate_leg(
    terms: ChainTerms,
    combinator: Combinator,
    chains: Sequence[Sequence[str]],
    focus: int,
    pools: dict[tuple[str, ...], int],
    *,
    min_pool: int = MIN_LEG_POOL,
    require_pool: bool = True,
) -> str:
    """Why the leg at `focus` cannot stand beside the others, which is what restricts a composer's
    options to the hops the combinator can actually use.
    """
    if len(chains) < 2:
        return ""
    reason = reject_leg(terms, combinator, chains[focus], pools,
                        free=is_free_leg(combinator, focus, len(chains)),
                        min_pool=min_pool, require_pool=require_pool)
    return reason or reject_rendezvous(terms, combinator, chains)


def estimate_parallel(
    terms: ChainTerms,
    combinator: Combinator,
    chains: Sequence[Sequence[str]],
    measured: dict[tuple[str, ...], measure.Measurement],
    *,
    min_pool: int = MIN_LEG_POOL,
    pools: dict[tuple[str, ...], int] | None = None,
    leg_source: str = "measured",
    rendezvous: dict[tuple[str, str], int] | None = None,
) -> ParallelSkeleton:
    """Score one candidate from its legs' MEASURED pools, so no estimate is stacked on an estimate.

    The chain-level estimate runs 3.6x-75x low, which is why this reads `measured*.csv` instead of
    composing `est_pool`s — see "Conventions & gotchas".
    """
    keys = [tuple(c) for c in chains]
    # Hoisted by the batch caller, since rebuilding it per candidate is quadratic over the run.
    if pools is None:
        pools = {k: m.pool for k, m in measured.items() if not m.error}
    reject = reject_pair(terms, combinator, chains, pools, min_pool=min_pool)
    n_legs = len(chains)
    homogeneous = len(set(keys)) == 1
    leg_pools = [pools.get(k, 0) for k in keys]
    leg_min = min(leg_pools) if leg_pools else 0
    # A homogeneous spec partitions one pool into disjoint tuples; a heterogeneous one zips them.
    est = leg_min // n_legs if homogeneous else leg_min
    ends = [terminal_property(terms, c) for c in chains]
    dt = ends[-1].datatype if ends[-1] is not None else ""

    # A counted rendezvous replaces both the size and the ordering, the dot product being a first
    # moment where the truth is a second one — see "Conventions & gotchas".
    met = 0
    # Only over ONE-hop legs: `shapes.py` measures a pair of relations, so keying a longer leg by
    # its terminal alone would hand `P57>P161 + P161` the count of `P161 + P161`, which is the
    # rendezvous of a question nobody composed.
    if (combinator is Combinator.INTERSECT and n_legs == 2 and rendezvous
            and all(len(c) == 1 for c in chains)):
        met = rendezvous.get(intersect_key(chains[0], chains[1]), 0)
    if met:
        leg_source = "multivalued"
        # An attempt the endpoint could not answer for must not fall back to the subject count, or
        # the hub self-joins it times out on lead the board on an estimate nobody measured.
        if met == UNMEASURABLE:
            met = 0
            reject = reject or "rendezvous_unmeasurable"
        else:
            est = met
            if met < MIN_RENDEZVOUS and not reject:
                reject = "thin_rendezvous"

    ties = float("nan")
    if combinator is Combinator.COMPARE:
        counted = [measured[k].answers for k in keys if k in measured and not measured[k].error]
        # An unmeasured value axis is UNKNOWN, not empty: pricing it as `tie_rate(0, k) = 1.0` sent
        # every comparison over an unmeasured leg to a projected pool of 0 while reporting it
        # viable, which is a wrong number rather than a missing one.
        if counted:
            values = min(counted)
            ties = tie_rate(values, n_legs)
            if values < MIN_COMPARE_VALUES and not reject:
                reject = "few_distinct_values"
            est = int(est * (1.0 - ties))
    return ParallelSkeleton(
        legs=legs_key(chains),
        combinator=combinator.value,
        n_legs=n_legs,
        # Every leg's hops, plus the one edge the combination itself is.
        n_edges=sum(len(c) for c in chains) + 1,
        est_pool=int(est),
        leg_pool_min=leg_min,
        tie_rate=ties,
        overlap=(
            class_overlap(terms, chains[0], chains[1])
            if combinator is Combinator.INTERSECT else float("nan")
        ),
        injectivity=(
            injectivity(ends[-1]) if combinator is Combinator.JOIN and ends[-1] else float("nan")
        ),
        guessing_floor=1.0 / n_legs if combinator is Combinator.COMPARE else float("nan"),
        terminal_dt=dt,
        homogeneous=homogeneous,
        leg_source=leg_source,
        rendezvous=met,
        reject=reject,
    )


# --- provisional templates ----------------------------------------------------
# How a comparison words its ordering, at two legs and at three or more.
_ORDER_WORDS: dict[str, dict[str, tuple[str, str]]] = {
    "time": {"min": ("earlier", "earliest"), "max": ("later", "latest")},
    "other": {"min": ("smaller", "smallest"), "max": ("larger", "largest")},
}


def _order_word(order: str, datatype: str, n_legs: int) -> str:
    """The comparative or superlative a comparison of this width and datatype reads with."""
    words = _ORDER_WORDS["time" if datatype in relgraph.LITERAL_DTS else "other"][order]
    return words[0] if n_legs == 2 else words[1]


def _join(parts: Sequence[str]) -> str:
    """An English list, so a frame reads the same at two legs and at three."""
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + f" and {parts[-1]}"


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def leg_phrase(chain: Sequence[Property], head: str) -> str:
    """The noun phrase a whole leg reads as, its head left as whatever placeholder names it."""
    phrase = head
    for prop in chain:
        phrase = relgraph.phrasing(prop)[1].format(x=phrase)
    return phrase


@dataclass(frozen=True)
class ParallelTemplate:
    """The PROVISIONAL surfaces a parallel candidate would be built with, generated the way
    `relgraph.spec_from_skeleton` generates a chain's.
    """

    combinator: Combinator
    order: str
    legs: tuple[ChainSpec, ...]
    question: str
    combine_q: str = ""
    # Why the combination control could not be generated, empty when it was.
    combine_note: str = ""
    spec: GraphSpec | None = None

    @property
    def n_legs(self) -> int:
        return len(self.legs)

    @property
    def generic(self) -> tuple[str, ...]:
        """The relations carrying no hand-written phrasing, so the UI can say which words are the
        generic frame.
        """
        pids = [p for spec in self.legs for p in spec.relations if p not in relgraph.PHRASINGS]
        return tuple(dict.fromkeys(pids))


def template_questions(tmpl: ParallelTemplate) -> list[tuple[str, str]]:
    """Every question this candidate would ask, labelled exactly as `graphs.graph_hop_specs` labels
    a built item's.
    """
    out = [(FULL_HOP, tmpl.question)]
    edge = 0
    # Edges run leg-major with the combination last, which is what fixes each label's letter.
    for spec in tmpl.legs:
        for question in spec.sub_q_tmpls:
            out.append((chr(ord("a") + edge), question))
            edge += 1
    out.append((chr(ord("a") + edge), tmpl.combine_q))
    out += [(f"p{j + 1}", spec.question_tmpl) for j, spec in enumerate(tmpl.legs)]
    return out


# Why an intersection's combination control cannot be generated, which is a property of the model
# rather than of this generator — see "Conventions & gotchas".
_INTERSECT_NO_CONTROL = (
    "an intersection's legs bind the SAME node, so naming a leg's value in the combination "
    "control states the answer — write it by hand against the leg's value SET, which GraphSpec "
    "does not model"
)


def parallel_template(
    terms: ChainTerms,
    combinator: Combinator,
    leg_specs: Sequence[ChainSpec],
    *,
    order: str = "min",
) -> ParallelTemplate:
    """Generate a parallel candidate's composed question and combination control from its legs'
    own provisional chain specs, which is what makes a branch readable before it is built.
    """
    n = len(leg_specs)
    chains = [[terms.props[p] for p in spec.relations] for spec in leg_specs]
    heads = [f"{{{head_field(j)}}}" for j in range(n)]
    values = [f"{{{value_field(j)}}}" for j in range(n)]
    phrases = [leg_phrase(chain, heads[j]) for j, chain in enumerate(chains)]
    note = ""

    if combinator is Combinator.COMPARE:
        datatype = chains[-1][-1].datatype if chains[-1] else ""
        word = _order_word(order, datatype, n)
        tail = f"Of {_join(heads)}, which has the {word} one?"
        question = f"Consider {_join(phrases)}. {tail}"
        facts = _join([f"{phrases[j]} is {values[j]}" for j in range(n)])
        combine = f"{_sentence(facts)}. {tail}"
    elif combinator is Combinator.INTERSECT:
        question = f"What is {'both' if n == 2 else 'at once'} {_join(phrases)}?"
        combine, note = "", _INTERSECT_NO_CONTROL
    else:
        # A join leaves its LAST leg free, so that leg's head is the answer and is never named.
        free = leg_phrase(chains[-1], "X")
        bound = _join(phrases[:-1])
        question = f"What is the entity X for which {free} is the same as {bound}?"
        facts = _join([f"{phrases[j]} is {values[j]}" for j in range(n - 1)])
        combine = f"{_sentence(facts)}. What is the entity X for which {free} is also {values[0]}?"

    legs = tuple(
        Leg(pool=spec.key, bound=not is_free_leg(combinator, j, n))
        for j, spec in enumerate(leg_specs)
    )
    spec = None
    if combine:
        try:
            spec = GraphSpec(legs=legs, combinator=combinator, question_tmpl=question,
                             combine_q_tmpl=combine, order=order)
        except ValueError as exc:
            # A guard that fires is the generator's own finding, so it is reported, not swallowed.
            note = str(exc)
    return ParallelTemplate(combinator=combinator, order=order, legs=tuple(leg_specs),
                            question=question, combine_q=combine, combine_note=note, spec=spec)


def template_source(tmpl: ParallelTemplate) -> str:
    """The candidate as pasteable `GraphSpec` source, each leg naming the pool to build it as."""
    body = "\n".join(
        f'        Leg(pool="{spec.key}"'
        + (", bound=False" if is_free_leg(tmpl.combinator, j, tmpl.n_legs) else "")
        + f'),  # {">".join(spec.relations)}'
        for j, spec in enumerate(tmpl.legs)
    )
    combine = tmpl.combine_q or f"TODO — {tmpl.combine_note}"
    return (
        "# PROVISIONAL — every leg names a BUILT linear pool, so build each leg's chain first.\n"
        "GraphSpec(\n"
        f"    legs=(\n{body}\n    ),\n"
        f"    combinator=Combinator.{tmpl.combinator.name},\n"
        f"    order={tmpl.order!r},\n"
        f"    question_tmpl={tmpl.question!r},\n"
        f"    combine_q_tmpl={combine!r},\n"
        ")"
    )


# How many eligible legs a heterogeneous pass crosses, since the full product over every measured
# chain is ~143M rows — the same bound `relgraph`'s `--extend-top` puts on its 3-hop pass.
PAIR_TOP = 2_000


def intersect_leg_pools(
    terms: ChainTerms, *, min_rows: int = relgraph.MIN_PROPERTY_ROWS
) -> dict[tuple[str, ...], int]:
    """One-hop legs on the MULTI-VALUED properties `measured.csv` structurally cannot hold.

    `relgraph.reject_hop` drops a property with `single_frac < MIN_SINGLE_FRAC` from the linear
    cross product outright, so every measured chain is single-valued at every hop — and a
    single-valued leg is exactly the degenerate case an intersection must exclude. These legs
    therefore come from `properties.csv`, and their pool is a subject count rather than a
    measurement; see "Conventions & gotchas".
    """
    return {
        (p.pid,): p.n_subjects
        for p in terms.props.values()
        if p.entity_valued and p.counted and p.n_rows >= min_rows
        and p.single_frac < MAX_INTERSECT_SINGLE_FRAC
    }


def intersect_key(a: Sequence[str], b: Sequence[str]) -> tuple[str, str]:
    """Two legs' terminal pids in sorted order, an intersection being symmetric in its legs."""
    x, y = a[-1], b[-1]
    return (x, y) if x <= y else (y, x)


def measured_rendezvous() -> dict[tuple[str, str], int]:
    """Every pair `shapes.py` counted without an endpoint failure, thin ones included so each
    lands as its own reject row rather than falling back to the estimate.
    """
    # Deferred, since `shapes` reads this module's multi-valued floor.
    from comptail.data import shapes
    # Re-keyed through `intersect_key`, since a measurement is written in USAGE order and a
    # candidate is keyed in sorted order — see "Conventions & gotchas".
    return {intersect_key([a], [b]): (UNMEASURABLE if m.error else m.rendezvous)
            for (a, b), m in shapes.load_all_intersections().items()}


def build_parallel_skeletons(
    terms: ChainTerms,
    measured: dict[tuple[str, ...], measure.Measurement],
    *,
    combinators: Sequence[Combinator] = tuple(Combinator),
    widths: Sequence[int] = (2, 3),
    min_pool: int = MIN_LEG_POOL,
    heterogeneous: bool = True,
    pair_top: int = PAIR_TOP,
    rendezvous: dict[tuple[str, str], int] | None = None,
) -> Iterator[ParallelSkeleton]:
    """Every homogeneous width over every measured leg, then the eligible legs crossed pairwise.

    The homogeneous half is the complete record, rejects included; the heterogeneous half is
    bounded by `pair_top` because the full product is not a file — see "Conventions & gotchas".
    """
    measured_pools = {k: m.pool for k, m in measured.items() if not m.error}
    intersect_pools = intersect_leg_pools(terms)
    for combinator in combinators:
        # An intersection's legs cannot come from `measured.csv`, which holds no multi-valued hop.
        source = "property" if combinator is Combinator.INTERSECT else "measured"
        pools = intersect_pools if combinator is Combinator.INTERSECT else measured_pools
        ranked = sorted(pools, key=lambda k: -pools[k])
        # Reject once per leg, before any pairing, which is what keeps this tractable.
        bound = [k for k in ranked if not reject_leg(terms, combinator, k, pools,
                                                     min_pool=min_pool)]
        free = (
            [k for k in ranked if not reject_leg(terms, combinator, k, pools, free=True,
                                                 min_pool=min_pool)]
            if combinator is Combinator.JOIN else bound
        )
        for width in widths:
            for key in ranked:
                yield estimate_parallel(terms, combinator, [list(key)] * width, measured,
                                        min_pool=min_pool, pools=pools, leg_source=source,
                                        rendezvous=rendezvous)
        if not heterogeneous:
            continue
        # Only pairs, since the heterogeneous cross product past two legs is not a file.
        heads, tails = bound[:pair_top], free[:pair_top]
        for i, a in enumerate(heads):
            # A join is ordered (the second leg is the free one); the others are not.
            rest = tails if combinator is Combinator.JOIN else heads[i + 1 :]
            for b in rest:
                if a == b:
                    continue
                yield estimate_parallel(terms, combinator, [list(a), list(b)], measured,
                                        min_pool=min_pool, pools=pools, leg_source=source,
                                        rendezvous=rendezvous)


def _row(skel: ParallelSkeleton) -> dict:
    """One skeleton as the exact cells csv writes, so `skeleton_from_row` inverts it in memory."""
    row = asdict(skel)
    for name in ("tie_rate", "overlap", "injectivity", "guessing_floor"):
        row[name] = f"{row[name]:.6f}"
    row["homogeneous"] = str(skel.homogeneous)
    return row


def write_skeletons(path: Path, rows: Iterable[ParallelSkeleton], gz: bool = False) -> int:
    return relgraph.write_rows(path, (_row(s) for s in rows), _FIELDS, gz)


def parallel_path(base: Path = PARALLEL_CSV) -> Path:
    """Whichever of the plain or gzipped file the last build wrote, so no caller spells the name."""
    gz = Path(f"{base}.gz")
    return base if base.exists() or not gz.exists() else gz


def _coerce(name: str, raw: str) -> object:
    kind = ParallelSkeleton.__annotations__[name]
    if kind == "int":
        return int(raw or 0)
    if kind == "float":
        return float(raw) if raw else float("nan")
    if kind == "bool":
        return raw == "True"
    return raw


def skeleton_from_row(row: dict) -> ParallelSkeleton:
    return ParallelSkeleton(**{n: _coerce(n, row.get(n, "")) for n in _FIELDS})  # type: ignore[arg-type]


def top_parallel(
    path: Path, n: int, combinator: str = "", n_legs: int = 0
) -> list[ParallelSkeleton]:
    """Viable candidates ranked by projected pool, filtered to one combinator or width."""
    import csv

    best: list[ParallelSkeleton] = []
    with relgraph._open_r(path) as fh:
        for row in csv.DictReader(fh):
            if row.get("reject"):
                continue
            if combinator and row.get("combinator") != combinator:
                continue
            if n_legs and int(row.get("n_legs") or 0) != n_legs:
                continue
            best.append(skeleton_from_row(row))
            if n and len(best) > n * 8:
                best.sort(key=lambda s: -s.est_pool)
                del best[n:]
    best.sort(key=lambda s: -s.est_pool)
    return best[:n] if n else best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=PARALLEL_CSV)
    ap.add_argument("--min-pool", type=int, default=MIN_LEG_POOL,
                    help="the smallest measured leg pool worth combining")
    ap.add_argument("--widths", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--combinator", choices=[c.value for c in Combinator], default=None)
    ap.add_argument("--no-heterogeneous", action="store_true",
                    help="homogeneous widths only, which is the cheap half of the cross product")
    ap.add_argument("--pair-top", type=int, default=PAIR_TOP,
                    help="how many eligible legs the heterogeneous pass crosses, by pool")
    ap.add_argument("--gzip", action="store_true")
    ap.add_argument("--top", type=int, default=25, help="how many to print when listing")
    ap.add_argument("--list", action="store_true",
                    help="read the existing file instead of building it")
    args = ap.parse_args()

    if args.list:
        for i, s in enumerate(
            top_parallel(parallel_path(args.out), args.top, args.combinator or ""), 1
        ):
            print(f"{i:>3}. {s.combinator:<9} x{s.n_legs} pool~{s.est_pool:>9,} "
                  f"edges={s.n_edges:<3} tie={s.tie_rate:.3f} {s.legs}")
        return

    terms = relgraph.load_terms()
    measured = measure.load_all_measurements()
    combinators = (
        [Combinator(args.combinator)] if args.combinator else list(Combinator)
    )
    counted = measured_rendezvous()
    print(f"{len(counted):,} intersect pairs counted by shapes.py")
    rows = build_parallel_skeletons(
        terms, measured, combinators=combinators, widths=args.widths,
        min_pool=args.min_pool, heterogeneous=not args.no_heterogeneous,
        pair_top=args.pair_top, rendezvous=counted,
    )
    out = Path(f"{args.out}.gz") if args.gzip else args.out
    counts: dict[str, int] = {}
    total = 0

    def _counted() -> Iterator[ParallelSkeleton]:
        nonlocal total
        for skel in rows:
            counts[skel.reject or "viable"] = counts.get(skel.reject or "viable", 0) + 1
            total += 1
            yield skel

    write_skeletons(out, _counted(), gz=args.gzip)
    print(f"wrote {total} parallel skeletons -> {out}")
    for reason, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {reason:<26} {n:>9,}  ({100 * n / max(total, 1):.2f}%)")


if __name__ == "__main__":
    main()
