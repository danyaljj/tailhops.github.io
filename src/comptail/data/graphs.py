"""Templated parallel-composition datasets: legs that meet at a rendezvous, plus a rule for which
node is the answer.
"""

from __future__ import annotations

import argparse
import random
import re
import string
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from comptail.data.dataset import dump_graph_items, load_multihop_items
from comptail.data.naming import RESERVED_TOKENS, check_graph_tag
from comptail.data.paths import items_path
from comptail.data.schema import Entity, GraphItem, MultiHopItem

# The composed question's label, shared with the chain runner so one reader handles both shapes.
FULL_HOP = "full"


class Combinator(Enum):
    """How a question's legs meet, and which node the meeting makes the answer."""

    # Legs end in comparable literals, ordered; the answer is the extremal leg's head.
    COMPARE = "compare"
    # Legs bind the same terminal node; the answer is that rendezvous node.
    INTERSECT = "intersect"
    # Legs bind the same terminal value; the answer is the head of the one free leg.
    JOIN = "join"

    @property
    def tag(self) -> str:
        """The one lowercase token this combinator contributes to a dataset slug."""
        return {"compare": "cmp", "intersect": "isect", "join": "join"}[self.value]


# How a comparison orders its legs' literals, `min` picking the earliest or smallest.
ORDERS = ("min", "max")


def _tmpl_fields(tmpl: str) -> set[str]:
    """The named `{placeholders}` a format template references."""
    return {f for _, f, _, _ in string.Formatter().parse(tmpl) if f}


def head_field(leg: int) -> str:
    """The placeholder naming leg `leg`'s head, one-based so a template reads like the question."""
    return f"head{leg + 1}"


def value_field(leg: int) -> str:
    """The placeholder naming leg `leg`'s terminal value, which only a combinator may state."""
    return f"value{leg + 1}"


@dataclass(frozen=True)
class Leg:
    """One leg of a parallel question, drawn from a built linear pool rather than re-templated."""

    # The `ChainSpec` slug this leg's path, sub-questions and composed question come from.
    pool: str
    # False for a JOIN's free leg, whose head is the answer and so may not be named.
    bound: bool = True


@dataclass(frozen=True)
class GraphSpec:
    """A parallel question over `legs`, whose only new surfaces are the composed question and the
    combinator's own control.
    """

    legs: tuple[Leg, ...]
    combinator: Combinator
    # Names only the bound legs' heads, or it states a rendezvous the model should have to recover.
    question_tmpl: str
    # The combination asked alone, every leg's fact given, so it may also name the leg terminals.
    combine_q_tmpl: str
    # Which end of a comparison wins, ignored by every other combinator.
    order: str = "min"
    reasoning_type: str = "parallel_template"

    def __post_init__(self) -> None:
        if len(self.legs) < 2:
            raise ValueError(f"{self.key}: a parallel question needs at least two legs")
        if self.order not in ORDERS:
            raise ValueError(f"{self.key}: order must be one of {ORDERS}, got {self.order!r}")
        for leg in self.legs:
            for token in leg.pool.split("_"):
                if token in RESERVED_TOKENS:
                    raise ValueError(
                        f"{self.key}: leg pool {leg.pool!r} names a reserved variant suffix"
                    )
        check_graph_tag(self.key, self.combinator.tag)
        if self.combinator is Combinator.JOIN:
            if sum(not leg.bound for leg in self.legs) != 1:
                raise ValueError(f"{self.key}: a join needs exactly one free leg")
        elif any(not leg.bound for leg in self.legs):
            raise ValueError(f"{self.key}: only a join may carry a free leg")
        # The composed question may name only the heads it is allowed to state.
        heads = {head_field(j) for j, leg in enumerate(self.legs) if leg.bound}
        leaked = _tmpl_fields(self.question_tmpl) - heads
        if leaked:
            raise ValueError(
                f"{self.key}: the composed question names {sorted(leaked)} but may name only "
                f"{sorted(heads)}"
            )
        # The combinator control is handed every leg's own answer, so it isolates the last step.
        allowed = heads | {value_field(j) for j in range(self.n_legs)}
        extra = _tmpl_fields(self.combine_q_tmpl) - allowed
        if extra:
            raise ValueError(
                f"{self.key}: the combinator control names {sorted(extra)} but may name only "
                f"{sorted(allowed)}"
            )
        # A control naming no leg value would be the composed question over again, not a control.
        if not _tmpl_fields(self.combine_q_tmpl) & {value_field(j) for j in range(self.n_legs)}:
            raise ValueError(
                f"{self.key}: the combinator control must state at least one leg's value, or it "
                f"repeats the composed question instead of isolating the combination"
            )

    @property
    def key(self) -> str:
        """The dataset slug — the combinator, its leg count, then each distinct source pool."""
        pools = list(dict.fromkeys(leg.pool for leg in self.legs))
        return f"{self.combinator.tag}{self.n_legs}_" + "_".join(pools)

    @property
    def n_legs(self) -> int:
        return len(self.legs)

    @property
    def homogeneous(self) -> bool:
        """Whether every leg draws from one pool, which is what makes the pool a k-subset sample."""
        return len({leg.pool for leg in self.legs}) == 1

    @property
    def pools(self) -> tuple[str, ...]:
        return tuple(leg.pool for leg in self.legs)

    def _fields(self, heads: Sequence[str], values: Sequence[str]) -> dict[str, str]:
        """Every placeholder a template of this spec may reference."""
        fields = {head_field(j): name for j, name in enumerate(heads)}
        fields.update({value_field(j): v for j, v in enumerate(values)})
        return fields

    def question(self, heads: Sequence[str], values: Sequence[str]) -> str:
        return self.question_tmpl.format(**self._fields(heads, values))

    def combine_question(self, heads: Sequence[str], values: Sequence[str]) -> str:
        return self.combine_q_tmpl.format(**self._fields(heads, values))


def graph_hop_specs(item: GraphItem) -> tuple[tuple[str, int], ...]:
    """Every question asked of one parallel item as (label, index of the node it scores against)."""
    answer = len(item.nodes) - 1
    specs = [(FULL_HOP, answer)]
    edge = 0
    # Edges run leg-major, so a label's letter is stable for the whole pool.
    for start, stop in item.leg_spans:
        for node in range(start, stop - 1):
            specs.append((chr(ord("a") + edge), node + 1))
            edge += 1
    # The combination is an edge of its own, so the hop product prices it instead of ignoring it.
    specs.append((chr(ord("a") + edge), answer))
    # A leg asked alone is a partial composition, which is what `correct_prefixes` records.
    specs += [(f"p{j + 1}", stop - 1) for j, (_, stop) in enumerate(item.leg_spans)]
    return tuple(specs)


# A leg control is `p` and a number; an EDGE label is one letter, and the 16th of those is also
# `p`, so the two are told apart by the digits rather than by the prefix.
_LEG_LABEL = re.compile(r"^p\d+$")


def is_leg_label(label: str) -> bool:
    """Whether a label names a leg or prefix control rather than one edge."""
    return bool(_LEG_LABEL.match(label))


def edge_labels(item: GraphItem) -> tuple[str, ...]:
    """Just the edge labels, in the order `sub_questions` and `correct_hops` are stored in."""
    return tuple(
        label for label, _ in graph_hop_specs(item)
        if label != FULL_HOP and not label.startswith("p")
    )


def graph_questions(item: GraphItem) -> dict[str, str]:
    """Each label's question text, so the runner looks one up instead of parsing the label."""
    out = {FULL_HOP: item.question}
    out.update(dict(zip(edge_labels(item), item.sub_questions, strict=True)))
    out.update({f"p{j + 1}": q for j, q in enumerate(item.leg_questions)})
    return out


# --- combinators -------------------------------------------------------------
_INT_RE = re.compile(r"^-?\d+$")


def comparable_value(node: Entity) -> int | None:
    """A leg terminal as the integer a comparison orders it by, or None when it will not parse."""
    text = node.name.strip()
    return int(text) if _INT_RE.match(text) else None


def winning_leg(spec: GraphSpec, terminals: Sequence[Entity]) -> int | None:
    """Which leg the combinator selects, or None when the item is degenerate."""
    if spec.combinator is not Combinator.COMPARE:
        raise NotImplementedError(f"{spec.combinator.value} is not built yet")
    values = [comparable_value(n) for n in terminals]
    if any(v is None for v in values):
        return None
    ints = [v for v in values if v is not None]
    # A tie has no unique answer, so the item is dropped rather than resolved by position.
    best = min(ints) if spec.order == "min" else max(ints)
    return ints.index(best) if ints.count(best) == 1 else None


# --- pure tuple -> item mapping (no network) ---------------------------------
def tuple_to_item(
    sources: Sequence[MultiHopItem],
    spec: GraphSpec,
    order: Sequence[int],
) -> GraphItem | None:
    """Map one k-tuple of source items to a `GraphItem`, or None when the combination is not
    unique.
    """
    terminals = [src.nodes[-1] for src in sources]
    won = winning_leg(spec, terminals)
    if won is None:
        return None
    nodes: list[Entity] = []
    spans: list[tuple[int, int]] = []
    measurable: list[int] = []
    for src in sources:
        start = len(nodes)
        for node in src.nodes:
            if node.qid:
                measurable.append(len(nodes))
            nodes.append(node)
        spans.append((start, len(nodes)))
    # The answer is appended rather than pointed at, so its index is the same for every item.
    nodes.append(sources[won].nodes[0])
    heads = [src.nodes[0].name for src in sources]
    values = [n.name for n in terminals]
    sub_questions = [q for src in sources for q in src.sub_questions]
    sub_questions.append(spec.combine_question(heads, values))
    return GraphItem(
        item_id=f"{spec.key}-" + "+".join(src.nodes[0].qid or "" for src in sources),
        dataset=spec.key,
        question=spec.question(heads, values),
        nodes=tuple(nodes),
        leg_spans=tuple(spans),
        sub_questions=tuple(sub_questions),
        # A leg's own composed question is the source pool's verbatim, which is what makes the
        # width-vs-depth contrast exact.
        leg_questions=tuple(src.question for src in sources),
        option_order=tuple(order),
        measurable=tuple(measurable),
        reasoning_type=spec.reasoning_type,
        aliases_expanded=all(src.aliases_expanded for src in sources),
    )


# --- screens -----------------------------------------------------------------
def _normalized(text: str) -> str:
    """A head surface reduced to what the answer matcher actually compares."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def options_collide(item: GraphItem) -> bool:
    """Whether one option's surface contains another's, which the containment matcher cannot
    score.
    """
    surfaces = [_normalized(h.name) for h in item.heads]
    if any(not s for s in surfaces):
        return True
    return any(
        a != b and (a in b or b in a)
        for i, a in enumerate(surfaces)
        for j, b in enumerate(surfaces)
        if i != j
    )


def legs_share_a_node(item: GraphItem) -> bool:
    """Whether two legs touch the same entity, which makes the question answerable in fewer hops."""
    seen: set[str] = set()
    for j in range(item.n_legs):
        qids = {n.qid for n in item.leg_nodes(j) if n.qid}
        if qids & seen:
            return True
        seen |= qids
    return False


def question_leaks(item: GraphItem) -> bool:
    """Whether the composed question states a node it should have made the model recover."""
    named = {h.name for h in item.heads}
    return any(
        n.name and n.name not in named and n.name in item.question
        for start, stop in item.leg_spans
        for n in item.nodes[start + 1 : stop]
    )


def _partition(
    items: Iterable[GraphItem], bad: Callable[[GraphItem], bool]
) -> tuple[list[GraphItem], list[GraphItem]]:
    """Split items into (kept, rejected) on a predicate, the shape every screen returns."""
    kept: list[GraphItem] = []
    dropped: list[GraphItem] = []
    for item in items:
        (dropped if bad(item) else kept).append(item)
    return kept, dropped


def partition_option_collisions(
    items: Iterable[GraphItem],
) -> tuple[list[GraphItem], list[GraphItem]]:
    """Split items into (kept, colliding), the latter having options the matcher cannot tell
    apart.
    """
    return _partition(items, options_collide)


def partition_shared_nodes(
    items: Iterable[GraphItem],
) -> tuple[list[GraphItem], list[GraphItem]]:
    """Split items into (kept, overlapping), the latter having two legs through one entity."""
    return _partition(items, legs_share_a_node)


def partition_question_leakage(
    items: Iterable[GraphItem],
) -> tuple[list[GraphItem], list[GraphItem]]:
    """Split items into (kept, leaked), the latter naming an intermediate in the question."""
    return _partition(items, question_leaks)


# --- sampling ----------------------------------------------------------------
def draw_tuples(
    pools: Sequence[Sequence[MultiHopItem]],
    seed: int = 0,
    limit: int | None = None,
) -> list[tuple[list[MultiHopItem], list[int]]]:
    """Draw disjoint k-tuples, one source item per leg, so no item appears in two questions."""
    rng = random.Random(seed)
    if len({id(p) for p in pools}) == 1:
        # A homogeneous spec partitions one shuffled pool, which is what keeps the draws disjoint.
        shuffled = list(pools[0])
        rng.shuffle(shuffled)
        k = len(pools)
        groups = [shuffled[i : i + k] for i in range(0, len(shuffled) - k + 1, k)]
    else:
        shuffles = []
        for pool in pools:
            copy = list(pool)
            rng.shuffle(copy)
            shuffles.append(copy)
        groups = [list(g) for g in zip(*shuffles, strict=False)]
    out = []
    for group in groups:
        order = list(range(len(group)))
        # The permutation is what makes the answer's position uniform over the legs.
        rng.shuffle(order)
        out.append(([group[i] for i in order], order))
        if limit is not None and len(out) >= limit:
            break
    return out


def build_graph_items(
    spec: GraphSpec,
    sources: Sequence[Sequence[MultiHopItem]],
    seed: int = 0,
    limit: int | None = None,
) -> list[GraphItem]:
    """Sample k-tuples into items, dropping every tuple the combinator cannot answer uniquely."""
    items = []
    for group, order in draw_tuples(sources, seed=seed, limit=limit):
        item = tuple_to_item(group, spec, order)
        if item is not None:
            items.append(item)
    return items


# --- registry ----------------------------------------------------------------
_SCHOOL_YEAR_COMPARE = GraphSpec(
    legs=(Leg(pool="work_author_school_year"), Leg(pool="work_author_school_year")),
    combinator=Combinator.COMPARE,
    order="min",
    question_tmpl=(
        "Of {head1} and {head2}, which was written by the author who studied at the school "
        "founded earlier?"
    ),
    combine_q_tmpl=(
        "The author of {head1} studied at a school founded in {value1}, and the author of "
        "{head2} at a school founded in {value2}. Which of the two schools was founded "
        "earlier — answer with the title of the corresponding work."
    ),
)

_SCHOOL_YEAR_COMPARE_3 = GraphSpec(
    legs=(
        Leg(pool="work_author_school_year"),
        Leg(pool="work_author_school_year"),
        Leg(pool="work_author_school_year"),
    ),
    combinator=Combinator.COMPARE,
    order="max",
    question_tmpl=(
        "Of {head1}, {head2} and {head3}, which was written by the author who studied at the "
        "school founded most recently?"
    ),
    combine_q_tmpl=(
        "The author of {head1} studied at a school founded in {value1}, the author of {head2} "
        "in {value2}, and the author of {head3} in {value3}. Which of the three schools was "
        "founded most recently — answer with the title of the corresponding work."
    ),
)

# The leg count is part of the slug, so two widths over one pool are two datasets.
GRAPH_SPECS: dict[str, GraphSpec] = {
    spec.key: spec for spec in (_SCHOOL_YEAR_COMPARE, _SCHOOL_YEAR_COMPARE_3)
}


def load_sources(spec: GraphSpec, root: Path | None = None) -> list[list[MultiHopItem]]:
    """Each leg's source pool, loaded once per distinct pool so a homogeneous spec shares one
    list.
    """
    cache: dict[str, list[MultiHopItem]] = {}
    for pool in spec.pools:
        if pool not in cache:
            cache[pool] = load_multihop_items(items_path(pool, root=root))
    return [cache[pool] for pool in spec.pools]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", choices=list(GRAPH_SPECS), default=_SCHOOL_YEAR_COMPARE.key)
    ap.add_argument("--seed", type=int, default=0, help="the draw's seed, frozen into the pool")
    ap.add_argument("--limit", type=int, default=None, help="stop after this many tuples")
    ap.add_argument("--out", type=Path, default=None, help="override the output jsonl path")
    ap.add_argument("--keep-collisions", action="store_true",
                    help="keep items whose options the containment matcher cannot tell apart")
    ap.add_argument("--keep-shared", action="store_true",
                    help="keep items whose legs run through one shared entity")
    ap.add_argument("--keep-leaks", action="store_true",
                    help="keep items whose question states one of its own intermediates")
    args = ap.parse_args()

    spec = GRAPH_SPECS[args.spec]
    out = args.out or items_path(spec.key, create=True)
    sources = load_sources(spec)
    print(f"[{spec.key}] {spec.n_legs} legs over "
          f"{', '.join(f'{p} ({len(s)})' for p, s in zip(spec.pools, sources, strict=True))}")
    drawn = draw_tuples(sources, seed=args.seed, limit=args.limit)
    items = build_graph_items(spec, sources, seed=args.seed, limit=args.limit)
    print(f"[{spec.key}] {len(drawn)} tuples -> {len(items)} items with a unique winner "
          f"({len(drawn) - len(items)} dropped as ties or unparsed values)")
    if not args.keep_shared:
        items, shared = partition_shared_nodes(items)
        print(f"[{spec.key}] dropped {len(shared)} items whose legs share an entity "
              f"({100 * len(shared) / max(len(items) + len(shared), 1):.1f}%)")
    if not args.keep_collisions:
        items, colliding = partition_option_collisions(items)
        print(f"[{spec.key}] dropped {len(colliding)} items with indistinguishable options "
              f"({100 * len(colliding) / max(len(items) + len(colliding), 1):.1f}%), e.g. "
              + "; ".join(" / ".join(h.name for h in i.heads) for i in colliding[:2]))
    if not args.keep_leaks:
        items, leaked = partition_question_leakage(items)
        print(f"[{spec.key}] dropped {len(leaked)} items naming their own intermediate "
              f"({100 * len(leaked) / max(len(items) + len(leaked), 1):.1f}%)")
    dump_graph_items(items, out)

    won = [next(j for j in range(item.n_legs)
                if item.leg_nodes(j)[0].qid == item.answer.qid) for item in items]
    share = [100 * won.count(j) / max(len(won), 1) for j in range(spec.n_legs)]
    print(f"[{spec.key}] wrote {len(items)} items -> {out}")
    print(f"[{spec.key}] answer position: "
          + ", ".join(f"leg {j + 1} {s:.1f}%" for j, s in enumerate(share))
          + f" (a guessing floor of {100 / spec.n_legs:.1f}%)")
    for it in items[:3]:
        print(f"  {it.item_id}: {it.question} -> {it.answer.name}")


if __name__ == "__main__":
    main()
