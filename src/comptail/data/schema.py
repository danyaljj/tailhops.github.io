"""The canonical unit of analysis: a 2-hop item with its head/bridge/answer."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Entity:
    """A surface entity plus its aliases (for surface-form OR expansion)."""

    name: str
    qid: str | None = None          # Wikidata id when known
    aliases: tuple[str, ...] = ()   # populated by freq.aliases
    # Exact page title the pageviews instrument keys on; None -> fall back to name.
    wiki_title: str | None = None

    def surface_forms(self) -> tuple[str, ...]:
        seen: dict[str, None] = {}
        for s in (self.name, *self.aliases):
            if s:
                seen.setdefault(s, None)
        return tuple(seen)


@dataclass(frozen=True)
class TwoHopItem:
    """One 2-hop question: `head` is named, `bridge` is the unstated intermediate, `answer` is the
    target.
    """

    item_id: str
    dataset: str                    # e.g. "work_author_birthplace"
    question: str
    head: Entity
    bridge: Entity
    answer: Entity

    # Single-hop control. Hop A: head -> bridge. Hop B: bridge -> answer.
    sub_q_a: str | None = None
    sub_q_b: str | None = None

    # Item provenance/shape tag (e.g. "2hop_template") — used to filter.
    reasoning_type: str | None = None

    aliases_expanded: bool = field(default=False, compare=False)

    def entities(self) -> tuple[Entity, Entity, Entity]:
        return (self.head, self.bridge, self.answer)

    def has_subquestions(self) -> bool:
        return bool(self.sub_q_a and self.sub_q_b)


@dataclass(frozen=True)
class MultiHopItem:
    """One N-hop question: `nodes` runs head -> bridges -> answer, with one sub-question per hop."""

    item_id: str
    dataset: str
    question: str
    # head, bridge(s), answer — length is n_hops + 1, so a 3-hop item carries four nodes.
    nodes: tuple[Entity, ...]
    # Single-hop controls, one per hop, each naming only that hop's source node.
    sub_questions: tuple[str, ...] = ()
    # Intermediate prefixes of length 2..n_hops-1, which isolate the LAST composition step.
    prefix_questions: tuple[str, ...] = ()
    # The rendered literal disambiguating the head, e.g. a film's release year, if the spec uses
    # one.
    head_qualifier: str | None = None

    reasoning_type: str | None = None
    aliases_expanded: bool = field(default=False, compare=False)

    @property
    def head(self) -> Entity:
        return self.nodes[0]

    @property
    def answer(self) -> Entity:
        return self.nodes[-1]

    @property
    def bridges(self) -> tuple[Entity, ...]:
        """The unstated intermediates, where the compositional penalty is predicted to sit."""
        return self.nodes[1:-1]

    @property
    def n_hops(self) -> int:
        return len(self.nodes) - 1

    def entities(self) -> tuple[Entity, ...]:
        return self.nodes

    def entity_nodes(self) -> tuple[Entity, ...]:
        """The nodes the pageviews axis can measure, excluding a literal terminal (which has no
        QID).
        """
        return tuple(n for n in self.nodes if n.qid)

    def has_subquestions(self) -> bool:
        return len(self.sub_questions) == self.n_hops and all(self.sub_questions)


@dataclass(frozen=True)
class GraphItem:
    """One parallel question: `nodes` holds every leg's path in leg-major order, then the answer."""

    item_id: str
    dataset: str
    question: str
    # Each leg's nodes end to end, then the answer, which duplicates the node the combinator picks.
    nodes: tuple[Entity, ...]
    # One `(start, stop)` half-open span into `nodes` per leg, so a leg reads without the spec.
    leg_spans: tuple[tuple[int, int], ...] = ()
    # Single-hop controls, one per edge in the spec's frozen order, the combinator's coming last.
    sub_questions: tuple[str, ...] = ()
    # Each leg's own composed question, held as one fact by the over-legs penalty.
    leg_questions: tuple[str, ...] = ()
    # Which source item filled each leg, so a comparison's answer position is auditable.
    option_order: tuple[int, ...] = ()
    # Indices into `nodes` the pageviews axis can measure, excluding the duplicated answer.
    measurable: tuple[int, ...] = ()

    reasoning_type: str | None = None
    aliases_expanded: bool = field(default=False, compare=False)

    @property
    def answer(self) -> Entity:
        return self.nodes[-1]

    @property
    def n_legs(self) -> int:
        return len(self.leg_spans)

    @property
    def n_hops(self) -> int:
        """Every edge the question spans, the combinator's own step included."""
        return len(self.sub_questions)

    @property
    def heads(self) -> tuple[Entity, ...]:
        """The one node of each leg the composed question is allowed to name."""
        return tuple(self.nodes[start] for start, _ in self.leg_spans)

    @property
    def bridges(self) -> tuple[Entity, ...]:
        """The unstated intermediates of every leg, where the compositional penalty is predicted
        to sit.
        """
        return tuple(n for start, stop in self.leg_spans for n in self.nodes[start + 1 : stop])

    def leg_nodes(self, leg: int) -> tuple[Entity, ...]:
        start, stop = self.leg_spans[leg]
        return self.nodes[start:stop]

    def entities(self) -> tuple[Entity, ...]:
        return self.nodes

    def entity_nodes(self) -> tuple[Entity, ...]:
        """The nodes the pageviews axis can measure, excluding literals and the duplicated
        answer.
        """
        return tuple(self.nodes[i] for i in self.measurable)

    def has_subquestions(self) -> bool:
        return len(self.sub_questions) == self.n_hops and all(self.sub_questions)
