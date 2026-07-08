"""The canonical unit of analysis: a 2-hop item with its head/bridge/answer.

Both 2WikiMultihopQA and MuSiQue are normalized into `TwoHopItem` so the rest
of the pipeline is dataset-agnostic. The single-hop sub-questions (`sub_q_a`,
`sub_q_b`) are what make the compositional penalty measurable — MuSiQue ships
them directly; for 2Wiki they are templated from the extracted triples.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Entity:
    """A surface entity plus its aliases (for infini-gram OR expansion)."""

    name: str
    qid: str | None = None          # Wikidata id when known
    aliases: tuple[str, ...] = ()   # populated by freq.aliases
    # Canonical English-Wikipedia page title, kept separate from `name` because
    # the pageviews instrument keys on the exact title (e.g. "Mercury (element)")
    # while `name` is the clean question surface form. None -> fall back to name.
    wiki_title: str | None = None

    def surface_forms(self) -> tuple[str, ...]:
        seen: dict[str, None] = {}
        for s in (self.name, *self.aliases):
            if s:
                seen.setdefault(s, None)
        return tuple(seen)


@dataclass(frozen=True)
class TwoHopItem:
    """One 2-hop question, normalized across datasets.

    Slots follow the plan: `head` is named in the question, `bridge` is the
    intermediate entity the model must produce on its own, `answer` is the
    final target.
    """

    item_id: str
    dataset: str                    # "2wiki" | "musique"
    question: str
    head: Entity
    bridge: Entity
    answer: Entity

    # Single-hop control. Hop A: head -> bridge. Hop B: bridge -> answer.
    sub_q_a: str | None = None
    sub_q_b: str | None = None

    # 2Wiki reasoning type ("bridge"/"inference"/...) — used to filter.
    reasoning_type: str | None = None

    aliases_expanded: bool = field(default=False, compare=False)

    def entities(self) -> tuple[Entity, Entity, Entity]:
        return (self.head, self.bridge, self.answer)

    def has_subquestions(self) -> bool:
        return bool(self.sub_q_a and self.sub_q_b)
