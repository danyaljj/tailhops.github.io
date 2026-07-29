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
    dataset: str                    # e.g. "wd_birthplace"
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
