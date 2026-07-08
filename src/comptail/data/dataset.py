"""Frozen-dataset persistence: `TwoHopItem`s <-> jsonl.

The `data` stage normalizes benchmark rows to `TwoHopItem`s and expands aliases;
this module freezes that result to disk (one JSON object per line) so it becomes
a stable, reproducible artifact the eval reads without re-hitting the HF Hub or
Wikipedia. `item_id` is preserved verbatim — it is the join key `analysis` uses
to meet the frequency table.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from comptail.data.schema import Entity, TwoHopItem


def _entity_to_dict(e: Entity) -> dict:
    return {
        "name": e.name,
        "qid": e.qid,
        "aliases": list(e.aliases),
        "wiki_title": e.wiki_title,
    }


def _entity_from_dict(d: dict) -> Entity:
    return Entity(
        name=d["name"],
        qid=d.get("qid"),
        aliases=tuple(d.get("aliases") or ()),
        wiki_title=d.get("wiki_title"),
    )


def item_to_dict(item: TwoHopItem) -> dict:
    return {
        "item_id": item.item_id,
        "dataset": item.dataset,
        "question": item.question,
        "head": _entity_to_dict(item.head),
        "bridge": _entity_to_dict(item.bridge),
        "answer": _entity_to_dict(item.answer),
        "sub_q_a": item.sub_q_a,
        "sub_q_b": item.sub_q_b,
        "reasoning_type": item.reasoning_type,
        "aliases_expanded": item.aliases_expanded,
    }


def item_from_dict(d: dict) -> TwoHopItem:
    return TwoHopItem(
        item_id=d["item_id"],
        dataset=d["dataset"],
        question=d["question"],
        head=_entity_from_dict(d["head"]),
        bridge=_entity_from_dict(d["bridge"]),
        answer=_entity_from_dict(d["answer"]),
        sub_q_a=d.get("sub_q_a"),
        sub_q_b=d.get("sub_q_b"),
        reasoning_type=d.get("reasoning_type"),
        aliases_expanded=d.get("aliases_expanded", False),
    )


def dump_items(items: Iterable[TwoHopItem], path: str | Path) -> Path:
    """Write items as jsonl (one object per line). Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item_to_dict(item), ensure_ascii=False) + "\n")
    return path


def load_items(path: str | Path) -> list[TwoHopItem]:
    """Read a jsonl file written by `dump_items` back into `TwoHopItem`s."""
    path = Path(path)
    items: list[TwoHopItem] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(item_from_dict(json.loads(line)))
    return items
