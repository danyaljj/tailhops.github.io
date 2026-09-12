"""Frozen-split persistence: `TwoHopItem`s <-> jsonl, preserving `item_id` as the analysis join
key.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from comptail.data.schema import Entity, GraphItem, MultiHopItem, TwoHopItem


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


def multihop_to_dict(item: MultiHopItem) -> dict:
    return {
        "item_id": item.item_id,
        "dataset": item.dataset,
        "question": item.question,
        "nodes": [_entity_to_dict(e) for e in item.nodes],
        "sub_questions": list(item.sub_questions),
        "prefix_questions": list(item.prefix_questions),
        "head_qualifier": item.head_qualifier,
        "reasoning_type": item.reasoning_type,
        "aliases_expanded": item.aliases_expanded,
    }


def multihop_from_dict(d: dict) -> MultiHopItem:
    return MultiHopItem(
        item_id=d["item_id"],
        dataset=d["dataset"],
        question=d["question"],
        nodes=tuple(_entity_from_dict(e) for e in d["nodes"]),
        sub_questions=tuple(d.get("sub_questions") or ()),
        prefix_questions=tuple(d.get("prefix_questions") or ()),
        head_qualifier=d.get("head_qualifier"),
        reasoning_type=d.get("reasoning_type"),
        aliases_expanded=d.get("aliases_expanded", False),
    )


def graph_to_dict(item: GraphItem) -> dict:
    return {
        "item_id": item.item_id,
        "dataset": item.dataset,
        "question": item.question,
        "nodes": [_entity_to_dict(e) for e in item.nodes],
        "leg_spans": [list(span) for span in item.leg_spans],
        "sub_questions": list(item.sub_questions),
        "leg_questions": list(item.leg_questions),
        "option_order": list(item.option_order),
        "measurable": list(item.measurable),
        "reasoning_type": item.reasoning_type,
        "aliases_expanded": item.aliases_expanded,
    }


def graph_from_dict(d: dict) -> GraphItem:
    return GraphItem(
        item_id=d["item_id"],
        dataset=d["dataset"],
        question=d["question"],
        nodes=tuple(_entity_from_dict(e) for e in d["nodes"]),
        leg_spans=tuple((int(a), int(b)) for a, b in d.get("leg_spans") or ()),
        sub_questions=tuple(d.get("sub_questions") or ()),
        leg_questions=tuple(d.get("leg_questions") or ()),
        option_order=tuple(int(i) for i in d.get("option_order") or ()),
        measurable=tuple(int(i) for i in d.get("measurable") or ()),
        reasoning_type=d.get("reasoning_type"),
        aliases_expanded=d.get("aliases_expanded", False),
    )


def dump_graph_items(items: Iterable[GraphItem], path: str | Path) -> Path:
    """Write parallel items as jsonl (one object per line). Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(graph_to_dict(item), ensure_ascii=False) + "\n")
    return path


def load_graph_items(path: str | Path) -> list[GraphItem]:
    """Read a jsonl file written by `dump_graph_items` back into `GraphItem`s."""
    path = Path(path)
    items: list[GraphItem] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(graph_from_dict(json.loads(line)))
    return items


def dump_multihop_items(items: Iterable[MultiHopItem], path: str | Path) -> Path:
    """Write N-hop items as jsonl (one object per line). Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(multihop_to_dict(item), ensure_ascii=False) + "\n")
    return path


def load_multihop_items(path: str | Path) -> list[MultiHopItem]:
    """Read a jsonl file written by `dump_multihop_items` back into `MultiHopItem`s."""
    path = Path(path)
    items: list[MultiHopItem] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(multihop_from_dict(json.loads(line)))
    return items


def dump_items(items: Iterable[TwoHopItem], path: str | Path) -> Path:
    """Write items as jsonl (one object per line). Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item_to_dict(item), ensure_ascii=False) + "\n")
    return path


def sniff_item_kind(path: str | Path) -> str:
    """The item shape a jsonl file actually holds, read off its first row's own keys, since a
    webapp-built split's slug can go unregistered even though its content is real."""
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if "leg_spans" in d:
                return "graph"
            if "nodes" in d:
                return "chain"
            if "head" in d:
                return "twohop"
            return "unknown"
    return "empty"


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
