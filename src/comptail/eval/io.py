"""Frozen-eval persistence: `ItemResult`s <-> jsonl.

The eval stage produces the *dependent* variables — per-item 2-hop / single-hop
correctness. This module freezes them to disk (one JSON object per line) so
`analysis` can join them to the frequency table on `item_id` without re-running
the model. Mirrors `data.dataset` for `TwoHopItem`s.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from comptail.eval.runner import ItemResult


def result_to_dict(r: ItemResult) -> dict:
    return {
        "item_id": r.item_id,
        "dataset": r.dataset,
        "condition": r.condition,
        "correct_2hop": r.correct_2hop,
        "correct_a": r.correct_a,
        "correct_b": r.correct_b,
        "conf_2hop": r.conf_2hop,
    }


def result_from_dict(d: dict) -> ItemResult:
    return ItemResult(
        item_id=d["item_id"],
        dataset=d["dataset"],
        condition=d["condition"],
        correct_2hop=bool(d["correct_2hop"]),
        correct_a=bool(d["correct_a"]),
        correct_b=bool(d["correct_b"]),
        conf_2hop=d.get("conf_2hop"),
    )


def dump_results(results: Iterable[ItemResult], path: str | Path) -> Path:
    """Write results as jsonl (one object per line). Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(result_to_dict(r), ensure_ascii=False) + "\n")
    return path


def load_results(path: str | Path) -> list[ItemResult]:
    """Read a jsonl file written by `dump_results` back into `ItemResult`s."""
    path = Path(path)
    results: list[ItemResult] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                results.append(result_from_dict(json.loads(line)))
    return results
