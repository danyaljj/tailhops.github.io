"""jsonl persistence for BrowseComp items and results, mirroring `data.dataset` and `eval.io`."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from comptail.browsecomp.schema import BrowseCompItem, BrowseCompResult


def item_to_dict(i: BrowseCompItem) -> dict:
    return {
        "item_id": i.item_id,
        "dataset": i.dataset,
        "question": i.question,
        "answer": i.answer,
        "canary": i.canary,
    }


def item_from_dict(d: dict) -> BrowseCompItem:
    return BrowseCompItem(
        item_id=d["item_id"],
        dataset=d["dataset"],
        question=d["question"],
        answer=d["answer"],
        canary=d.get("canary", ""),
    )


def dump_items(items: Iterable[BrowseCompItem], path: str | Path) -> Path:
    """Write items as jsonl (one object per line). Returns the path."""
    return _dump(items, path, item_to_dict)


def load_items(path: str | Path) -> list[BrowseCompItem]:
    """Read a jsonl file written by `dump_items` back into `BrowseCompItem`s."""
    return [item_from_dict(d) for d in _load(path)]


def result_to_dict(r: BrowseCompResult) -> dict:
    return {
        "item_id": r.item_id,
        "dataset": r.dataset,
        "condition": r.condition,
        "correct_match": r.correct_match,
        "extracted": r.extracted,
        "confidence": r.confidence,
        "gold_in_snippets": r.gold_in_snippets,
        "n_searches": r.n_searches,
        "model": r.model,
        "effort": r.effort,
        "correct_judge": r.correct_judge,
        "judge_model": r.judge_model,
    }


def result_from_dict(d: dict) -> BrowseCompResult:
    judged = d.get("correct_judge")
    return BrowseCompResult(
        item_id=d["item_id"],
        dataset=d["dataset"],
        condition=d["condition"],
        correct_match=bool(d["correct_match"]),
        extracted=d.get("extracted", ""),
        confidence=d.get("confidence"),
        gold_in_snippets=bool(d.get("gold_in_snippets", False)),
        n_searches=int(d.get("n_searches", 0)),
        model=d.get("model", ""),
        effort=d.get("effort"),
        # Absent in an unjudged run, and None there means "not judged" rather than "incorrect".
        correct_judge=None if judged is None else bool(judged),
        judge_model=d.get("judge_model", ""),
    )


def dump_results(results: Iterable[BrowseCompResult], path: str | Path) -> Path:
    """Write results as jsonl (one object per line). Returns the path."""
    return _dump(results, path, result_to_dict)


def load_results(path: str | Path) -> list[BrowseCompResult]:
    """Read a jsonl file written by `dump_results` (or the judge) back into `BrowseCompResult`s."""
    return [result_from_dict(d) for d in _load(path)]


def _dump(rows: Iterable, path: str | Path, to_dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(to_dict(row), ensure_ascii=False) + "\n")
    return path


def _load(path: str | Path) -> list[dict]:
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
