"""Load the model responses the paper's figures are drawn from."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from comptail.analysis.evalset import DESIGN, FILL, drawn_items, restrict, run_files
from comptail.eval.scoring import extract_final_answer, is_correct

QWEN_EFFORTS = ["none", "low", "medium", "xhigh"]
ASTRA_EFFORTS = ["low", "medium", "high", "max"]
# Astra's low/medium/high and its max level were run separately.
ASTRA_RUNS = ["gateway_gpt-6-astra", "gateway_gpt-6-astra_max"]


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSON-lines file, skipping a last line that a running job had not finished writing."""
    rows = []
    for line in path.read_bytes().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def check_against_design(data: pd.DataFrame) -> None:
    """Check that each question's hops, decade and chain match what the design drew."""
    drawn = drawn_items(["item_id", "hops", "bucket", "split"])
    check = data.drop_duplicates("item_id").merge(drawn, on="item_id", suffixes=("", "_drawn"),
                                                  validate="one_to_one")
    for column in ("hops", "bucket", "split"):
        assert check[column].eq(check[f"{column}_drawn"]).all(), column


def qwen_closed_book() -> pd.DataFrame:
    """Qwen3.8-27B's closed-book answer to every evaluation question at every effort level."""
    keep = ("item_id", "dataset", "hops", "bucket", "pv_geomean", "effort", "correct_full",
            "reasoning_tokens")
    rows = [{k: r[k] for k in keep} for path in run_files("native", "results-*.jsonl")
            for r in map(json.loads, path.open(encoding="utf-8"))]
    data = pd.DataFrame(rows).rename(columns={"dataset": "split", "correct_full": "correct"})
    n_drawn = len(drawn_items(["item_id"]))
    assert len(data) == len(QWEN_EFFORTS) * n_drawn
    assert not data.duplicated(["item_id", "effort"]).any()
    assert data.groupby("item_id").size().eq(len(QWEN_EFFORTS)).all()
    check_against_design(data)
    return restrict(data)


def astra(only_where_max_answered: bool = True) -> pd.DataFrame:
    """GPT-6-Astra's closed-book answers, by default only on the questions its max level reached."""
    paths = [DESIGN / run / "results.jsonl" for run in ASTRA_RUNS]
    paths += [FILL / run / "results.jsonl" for run in ASTRA_RUNS if (FILL / run).exists()]
    data = pd.concat([pd.read_json(p, lines=True) for p in paths]).rename(
        columns={"dataset": "split", "correct_full": "correct"})
    assert data.model.eq("gpt-6-astra").all() and set(data.effort) == set(ASTRA_EFFORTS)
    assert not data.duplicated(["item_id", "effort"]).any()
    if only_where_max_answered:
        data = data[data.item_id.isin(data.item_id[data.effort == "max"])]
        assert data.groupby("item_id").effort.nunique().eq(len(ASTRA_EFFORTS)).all()
        check_against_design(data)
    return restrict(data)


def qwen_closed_book_last_line(keep: set[str]) -> pd.DataFrame:
    """Qwen's closed-book answers on `keep`, rescored by the last answer line as open-book is."""
    golds = {r["item_id"]: r["golds"] for r in read_jsonl(DESIGN / "native/prompts.jsonl")}
    rows = []
    for path in sorted((DESIGN / "native").glob("results-*.jsonl")):
        for r in read_jsonl(path):
            if r["item_id"] not in keep:
                continue
            _, closed, after = r["text"].partition("</think>")
            visible = after if closed else r["text"]
            answer = extract_final_answer(visible)
            rows.append({"item_id": r["item_id"], "split": r["dataset"], "hops": r["hops"],
                         "bucket": r["bucket"], "effort": r["effort"],
                         "correct": bool(r["answer_complete"]
                                         and is_correct(answer, golds[r["item_id"]]))})
    return restrict(pd.DataFrame(rows))
