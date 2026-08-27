"""Frozen-eval persistence: `ItemResult`s <-> jsonl, so `analysis` can join on `item_id` without re-
running the model.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from comptail.eval.runner import HopTrace, ItemResult, ItemTrace, SearchCall


def result_to_dict(r: ItemResult) -> dict:
    return {
        "item_id": r.item_id,
        "dataset": r.dataset,
        "condition": r.condition,
        "correct_full": r.correct_full,
        # Both are written at every chain length, so a reader never infers the hop count.
        "correct_hops": list(r.correct_hops),
        "correct_prefixes": list(r.correct_prefixes),
        "conf_full": r.conf_full,
        # provenance for multi-model / multi-effort sweeps
        "model": r.model,
        "effort": r.effort,
    }


def result_from_dict(d: dict) -> ItemResult:
    return ItemResult(
        item_id=d["item_id"],
        dataset=d["dataset"],
        condition=d["condition"],
        correct_full=bool(d["correct_full"]),
        correct_hops=tuple(bool(x) for x in d["correct_hops"]),
        correct_prefixes=tuple(bool(x) for x in d.get("correct_prefixes", ())),
        conf_full=d.get("conf_full"),
        # optional: absent in legacy (pre-sweep) result files
        model=d.get("model", ""),
        effort=d.get("effort"),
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


# --- raw reasoning traces (inspection-only, kept out of the results table) ----
# A separate artifact from results_*.jsonl, since full traces are large and the join never reads
# them.
def trace_to_dict(t: ItemTrace) -> dict:
    return {
        "item_id": t.item_id,
        "dataset": t.dataset,
        "model": t.model,
        "effort": t.effort,
        "hops": [
            {
                "which": h.which,
                "question": h.question,
                "gold": h.gold,
                "text": h.text,
                "extracted": h.extracted,
                "correct": h.correct,
                "n_gen_tokens": h.n_gen_tokens,
                "n_thinking_tokens": h.n_thinking_tokens,
                "trace_closed": h.trace_closed,
                "n_turns": h.n_turns,
                # Omitted entirely for single-pass runs, keeping their traces byte-identical.
                **({"searches": [_search_to_dict(s) for s in h.searches]} if h.searches else {}),
                **({"final_text": h.final_text} if h.final_text else {}),
            }
            for h in t.hops
        ],
    }


def _search_to_dict(s: SearchCall) -> dict:
    return {
        "turn": s.turn,
        "query": s.query,
        "results": list(s.results),
        "gold_in_snippets": s.gold_in_snippets,
        "ok": s.ok,
    }


def _search_from_dict(d: dict) -> SearchCall:
    return SearchCall(
        turn=int(d["turn"]),
        query=d["query"],
        results=tuple(d.get("results", ())),
        gold_in_snippets=bool(d.get("gold_in_snippets", False)),
        ok=bool(d.get("ok", True)),
    )


def trace_from_dict(d: dict) -> ItemTrace:
    return ItemTrace(
        item_id=d["item_id"],
        dataset=d["dataset"],
        model=d.get("model", ""),
        effort=d.get("effort"),
        hops=[
            HopTrace(
                which=h["which"],
                question=h["question"],
                gold=h.get("gold", ""),
                text=h["text"],
                extracted=h["extracted"],
                correct=bool(h["correct"]),
                n_gen_tokens=int(h["n_gen_tokens"]),
                # Zero, not a guess, in traces written before the split (see CLAUDE.md).
                n_thinking_tokens=int(h.get("n_thinking_tokens", 0)),
                trace_closed=bool(h.get("trace_closed", "</think>" in h["text"])),
                n_turns=int(h.get("n_turns", 1)),
                # Absent in every single-pass trace file, hence the empty default.
                searches=[_search_from_dict(s) for s in h.get("searches", [])],
                final_text=h.get("final_text", ""),
            )
            for h in d["hops"]
        ],
    )


def dump_traces(traces: Iterable[ItemTrace], path: str | Path) -> Path:
    """Write raw per-item reasoning traces as jsonl. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for t in traces:
            fh.write(json.dumps(trace_to_dict(t), ensure_ascii=False) + "\n")
    return path


def load_traces(path: str | Path) -> list[ItemTrace]:
    """Read a jsonl file written by `dump_traces` back into `ItemTrace`s."""
    path = Path(path)
    traces: list[ItemTrace] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                traces.append(trace_from_dict(json.loads(line)))
    return traces
