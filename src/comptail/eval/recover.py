"""Patch empty gateway completions by re-asking only the composed question, never the per-hop
single-fact controls or prefixes — a targeted fix for a sweep whose fail-soft wrapper recorded a
rate-limited request as an empty completion (see CLAUDE.md's gateway fail-soft note), costing one
request per item instead of up to `n_hops + n_prefixes + 1`.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from comptail import config
from comptail.eval.model import Generation, load_backend
from comptail.eval.runner import (
    FULL_HOP,
    Condition,
    build_prompt,
    golds_for,
    load_split_items,
)
from comptail.eval.scoring import has_closed_trace, is_correct


def _read_jsonl(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["item_id"]] = rec
    return out


def _write_jsonl(path: Path, records: dict[str, dict]) -> None:
    lines = [json.dumps(records[k], ensure_ascii=False) for k in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def failing_ids(traces: dict[str, dict]) -> list[str]:
    """item_ids whose composed question got an empty completion."""
    out = []
    for item_id, rec in traces.items():
        full = next((h for h in rec["hops"] if h["which"] == FULL_HOP), None)
        if full is not None and full["text"] == "":
            out.append(item_id)
    return out


def find_combos(root: Path) -> list[tuple[Path, Path, str]]:
    """(results_path, traces_path, split) for every trace file under root with >=1 empty full-hop
    completion, in a stable (sorted) order so a slurm array index always picks the same combo.
    """
    out = []
    for tp in sorted(root.glob("*/*/closed-book/*/traces_*.jsonl")):
        split = tp.name[len("traces_") : -len(".jsonl")]
        rp = tp.parent / f"results_{split}.jsonl"
        traces = _read_jsonl(tp)
        if failing_ids(traces):
            out.append((rp, tp, split))
    return out


def recover_combo(
    results_path: Path, traces_path: Path, split: str, *, model: str, base_url: str | None,
    api_key: str | None, concurrency: int,
) -> tuple[int, int]:
    """Re-ask only the composed question for every item in this combo whose full-hop completion
    was empty, patching just that hop in place. Returns (n_attempted, n_recovered).
    """
    traces = _read_jsonl(traces_path)
    results = _read_jsonl(results_path)
    ids = failing_ids(traces)
    if not ids:
        return 0, 0

    # The reasoning effort lives in the directory name (.../closed-book/<effort>/traces_*.jsonl).
    effort = traces_path.parent.name

    items = {it.item_id: it for it in load_split_items(split) if it.item_id in set(ids)}
    backend = load_backend(
        "openai", model=model, base_url=base_url, api_key=api_key,
        reasoning_effort=effort, max_completion_tokens=config.GATEWAY_MAX_COMPLETION_TOKENS,
        concurrency=concurrency,
    )

    def _one(item_id: str) -> tuple[str, Generation]:
        item = items[item_id]
        prompt = build_prompt(item, FULL_HOP, Condition.DIRECT)
        return item_id, backend.generate(prompt)

    n_recovered = 0
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for item_id, gen in pool.map(_one, ids):
            item = items[item_id]
            golds = golds_for(item, FULL_HOP)
            correct = is_correct(gen.text, golds)
            if gen.text:
                n_recovered += 1
            if item_id in results:
                results[item_id]["correct_full"] = correct
                results[item_id]["conf_full"] = None
            if item_id in traces:
                for h in traces[item_id]["hops"]:
                    if h["which"] == FULL_HOP:
                        h["text"] = gen.reasoning_summary if gen.reasoning_summary is not None else gen.text
                        h["extracted"] = gen.text
                        h["correct"] = correct
                        h["n_gen_tokens"] = gen.n_generated
                        h["n_thinking_tokens"] = gen.n_thinking
                        h["trace_closed"] = (
                            gen.finish_reason != "length" if gen.finish_reason is not None
                            else has_closed_trace(gen.text)
                        )
                        break

    _write_jsonl(results_path, results)
    _write_jsonl(traces_path, traces)
    return len(ids), n_recovered


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="python -m comptail.eval.recover",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--results-root", required=True, help="the .../results/{model} tree to scan")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument(
        "--index", type=int, default=None,
        help="process only the Nth combo with failures (0-based, sorted) — one slurm array task",
    )
    ap.add_argument(
        "--list", action="store_true", help="print how many combos still have failures, and exit",
    )
    args = ap.parse_args()

    root = Path(args.results_root)
    combos = find_combos(root)

    if args.list:
        print(len(combos))
        return

    if args.index is not None:
        if args.index >= len(combos):
            print(f"index {args.index} >= {len(combos)} combos with failures, nothing to do")
            return
        combos = [combos[args.index]]

    base_url = args.base_url or config.GATEWAY_BASE_URL
    for results_path, traces_path, split in combos:
        print(f">>> {traces_path.parents[3].name}/{split}/{traces_path.parent.name}")
        n_attempted, n_recovered = recover_combo(
            results_path, traces_path, split, model=args.model, base_url=base_url,
            api_key=config.GATEWAY_API_KEY, concurrency=args.concurrency,
        )
        print(f"    -> {n_recovered}/{n_attempted} recovered")


if __name__ == "__main__":
    main()
