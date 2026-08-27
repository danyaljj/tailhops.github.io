"""Inspect the cached reasoning traces to answer whether more reasoning effort is actually being
*spent*, via a per-effort token summary, a histogram, and optional example traces.
"""

from __future__ import annotations

import argparse

import numpy as np

from comptail.analysis.plots import REASONING_MODEL_DEFAULT, plot_token_hist
from comptail.config import CLOSED_BOOK, OPEN_BOOK
from comptail.data.naming import DEFAULT_DATASET
from comptail.data.paths import out_path_for
from comptail.eval.io import load_traces
from comptail.eval.runner import EFFORT_LEVELS, FULL_HOP

EFFORT_ORDER = list(EFFORT_LEVELS)


def _budget_for(effort: str) -> int:
    """The token ceiling this rung actually imposes — its thinking budget, or the output cap when
    unbudgeted.
    """
    level = EFFORT_LEVELS[effort]
    budget = level.thinking_token_budget
    return level.max_new_tokens if budget is None or budget < 0 else budget


def _hop(trace, which: str):
    """The HopTrace for `which` (FULL_HOP, a hop letter, or a 'pk' prefix) in an ItemTrace, else
    None.
    """
    return next((h for h in trace.hops if h.which == which), None)


def _load(dataset: str, model: str, condition: str = CLOSED_BOOK) -> dict[str, list]:
    """{effort: [ItemTrace, ...]} for every effort level with a trace file, `condition` selecting
    one of the two retrieval ladders that share the rung names.
    """
    out: dict[str, list] = {}
    for effort in EFFORT_ORDER:
        # Traces sit beside the results, so derive the directory from the one path definition.
        results = out_path_for(dataset, "vllm", model, effort, condition=condition)
        path = results.parent / f"traces_{dataset}.jsonl"
        if path.exists():
            out[effort] = load_traces(path)
        else:
            print(f"skip {effort}: {path.name} not found")
    return out


def summarize(traces_by_effort: dict[str, list], which: str, model: str) -> None:
    print(f"\ntoken usage on the '{which}' hop  (budget = the rung's thinking ceiling)\n")
    cols = (
        "effort", "budget", "n", "think", "think_p50", "think_p90",
        "total", "turns", "%closed", "acc",
    )
    widths = (7, 7, 6, 7, 9, 9, 7, 5, 8, 5)
    hdr = "  ".join(f"{c:>{w}}" for c, w in zip(cols, widths, strict=True))
    print(hdr)
    print("-" * len(hdr))
    for effort, traces in traces_by_effort.items():
        hops = [h for t in traces if (h := _hop(t, which)) is not None]
        if not hops:
            continue
        think = np.array([h.n_thinking_tokens for h in hops], float)
        total = np.array([h.n_gen_tokens for h in hops], float)
        turns = np.array([h.n_turns for h in hops], float)
        budget = _budget_for(effort)
        pct_closed = 100 * np.mean([h.trace_closed for h in hops])
        acc = np.mean([h.correct for h in hops])
        print(
            f"{effort:>7}  {budget:>7}  {len(hops):>6}  {think.mean():>7.0f}  "
            f"{np.median(think):>9.0f}  {np.percentile(think, 90):>9.0f}  "
            f"{total.mean():>7.0f}  {turns.mean():>5.2f}  {pct_closed:>7.1f}%  {acc:>5.3f}"
        )


def render_token_hist(
    traces_by_effort: dict[str, list], which: str, dataset: str, model: str,
    condition: str = CLOSED_BOOK,
) -> None:
    """Pull the per-effort thinking-token counts out of the traces and hand them to the figure in
    `analysis.plots`.
    """
    tokens_by_effort = {
        effort: [h.n_thinking_tokens for t in traces if (h := _hop(t, which)) is not None]
        for effort, traces in traces_by_effort.items()
    }
    budgets = {effort: _budget_for(effort) for effort in traces_by_effort}
    plot_token_hist(tokens_by_effort, budgets, dataset, model, which, condition)


def print_examples(traces_by_effort: dict[str, list], which: str, n: int, only: str) -> None:
    for effort, traces in traces_by_effort.items():
        shown = 0
        print(f"\n{'=' * 70}\n=== effort={effort} — example traces ({only})\n{'=' * 70}")
        for t in traces:
            h = _hop(t, which)
            if h is None:
                continue
            if only == "wrong" and h.correct:
                continue
            if only == "correct" and not h.correct:
                continue
            mark = "✓" if h.correct else "✗"
            print(f"\n[{t.item_id}] {mark} gold={h.gold!r}  extracted={h.extracted!r}  "
                  f"think={h.n_thinking_tokens}/{h.n_gen_tokens} turns={h.n_turns} "
                  f"closed={h.trace_closed}")
            print(f"Q: {h.question}")
            print(f"--- raw generation ---\n{h.text}")
            shown += 1
            if shown >= n:
                break


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--model", default=REASONING_MODEL_DEFAULT)
    # Not a fixed choice list: a 3-hop chain also carries hop 'c' and the 'p2' prefix.
    ap.add_argument("--which", default=FULL_HOP,
                    help=f"which hop's traces to inspect: {FULL_HOP} (the composed question), a "
                         "hop letter a/b/c..., or a prefix pk")
    ap.add_argument("--examples", type=int, default=0,
                    help="print this many example traces per effort")
    ap.add_argument("--only", choices=["all", "wrong", "correct"], default="all",
                    help="restrict examples to wrong/correct answers")
    ap.add_argument("--condition", choices=[CLOSED_BOOK, OPEN_BOOK], default=CLOSED_BOOK,
                    help="which ladder's traces to read")
    args = ap.parse_args()

    traces_by_effort = _load(args.dataset, args.model, args.condition)
    if not traces_by_effort:
        raise SystemExit(
            f"no trace files for {args.dataset} / {args.model} — re-run the sweep "
            "(traces are cached by default now: scripts/run_reasoning_sweep.slurm)"
        )

    labels = {h.which for traces in traces_by_effort.values() for t in traces for h in t.hops}
    if args.which not in labels:
        raise SystemExit(f"--which must be one of {sorted(labels)}, got {args.which!r}")

    summarize(traces_by_effort, args.which, args.model)
    render_token_hist(traces_by_effort, args.which, args.dataset, args.model, args.condition)
    if args.examples:
        print_examples(traces_by_effort, args.which, args.examples, args.only)


if __name__ == "__main__":
    main()
