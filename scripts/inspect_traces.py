"""Inspect the cached reasoning traces: *why* does accuracy not move with effort?

Reads the per-effort trace files frozen by scripts/run_eval.py
(`traces_{dataset}__{model_slug}__{effort}.jsonl`) and answers the first question
the flat accuracy-vs-effort curve raises: is more reasoning effort actually being
*spent*? For each effort level it reports how many tokens the model generated
(vs. the budget it was given) and how often it finished thinking before the cap.

If the generated-token distributions barely shift as the budget grows — the model
thinks for ~the same length regardless of how much room it has — then raising the
effort knob changes nothing downstream, which is exactly a flat accuracy curve.

Outputs:
  * a per-effort summary table (budget, tokens used, %closed, accuracy), and
  * figures/trace_tokens_{dataset}.png — histogram of generated-token counts per
    effort with each level's budget marked, so you can see the saturation directly.

Optionally prints example traces (`--examples N`, `--only wrong` for failures).

Run:
    python scripts/inspect_traces.py --dataset wd_birthplace
    python scripts/inspect_traces.py --dataset wd_birthplace --examples 3 --only wrong
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
from _accplot import DATASET_LABEL

from comptail.config import DATA_DIR, FIGURES_DIR
from comptail.eval.io import load_traces
from comptail.eval.runner import EFFORT_LEVELS

REASONING_MODEL_DEFAULT = "Qwen/Qwen3-8B"
EFFORT_ORDER = list(EFFORT_LEVELS)


def _slug(model: str) -> str:
    return model.lower().replace("/", "-")


def _hop(trace, which: str):
    """The HopTrace for `which` ('2hop'|'a'|'b') in an ItemTrace, or None."""
    return next((h for h in trace.hops if h.which == which), None)


def _load(dataset: str, model: str) -> dict[str, list]:
    """{effort: [ItemTrace, ...]} for every effort level with a trace file."""
    out: dict[str, list] = {}
    for effort in EFFORT_ORDER:
        path = DATA_DIR / f"traces_{dataset}__{_slug(model)}__{effort}.jsonl"
        if path.exists():
            out[effort] = load_traces(path)
        else:
            print(f"skip {effort}: {path.name} not found")
    return out


def summarize(traces_by_effort: dict[str, list], which: str) -> None:
    print(f"\ntoken usage on the '{which}' hop  (budget = EFFORT_LEVELS cap)\n")
    cols = ("effort", "budget", "n", "mean", "median", "p90", "%closed", "acc")
    widths = (7, 7, 5, 6, 7, 6, 8, 5)
    hdr = "  ".join(f"{c:>{w}}" for c, w in zip(cols, widths, strict=True))
    print(hdr)
    print("-" * len(hdr))
    for effort, traces in traces_by_effort.items():
        hops = [h for t in traces if (h := _hop(t, which)) is not None]
        if not hops:
            continue
        toks = np.array([h.n_gen_tokens for h in hops], float)
        _, budget = EFFORT_LEVELS[effort]
        pct_closed = 100 * np.mean([h.trace_closed for h in hops])
        acc = np.mean([h.correct for h in hops])
        print(
            f"{effort:>7}  {budget:>7}  {len(hops):>5}  {toks.mean():>6.0f}  "
            f"{np.median(toks):>7.0f}  {np.percentile(toks, 90):>6.0f}  "
            f"{pct_closed:>7.1f}%  {acc:>5.3f}"
        )


def plot_token_hist(
    traces_by_effort: dict[str, list], which: str, dataset: str, model: str
) -> None:
    cmap = plt.get_cmap("viridis")
    shades = np.linspace(0.12, 0.88, len(EFFORT_ORDER))
    colors = {e: cmap(v) for e, v in zip(EFFORT_ORDER, shades, strict=True)}

    all_tok = [
        h.n_gen_tokens
        for traces in traces_by_effort.values()
        for t in traces
        if (h := _hop(t, which)) is not None
    ]
    if not all_tok:
        print("no traces to plot")
        return
    hi = max(all_tok)
    bins = np.logspace(np.log10(1), np.log10(hi * 1.05), 40)

    fig, ax = plt.subplots(figsize=(10, 6))
    for effort, traces in traces_by_effort.items():
        toks = [h.n_gen_tokens for t in traces if (h := _hop(t, which)) is not None]
        if not toks:
            continue
        ax.hist(
            toks, bins=bins, histtype="step", linewidth=1.8, color=colors[effort], label=effort,
        )
        # Budget line: where the cap sits relative to what the model actually used.
        _, budget = EFFORT_LEVELS[effort]
        ax.axvline(budget, color=colors[effort], linestyle=":", linewidth=1.2, alpha=0.7)

    ax.set_xscale("log")
    ax.set_xlabel("generated tokens on the 2-hop answer  (dotted line = effort budget)")
    ax.set_ylabel("number of items")
    ax.set_title(
        f"{model} — how much thinking is actually spent per effort level\n"
        f"{DATASET_LABEL.get(dataset, dataset)}  (hop: {which})"
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="reasoning effort", frameon=False)
    fig.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / f"trace_tokens_{dataset}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\nwrote {out}")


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
                  f"tokens={h.n_gen_tokens} closed={h.trace_closed}")
            print(f"Q: {h.question}")
            print(f"--- raw generation ---\n{h.text}")
            shown += 1
            if shown >= n:
                break


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", default="wd_birthplace")
    ap.add_argument("--model", default=REASONING_MODEL_DEFAULT)
    ap.add_argument("--which", choices=["2hop", "a", "b"], default="2hop",
                    help="which hop's traces to inspect (default: the 2-hop question)")
    ap.add_argument("--examples", type=int, default=0,
                    help="print this many example traces per effort")
    ap.add_argument("--only", choices=["all", "wrong", "correct"], default="all",
                    help="restrict examples to wrong/correct answers")
    args = ap.parse_args()

    traces_by_effort = _load(args.dataset, args.model)
    if not traces_by_effort:
        raise SystemExit(
            f"no trace files for {args.dataset} / {args.model} — re-run the sweep "
            "(traces are cached by default now: scripts/run_reasoning_sweep.slurm)"
        )

    summarize(traces_by_effort, args.which)
    plot_token_hist(traces_by_effort, args.which, args.dataset, args.model)
    if args.examples:
        print_examples(traces_by_effort, args.which, args.examples, args.only)


if __name__ == "__main__":
    main()
