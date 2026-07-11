"""Figures for the reasoning-effort sweep (Qwen3-8B across the effort ladder).

Reads the per-effort results written by scripts/run_reasoning_sweep.py
(`results_{dataset}__{model_slug}__{effort}.jsonl`) and renders two figures:

  1. acc_vs_reasoning_{dataset}.png    — mean 2-hop accuracy at each effort level
     (`none -> xhigh`) as a bar chart with Wilson 95% CIs.
  2. acc_vs_popularity_reasoning_{dataset}.png — 2-hop accuracy vs answer
     popularity (Wikipedia pageviews), one line per effort level, so you can see
     whether more thinking helps uniformly or only in the long tail.

Run:
    python scripts/plot_acc_vs_reasoning.py --dataset wd_birthplace
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _accplot import COL_ANSWER, DATASET_LABEL, binned_rate, log_bins, wilson, yerr

from comptail.config import DATA_DIR, FIGURES_DIR
from comptail.eval.io import load_results
from comptail.eval.runner import EFFORT_LEVELS

REASONING_MODEL_DEFAULT = "Qwen/Qwen3-8B"
EFFORT_ORDER = list(EFFORT_LEVELS)  # none, low, medium, high, xhigh


def _slug(model: str) -> str:
    return model.lower().replace("/", "-")


def _results_path(dataset: str, model: str, effort: str):
    return DATA_DIR / f"results_{dataset}__{_slug(model)}__{effort}.jsonl"


def _available_efforts(dataset: str, model: str) -> list[str]:
    """Effort levels (in ladder order) that have a frozen results file."""
    out = []
    for effort in EFFORT_ORDER:
        if _results_path(dataset, model, effort).exists():
            out.append(effort)
        else:
            print(f"skip {effort}: {_results_path(dataset, model, effort).name} not found")
    return out


# ---------------------------------------------------------------------------
# Figure 1: overall accuracy across the effort ladder (bar chart).
# ---------------------------------------------------------------------------
def plot_bar(dataset: str, model: str, efforts: list[str]) -> None:
    rates, los, his, ns = [], [], [], []
    for effort in efforts:
        results = load_results(_results_path(dataset, model, effort))
        n = len(results)
        k = sum(r.correct_2hop for r in results)
        p, lo, hi = wilson(k, n)
        rates.append(p)
        los.append(lo)
        his.append(hi)
        ns.append(n)

    x = range(len(efforts))
    yerr_bar = [
        [r - lo for r, lo in zip(rates, los, strict=True)],
        [hi - r for r, hi in zip(rates, his, strict=True)],
    ]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x, rates, width=0.62, color=COL_ANSWER, zorder=2)
    ax.errorbar(
        x, rates, yerr=yerr_bar, fmt="none", ecolor="#333333", elinewidth=1.3,
        capsize=4, zorder=3,
    )
    for xi, r, hi in zip(x, rates, his, strict=True):
        ax.text(xi, hi + 0.015, f"{r:.2f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(list(x))
    ax.set_xticklabels(efforts)
    ax.set_xlabel("reasoning effort  (thinking-token budget →)")
    ax.set_ylabel("2-hop accuracy")
    ax.set_ylim(0, min(1.0, max(his) + 0.12))
    ax.set_title(
        f"{model} — 2-hop accuracy vs reasoning effort\n"
        f"{DATASET_LABEL.get(dataset, dataset)}  (n={ns[0]})"
    )
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / f"acc_vs_reasoning_{dataset}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")
    print("  " + "  ".join(
        f"{e}={r:.3f}(n={n})" for e, r, n in zip(efforts, rates, ns, strict=True)
    ))


# ---------------------------------------------------------------------------
# Figure 2: accuracy vs answer popularity, one line per effort level.
# ---------------------------------------------------------------------------
def plot_lines(dataset: str, model: str, efforts: list[str]) -> None:
    freq = pd.read_csv(DATA_DIR / f"freq_table_{dataset}.csv")
    pop_col = "pv_answer" if "pv_answer" in freq.columns else "f_answer"
    freq = freq[["item_id", pop_col]]

    # Shared bins over the full answer-popularity range so the five curves are
    # directly comparable bin-for-bin. Fewer bins than the single-series figure —
    # each effort splits the items five ways, so per-bin counts are smaller.
    bins = log_bins(freq[pop_col].to_numpy(float), n=8)

    # Sequential palette: light = no thinking, dark = xhigh, so the ladder reads
    # as a gradient rather than five categorical colors.
    cmap = plt.get_cmap("viridis")
    shades = np.linspace(0.12, 0.88, len(EFFORT_ORDER))
    colors = {e: cmap(v) for e, v in zip(EFFORT_ORDER, shades, strict=True)}

    fig, ax = plt.subplots(figsize=(10, 6))
    n_items = None
    for effort in efforts:
        res = pd.read_json(_results_path(dataset, model, effort), lines=True)
        m = freq.merge(res[["item_id", "correct_2hop"]], on="item_id", how="inner")
        n_items = len(m)
        pop = m[pop_col].to_numpy(float)
        correct = m.correct_2hop.to_numpy(bool)
        cx, rate, lo, hi, n = binned_rate(pop, correct, bins)
        # Drop sparse bins (deep tail has a handful of items per level): a 1-item
        # bin is a coin flip with a full-height CI that swamps the real trend.
        keep = n >= 10
        cx, rate, lo, hi = cx[keep], rate[keep], lo[keep], hi[keep]
        ax.errorbar(
            cx, rate, yerr=yerr(rate, lo, hi), color=colors[effort], marker="o",
            markersize=4, linestyle="-", linewidth=1.6, capsize=2,
            elinewidth=0.9, label=effort,
        )

    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("answer Wikipedia pageviews (log scale)")
    ax.set_ylabel("2-hop accuracy")
    ax.set_title(
        f"{model} — 2-hop accuracy vs answer popularity, by reasoning effort\n"
        f"{DATASET_LABEL.get(dataset, dataset)}  (n={n_items})"
    )
    ax.grid(True, which="major", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="reasoning effort", frameon=False)
    fig.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / f"acc_vs_popularity_reasoning_{dataset}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="wd_birthplace")
    ap.add_argument("--model", default=REASONING_MODEL_DEFAULT)
    args = ap.parse_args()

    efforts = _available_efforts(args.dataset, args.model)
    if not efforts:
        raise SystemExit(f"no result files for {args.dataset} / {args.model}")

    plot_bar(args.dataset, args.model, efforts)
    plot_lines(args.dataset, args.model, efforts)


if __name__ == "__main__":
    main()
