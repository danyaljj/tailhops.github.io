"""Core effect: accuracy vs f_answer over log bins.

Binned 2-hop accuracy (with acc_A / acc_B overlaid) as a function of the answer's
corpus frequency. p25/p75 axvlines mark the long-tail and dense cutoffs used by
the grouped-bar figure. The expected shape: 2-hop accuracy falls as f_answer
enters the long tail, and further than acc_A/acc_B alone would predict.
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
from _accplot import COL_ANSWER, COL_BRIDGE, COL_HEAD, DATASET_LABEL, binned_rate, log_bins, yerr

from comptail.analysis.join import load_merged


def make_plot(dataset: str) -> str:
    df = load_merged(dataset)
    f = df.f_answer.to_numpy(float)
    bins = log_bins(f, n=12)

    series = [
        ("2-hop accuracy", df.correct_2hop.to_numpy(bool), COL_ANSWER, "o", "-"),
        ("acc_A (head→bridge)", df.correct_a.to_numpy(bool), COL_HEAD, "s", "--"),
        ("acc_B (bridge→answer)", df.correct_b.to_numpy(bool), COL_BRIDGE, "^", "--"),
    ]

    fig, ax = plt.subplots(figsize=(10, 6))
    for label, correct, color, marker, ls in series:
        cx, rate, lo, hi, n = binned_rate(f, correct, bins)
        ax.errorbar(
            cx, rate, yerr=yerr(rate, lo, hi), color=color, marker=marker,
            linestyle=ls, capsize=2, label=label, linewidth=1.5,
        )

    p25, p75 = np.quantile(f[f > 0], [0.25, 0.75])
    for val, name, c in [(p25, "p25 (long-tail)", "#C44E52"), (p75, "p75 (dense)", "#8172B2")]:
        ax.axvline(val, color=c, linestyle=":", linewidth=1)
        ax.text(val, 0.02, f"{name}\n{val:,.0f}", rotation=90, va="bottom", ha="right",
                fontsize=8, color=c)

    ax.set_xscale("log")
    ax.set_xlabel("f_answer (log scale)")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1)
    ax.set_title(f"{DATASET_LABEL[dataset]}: accuracy vs answer frequency (n={len(df)})")
    ax.legend()
    fig.tight_layout()
    out = f"figures/acc_vs_fanswer_{dataset}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved to {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["2wiki", "musique", "all"], default="all")
    args = ap.parse_args()
    datasets = ["2wiki", "musique"] if args.dataset == "all" else [args.dataset]
    for ds in datasets:
        make_plot(ds)


if __name__ == "__main__":
    main()
