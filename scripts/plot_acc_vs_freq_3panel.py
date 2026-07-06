"""3-panel: 2-hop accuracy vs each frequency axis (f_head, f_bridge, f_answer).

Same binned 2-hop accuracy plotted against each of the three frequency variables
on a shared y-axis, so the slopes are directly comparable: which axis actually
moves accuracy? H1 predicts the bridge (and here the answer) matters more than
the head. This is the "effect given all three variables" view.
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
from _accplot import DATASET_LABEL, FREQ_COLORS, binned_rate, log_bins, yerr

from comptail.analysis.join import load_merged


def make_plot(dataset: str) -> str:
    df = load_merged(dataset)
    correct = df.correct_2hop.to_numpy(bool)
    cols = ["f_head", "f_bridge", "f_answer"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, col in zip(axes, cols, strict=True):
        f = df[col].to_numpy(float)
        bins = log_bins(f, n=10)
        cx, rate, lo, hi, n = binned_rate(f, correct, bins)
        ax.errorbar(cx, rate, yerr=yerr(rate, lo, hi), color=FREQ_COLORS[col],
                    marker="o", capsize=2, linewidth=1.5)
        ax.set_xscale("log")
        ax.set_xlabel(f"{col} (log scale)")
        ax.set_title(f"2-hop accuracy vs {col}")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("2-hop accuracy")

    fig.suptitle(
        f"{DATASET_LABEL[dataset]}: 2-hop accuracy across the three frequency axes "
        f"(n={len(df)})"
    )
    fig.tight_layout()
    out = f"figures/acc_vs_freq_3panel_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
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
