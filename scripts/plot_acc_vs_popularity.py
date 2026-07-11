"""H1/H2 for the templated dataset: accuracy & penalty vs answer *popularity*.

The templated analogue of plot_acc_vs_fanswer.py, on the pageview axis. Binned
2-hop accuracy (with acc_A / acc_B overlaid) and the mean compositional penalty as
a function of the answer entity's Wikipedia pageviews. The reframed thesis: 2-hop
accuracy falls as the *answer* enters the long tail, and it falls further than
acc_A/acc_B alone predict (the penalty) — the model mis-composes onto a wrong
bridge rather than merely lacking the fact.

Uses pv_answer (falls back to f_answer for non-pageview datasets).

Run:
    python scripts/plot_acc_vs_popularity.py --dataset wd_advisor_stratified
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
from _accplot import (
    COL_ANSWER,
    COL_BRIDGE,
    COL_HEAD,
    COL_LONGTAIL,
    DATASET_LABEL,
    DEFAULT_HOPS,
    HOP_LABELS,
    binned_rate,
    log_bins,
    yerr,
)

from comptail.analysis.join import load_merged


def _answer_popularity(df):
    col = "pv_answer" if "pv_answer" in df.columns else "f_answer"
    return df[col].to_numpy(float)


def make_plot(dataset: str) -> str:
    df = load_merged(dataset)
    pop = _answer_popularity(df)
    bins = log_bins(pop, n=12)

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )

    # --- top: accuracies -----------------------------------------------------
    label_a, label_b = HOP_LABELS.get(dataset, DEFAULT_HOPS)
    series = [
        ("2-hop accuracy", df.correct_2hop.to_numpy(bool), COL_ANSWER, "o", "-"),
        (label_a, df.correct_a.to_numpy(bool), COL_HEAD, "s", "--"),
        (label_b, df.correct_b.to_numpy(bool), COL_BRIDGE, "^", "--"),
    ]
    for label, correct, color, marker, ls in series:
        cx, rate, lo, hi, n = binned_rate(pop, correct, bins)
        ax.errorbar(
            cx, rate, yerr=yerr(rate, lo, hi), color=color, marker=marker,
            linestyle=ls, capsize=2, label=label, linewidth=1.5,
        )
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1)
    label = DATASET_LABEL.get(dataset, dataset)
    ax.set_title(f"{label}: accuracy vs answer popularity (n={len(df)})")
    ax.legend()

    # --- bottom: mean penalty per bin ---------------------------------------
    cx, pen, plo, phi, n = binned_rate(pop, df.penalty.to_numpy(float), bins)
    ax2.errorbar(cx, pen, yerr=yerr(pen, plo, phi), color=COL_LONGTAIL, marker="D",
                 capsize=2, linewidth=1.5, label="mean penalty = 2hop − acc_A·acc_B")
    ax2.axhline(0, color="0.6", linewidth=0.8)
    ax2.set_ylabel("penalty")
    ax2.set_xlabel("answer Wikipedia pageviews (log scale)")
    ax2.set_xscale("log")
    ax2.legend()

    fig.tight_layout()
    out = f"figures/acc_vs_popularity_{dataset}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved to {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="wd_advisor_stratified")
    args = ap.parse_args()
    make_plot(args.dataset)


if __name__ == "__main__":
    main()
