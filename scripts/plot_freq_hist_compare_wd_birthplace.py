"""Side-by-side histograms of head/bridge/answer *pageviews* for the templated
wd_birthplace dataset — the popularity analogue of plot_freq_hist_compare.py.

Same three-panel log-histogram style as the advisor figure, on the Wikipedia
pageview axis (pv_head / pv_bridge / pv_answer). The answer panel (place of birth)
is the axis the reframed thesis sweeps on, and — unlike the advisor's hub answers —
it reaches deep into the tail (village stubs at a few hundred views). A vertical
line marks each role's median.

Run:
    python scripts/plot_freq_hist_compare_wd_birthplace.py            # wd_birthplace
    python scripts/plot_freq_hist_compare_wd_birthplace.py --dataset wd_advisor
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLS = ["pv_head", "pv_bridge", "pv_answer"]
COLORS = ["#4C72B0", "#DD8452", "#55A868"]
ROLE = {
    "pv_head": "head (work)",
    "pv_bridge": "bridge (author)",
    "pv_answer": "answer (birthplace)",
}


def make_plot(dataset: str) -> None:
    df = pd.read_csv(f"data/freq_table_{dataset}.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    for ax, col, color in zip(axes, COLS, COLORS, strict=True):
        vals = df[col].to_numpy()
        nonzero = vals[vals > 0]
        n_zero = int((vals == 0).sum())
        median = float(np.median(nonzero))

        bins = np.logspace(0, np.log10(nonzero.max()), 40)
        ax.hist(nonzero, bins=bins, color=color, edgecolor="white", linewidth=0.3)
        ax.set_xscale("log")
        ax.axvline(median, color="#C44E52", ls="--", lw=1.2)
        ax.set_xlabel(f"{col} — Wikipedia pageviews 2022–24 (log)")
        if ax is axes[0]:
            ax.set_ylabel("count of items")
        ax.set_title(f"{ROLE.get(col, col)}\n(median={median:,.0f}, {n_zero} zero excluded)")

    fig.suptitle(
        f"Templated birthplace-of-author: pv_head / pv_bridge / pv_answer compared (n={len(df)})"
    )
    fig.tight_layout()
    out_path = f"figures/freq_hist_compare_{dataset}.png"
    fig.savefig(out_path, dpi=150)
    print(f"saved to {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="wd_birthplace")
    make_plot(ap.parse_args().dataset)


if __name__ == "__main__":
    main()
