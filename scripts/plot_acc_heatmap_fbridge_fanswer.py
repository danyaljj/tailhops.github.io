"""2-D accuracy heatmaps: isolate the f_answer effect at fixed other-hop freq.

Left panel bins 2-hop accuracy over f_bridge x f_answer, right over f_head x
f_answer. Reading down a column (fixed x) shows how accuracy changes with
f_answer alone; reading across a row shows the other axis. Cells below a minimum
count are left blank so sparse corners don't read as signal.
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
from _accplot import DATASET_LABEL, log_bins

from comptail.analysis.join import load_merged

MIN_COUNT = 5


def _grid(xf: np.ndarray, yf: np.ndarray, correct: np.ndarray, xb, yb):
    """Mean accuracy per (x,y) cell; cells with < MIN_COUNT items are NaN."""
    xi = np.digitize(xf, xb) - 1
    yi = np.digitize(yf, yb) - 1
    nx, ny = len(xb) - 1, len(yb) - 1
    acc = np.full((ny, nx), np.nan)
    cnt = np.zeros((ny, nx), int)
    for j in range(ny):
        for i in range(nx):
            sel = (xi == i) & (yi == j)
            n = int(sel.sum())
            cnt[j, i] = n
            if n >= MIN_COUNT:
                acc[j, i] = correct[sel].mean()
    return acc, cnt


def _panel(ax, xf, yf, correct, xlabel, ylabel, n_bins=6):
    xb = log_bins(xf, n=n_bins)
    yb = log_bins(yf, n=n_bins)
    acc, cnt = _grid(xf, yf, correct, xb, yb)
    im = ax.pcolormesh(xb, yb, acc, cmap="viridis", vmin=0, vmax=1, shading="flat")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    # annotate accuracy (and n) in populated cells
    xc = np.sqrt(xb[:-1] * xb[1:])
    yc = np.sqrt(yb[:-1] * yb[1:])
    for j in range(len(yc)):
        for i in range(len(xc)):
            if cnt[j, i] >= MIN_COUNT:
                ax.text(xc[i], yc[j], f"{acc[j, i]:.2f}\nn={cnt[j, i]}",
                        ha="center", va="center", fontsize=7,
                        color="white" if acc[j, i] < 0.5 else "black")
    return im


def make_plot(dataset: str) -> str:
    df = load_merged(dataset)
    correct = df.correct_2hop.to_numpy(bool)
    fa = df.f_answer.to_numpy(float)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    im = _panel(axes[0], df.f_bridge.to_numpy(float), fa, correct,
                "f_bridge (log scale)", "f_answer (log scale)")
    _panel(axes[1], df.f_head.to_numpy(float), fa, correct,
           "f_head (log scale)", "f_answer (log scale)")
    axes[0].set_title("2-hop accuracy over f_bridge × f_answer")
    axes[1].set_title("2-hop accuracy over f_head × f_answer")

    cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cbar.set_label("2-hop accuracy")
    fig.suptitle(
        f"{DATASET_LABEL[dataset]}: f_answer effect on accuracy at fixed other-hop "
        f"frequency (n={len(df)}, cells with n<{MIN_COUNT} blank)"
    )
    out = f"figures/acc_heatmap_{dataset}.png"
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
