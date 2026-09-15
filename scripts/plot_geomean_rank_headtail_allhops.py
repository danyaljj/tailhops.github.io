"""Regenerate figures/geomean_rank_headtail_allhops_grid.png: 50/50 mass split, 2nd-98th pctile trim, ALL panel."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from comptail.freq.pvtable import geomean_freq  # noqa: E402

HOPS = list(range(2, 13))
COL_HEAD = "#c96b5a"
COL_TAIL = "#7a9bb8"
COL_ANNOT = "#3d5a75"
GOLDEN = 1.6180339887


def hop_values(h: int) -> np.ndarray:
    vals = []
    for d in sorted((ROOT / f"data/{h}-hop").iterdir()):
        fp = d / "freq_table.csv"
        if not fp.exists():
            continue
        df = pd.read_csv(fp)
        try:
            gm = geomean_freq(df)
        except ValueError:
            continue
        vals.append(gm.to_numpy())
    if not vals:
        return np.array([])
    return np.concatenate(vals)


def trim_to_p2_p98(values: np.ndarray) -> np.ndarray:
    """Drop everything outside the [2nd, 98th] percentile of the nonzero values."""
    nonzero = values[values > 0]
    if nonzero.size == 0:
        return nonzero
    lo, hi = np.percentile(nonzero, [2, 98])
    return nonzero[(nonzero >= lo) & (nonzero <= hi)]


def head_tail(values: np.ndarray, mass_frac: float = 0.5):
    v = np.sort(values)[::-1]
    cum = np.cumsum(v)
    total = cum[-1]
    k = int(np.searchsorted(cum, mass_frac * total) + 1)
    k = min(k, len(v))
    return v, k


def draw_panel(ax, values: np.ndarray, title: str) -> None:
    trimmed = trim_to_p2_p98(values)
    v, k = head_tail(trimmed, 0.5)
    rank = np.arange(1, len(v) + 1)
    frac = k / len(v) if len(v) else 0.0
    # Rasterize dense data together; keep axes, labels, and annotations as vectors.
    ax.set_rasterization_zorder(2)
    ax.fill_between(rank[:k], v[:k], color=COL_HEAD, alpha=0.55, linewidth=0, zorder=1)
    ax.fill_between(rank[k - 1:], v[k - 1:], color=COL_TAIL, alpha=0.55, linewidth=0, zorder=1)
    ax.plot(rank, v, color="black", linewidth=0.8, zorder=1.5)
    ax.set_box_aspect(1 / GOLDEN)
    ax.margins(0)
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=0)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
    ax.tick_params(labelsize=7)
    ax.yaxis.offsetText.set_fontsize(7)
    ax.set_title(title, fontsize=7, pad=1)
    ax.text(
        0.97, 0.95, f"{frac:.0%} head", transform=ax.transAxes,
        ha="right", va="top", fontsize=7, color=COL_ANNOT,
    )


def main():
    per_hop = {h: hop_values(h) for h in HOPS}
    all_vals = np.concatenate([v for v in per_hop.values() if v.size])
    panels = [(str(h), per_hop[h]) for h in HOPS] + [("ALL", all_vals)]

    ncols = 4
    nrows = 3
    # Match the figure height to the fixed panel aspect so rows stay compact.
    panel_w = 3.0
    panel_h = panel_w / GOLDEN
    col_gap, row_gap = 0.42, 0.38
    left, right, bottom, top = 0.55, 0.05, 0.48, 0.20
    fig_w = left + ncols * panel_w + (ncols - 1) * col_gap + right
    fig_h = bottom + nrows * panel_h + (nrows - 1) * row_gap + top
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), squeeze=False)

    for ax, (title, values) in zip(axes.flat, panels):
        draw_panel(ax, values, title)

    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)

    fig.subplots_adjust(
        left=left / fig_w, right=1 - right / fig_w,
        bottom=bottom / fig_h, top=1 - top / fig_h,
        wspace=col_gap / panel_w, hspace=row_gap / panel_h,
    )

    fig.canvas.draw()
    grid_bottom_px = min(ax.get_tightbbox().y0 for ax in axes.flat if ax.get_visible())
    grid_left_px = min(ax.get_tightbbox().x0 for ax in axes.flat if ax.get_visible())
    cm_in_px = fig.dpi / 2.54
    fig_w_px, fig_h_px = fig.get_size_inches() * fig.dpi
    xlabel_y = (grid_bottom_px - 0.25 * cm_in_px) / fig_h_px
    ylabel_x = (grid_left_px - 0.18 * cm_in_px) / fig_w_px
    fig.supxlabel("rank", fontsize=11, y=max(xlabel_y, 0.0))
    fig.supylabel("pv_geomean", fontsize=11, x=ylabel_x, ha="right")

    out = ROOT / "figures/geomean_rank_headtail_allhops_grid.png"
    fig.savefig(out, dpi=120, bbox_inches="tight", pad_inches=0.02)
    print("wrote", out)
    pdf_out = out.with_suffix(".pdf")
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(pdf_out, dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("wrote", pdf_out)
    for title, values in panels:
        trimmed = trim_to_p2_p98(values)
        v, k = head_tail(trimmed, 0.5)
        print(title, "n_trimmed", len(v), "head_n", k, "head_frac", f"{k/len(v):.1%}" if len(v) else "n/a")


if __name__ == "__main__":
    main()
