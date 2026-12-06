"""Figures on the corpus itself: how popularity is spread at each depth, and what was sampled."""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from comptail.analysis.evalset import CENSUS, DECADES, HOPS, drawn_items, questions
from comptail.figures import style

# Popularity spread: each depth's questions ranked by pv_geomean, the head holding half the mass.

HEAD_COLOR = "#c96b5a"
TAIL_COLOR = "#7a9bb8"
NOTE_COLOR = "#3d5a75"
# A monotone curve drawn through this many points looks the same as one drawn through all of them.
DRAW_POINTS = 20_000


def census(columns: list[str]) -> pd.DataFrame:
    """Every distinct question in the corpus, prefixes of longer chains included."""
    return pd.read_parquet(CENSUS, columns=columns)


def trim(values: np.ndarray) -> np.ndarray:
    """The nonzero values between their 2nd and 98th percentiles."""
    nonzero = values[values > 0]
    lo, hi = np.percentile(nonzero, [2, 98])
    return nonzero[(nonzero >= lo) & (nonzero <= hi)]


def head_size(ranked: np.ndarray) -> int:
    """How many of the largest values it takes to hold half the total."""
    cum = np.cumsum(ranked)
    return min(int(np.searchsorted(cum, 0.5 * cum[-1]) + 1), len(ranked))


def rank_panel(ax, values: np.ndarray, title: str) -> None:
    """Draw the values in decreasing order, shading the head and the tail."""
    v = np.sort(trim(values))[::-1]
    k = head_size(v)
    rank = np.arange(1, len(v) + 1)
    # The dense curves are rasterized; axes and text stay vector.
    ax.set_rasterization_zorder(2)
    idx = np.unique(np.r_[np.linspace(0, len(v) - 1, DRAW_POINTS).astype(int), k - 1])
    head, tail = idx[idx <= k - 1], idx[idx >= k - 1]
    ax.fill_between(rank[head], v[head], color=HEAD_COLOR, alpha=0.55, linewidth=0, zorder=1)
    ax.fill_between(rank[tail], v[tail], color=TAIL_COLOR, alpha=0.55, linewidth=0, zorder=1)
    ax.plot(rank[idx], v[idx], color="black", linewidth=0.8, zorder=1.5)
    ax.set_box_aspect(1 / style.GOLDEN)
    ax.margins(0)
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=0)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
    ax.ticklabel_format(axis="both", style="sci", scilimits=(0, 0))
    ax.tick_params(labelsize=10)
    ax.xaxis.offsetText.set_fontsize(10)
    ax.yaxis.offsetText.set_fontsize(10)
    ax.set_title(title, fontsize=12, pad=1)
    ax.text(0.97, 0.95, f"{k / len(v):.0%} head", transform=ax.transAxes, ha="right", va="top",
            fontsize=10, color=NOTE_COLOR)


def popularity_by_depth() -> None:
    """One ranked-popularity panel per depth and one for all, at their drawn size except for the
    two axis titles, since the whole grid at text size would be unreadable when printed.
    """
    name = "geomean_rank_headtail_allhops_grid_prefixes"
    rows = census(["depth", "pv_geomean"])
    per_depth = {h: g.pv_geomean.to_numpy(dtype=float) for h, g in rows.groupby("depth")}
    panels = [(str(h), per_depth[h]) for h in HOPS]
    panels.append(("ALL", np.concatenate([per_depth[h] for h in HOPS])))

    ncols, nrows = 4, 3
    panel_w, col_gap, row_gap = 3.0, 0.5, 0.75
    left, right, bottom, top = 0.55, 0.05, 0.48, 0.20
    panel_h = panel_w / style.GOLDEN
    fig_w = left + ncols * panel_w + (ncols - 1) * col_gap + right

    def place(row_gap: float) -> None:
        fig_h = bottom + nrows * panel_h + (nrows - 1) * row_gap + top
        fig.set_size_inches(fig_w, fig_h)
        fig.subplots_adjust(left=left / fig_w, right=1 - right / fig_w, bottom=bottom / fig_h,
                            top=1 - top / fig_h, wspace=col_gap / panel_w,
                            hspace=row_gap / panel_h)

    fig, axes = plt.subplots(nrows, ncols, squeeze=False)
    for ax, (title, values) in zip(axes.flat, panels, strict=False):
        rank_panel(ax, values, title)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    style.bump_all_text(fig)
    place(row_gap)

    cm = fig.dpi / 2.54
    visible = [ax for ax in axes.flat if ax.get_visible()]

    def hang_xlabel() -> None:
        """Hang the x title by its top 0.25cm below the grid."""
        fig.canvas.draw()
        grid_bottom = min(ax.get_tightbbox().y0 for ax in visible)
        xlabel.set_y((grid_bottom - 0.25 * cm) / (fig.get_figheight() * fig.dpi))

    fig.canvas.draw()
    grid_left = min(ax.get_tightbbox().x0 for ax in visible)
    title_pt = axes.flat[0].title.get_fontsize()
    xlabel = fig.supxlabel("rank", fontsize=title_pt, va="top")
    ylabel = fig.supylabel("pv_geomean", fontsize=title_pt, ha="right",
                           x=(grid_left - 0.18 * cm) / (fig_w * fig.dpi))
    hang_xlabel()

    pad = 0.02
    box = {"bbox_inches": "tight", "pad_inches": pad, "dpi": 300}
    target = style.PAPER_WIDTHS[name] * style.TEXT_WIDTH_IN

    def cropped() -> tuple[float, float]:
        fig.canvas.draw()
        crop = fig.get_tightbbox(fig.canvas.get_renderer())
        return crop.width + 2 * pad, crop.height + 2 * pad

    # Size the axis titles so they print at the body size once the figure is scaled to fit.
    for _ in range(6):
        pt = style.BODY_PT * cropped()[0] / target
        if abs(xlabel.get_fontsize() - pt) < 0.01:
            break
        xlabel.set_fontsize(pt)
        ylabel.set_fontsize(pt)
    # Widen the gaps between rows until the cropped figure is at the golden ratio.
    for _ in range(8):
        w, h = cropped()
        if abs(w / style.GOLDEN - h) < 0.005:
            break
        row_gap += (w / style.GOLDEN - h) / (nrows - 1)
        place(row_gap)
        hang_xlabel()
    style.write(fig, name, box, check_canvas=False)


# The evaluation design: questions and chains per cell, in the corpus and in the sample.

def compact(n: int) -> str:
    """A count in at most four characters, such as 3.3k or 143k."""
    if n < 1000:
        return str(n)
    if n < 10_000:
        return f"{n / 1000:.1f}k"
    return f"{n / 1e6:.1f}M" if n >= 1_000_000 else f"{n / 1000:.0f}k"


def design_cells() -> pd.DataFrame:
    """Questions and chains in each hops x decade cell, available in the corpus and sampled."""
    pool = census(["depth", "bucket", "chain"])
    pool = pool.assign(hops=pool.depth.astype(int), bucket="d" + pool.bucket.astype(str))
    available = pool[pool.bucket.isin(DECADES)].groupby(["hops", "bucket"]).agg(
        available_items=("chain", "size"), available_splits=("chain", "nunique"))
    drawn = drawn_items(["item_id", "hops", "chain"]).set_index("item_id")
    sample = questions().join(drawn, how="left")
    sampled = sample.groupby(["hops", "bucket"]).agg(
        sampled_items=("chain", "size"), sampled_splits=("chain", "nunique"))
    index = pd.MultiIndex.from_product([sorted(pool.hops.unique()), DECADES],
                                       names=["hops", "bucket"])
    return available.join(sampled, how="outer").reindex(index).fillna(0).astype(int)


def design_grid() -> None:
    """Side-by-side grids of what the corpus holds and what was sampled, per hops x decade."""
    cells = design_cells()
    hops = sorted(cells.index.get_level_values("hops").unique())
    plt.rcParams.update({"font.size": 11, "text.color": "#182030", "axes.labelcolor": "#424d60",
                         "xtick.color": "#424d60", "ytick.color": "#424d60"})
    width = style.TEXT_WIDTH_IN
    fig, axes = plt.subplots(1, 2, figsize=(width, width / style.GOLDEN), constrained_layout=True)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#e2e6ed")
    for ax, prefix, title in zip(axes, ["available", "sampled"], ["Available pool", "Sampled"],
                                 strict=True):
        values = cells[f"{prefix}_items"].to_numpy().reshape(len(hops), len(DECADES))
        chains = cells[f"{prefix}_splits"].to_numpy().reshape(values.shape)
        norm = LogNorm(vmin=1, vmax=max(2, values.max()))
        ax.imshow(np.ma.masked_equal(values, 0), cmap=cmap, norm=norm, aspect="auto")
        for i, j in np.ndindex(values.shape):
            n = int(values[i, j])
            color = "white" if n > 0 and norm(n) > 0.57 else "#182030"
            ax.text(j, i, f"{compact(n)}\n/ {chains[i, j]}", ha="center", va="center",
                    color=color, gid=style.VALUE_GID, linespacing=0.95)
        ax.set_title(title, pad=10)
        ax.set_yticks(range(len(hops)), hops)
        labels = [rf"$10^{{{int(b[1:])}}}$–$10^{{{int(b[1:]) + 1}}}$" for b in DECADES]
        ax.set_xticks(range(len(DECADES)), labels, rotation=40, ha="right")
        ax.set_xlabel("pv_geomean (pageviews)")
        ax.set_ylabel("Hops")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    style.set_text_size(fig)
    style.write(fig, "prefix250_design_grid_seed0")


FIGURES = {
    "geomean_rank_headtail_allhops_grid_prefixes": popularity_by_depth,
    "prefix250_design_grid_seed0": design_grid,
}
