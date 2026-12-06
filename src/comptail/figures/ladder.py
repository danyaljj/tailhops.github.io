"""Figures from the prefix ladder, where 1,500 ten-hop chains are asked at every depth and hop by
hop, so a composed answer can be set against the single facts it is built from.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from comptail.analysis.evalset import DECADES
from comptail.analysis.stats import wilson
from comptail.config import CENSUS_DIR, DATA_DIR
from comptail.data.paths import freq_table_path
from comptail.figures import style
from comptail.figures.runs import QWEN_EFFORTS, read_jsonl

LADDER = DATA_DIR / "eval_runs/designs/comparison250/prefix/seed0"
# The first 976 chains that survived the corpus audit, then 524 drawn to top the set up to 1,500.
FIRST = LADDER / "native_hop10_ladder"
FILL = LADDER / "native_hop10_ladder_fill"
SINGLE_HOPS = LADDER / "native_hop10_ladder_hops"
DEPTHS = list(range(1, 11))
NODES = [f"n{i}" for i in range(11)]
PERCENT = FuncFormatter(lambda v, _: f"{100 * v:g}%")


def results(directory: Path) -> list[dict]:
    """Every response row in a run directory."""
    return [r for path in sorted(directory.glob("results-*.jsonl")) for r in read_jsonl(path)]


def node_pageviews(parents: pd.DataFrame) -> pd.DataFrame:
    """Each chain's eleven node pageview counts, read from its source split's pageview table."""
    source = parents.source_item.str.rsplit("-", n=1).str[0]
    rows = []
    for split, group in parents.groupby(source):
        table = pd.read_csv(freq_table_path(split, root=CENSUS_DIR)).set_index("item_id")
        for p in group.itertuples():
            row = table.loc[p.source_item]
            rows.append({"pid": p.item_id, "chain": p.chain,
                         **{f"n{i}": row.get(f"pv_node{i}", np.nan) for i in range(11)}})
    return pd.DataFrame(rows)


def ladder() -> pd.DataFrame:
    """Every response on the ladder in the (effort, depth) cells answered for every chain, each
    chain binned by the geometric mean of its eleven nodes' pageviews.
    """
    first = pd.read_csv(FILL / "survivors.csv")
    fill = pd.read_csv(FILL / "items.csv").rename(columns={"split": "chain"})
    keep = {FIRST: set(first.item_id), FILL: set(fill.item_id)}
    res = pd.DataFrame([{"pid": r["parent_item_id"], "depth": r["depth"], "effort": r["effort"],
                         "correct": bool(r["correct_full"])}
                        for directory, ids in keep.items() for r in results(directory)
                        if r["parent_item_id"] in ids])
    res = res.drop_duplicates(["pid", "depth", "effort"])
    count = res.groupby(["effort", "depth"]).pid.nunique()
    full = count[count == res.pid.nunique()].index
    res = res.set_index(["effort", "depth"]).loc[full].reset_index()

    columns = ["item_id", "chain", "source_item"]
    nodes = node_pageviews(pd.concat([first[columns], fill[columns]]))
    logs = np.log10(np.maximum(nodes[NODES].astype(float), 1))
    nodes["bucket"] = "d" + np.floor(logs.mean(axis=1)).astype(int).astype(str)
    nodes = nodes[nodes.bucket.isin(DECADES)]
    res = res.merge(nodes, on="pid", validate="many_to_one")

    # The geometric mean of the pageviews of the nodes a depth-d prefix visits.
    raw = res[NODES].to_numpy(float)
    logs = np.where(np.isnan(raw), np.nan, np.log10(np.maximum(raw, 1)))
    visited = np.arange(11)[None, :] <= res.depth.to_numpy()[:, None]
    return res.assign(geomean=np.nanmean(np.where(visited, logs, np.nan), axis=1))


def single_hops(parents: set[str]) -> pd.DataFrame:
    """Each hop of each chain asked on its own, one row per chain, hop and effort."""
    rows = [{"qid": r["item_id"], "effort": r["effort"], "correct": bool(r["correct_full"])}
            for r in results(SINGLE_HOPS)]
    answers = pd.DataFrame(rows).drop_duplicates(["qid", "effort"])
    hop_map = pd.read_csv(SINGLE_HOPS / "hop_map.csv")
    hop_map = hop_map[hop_map.parent_item_id.isin(parents)]
    return hop_map.merge(answers, left_on="question_id", right_on="qid",
                         validate="many_to_many").rename(columns={"parent_item_id": "pid"})


def facts_against_prefixes(res: pd.DataFrame, hops: pd.DataFrame) -> pd.DataFrame:
    """For each depth and popularity decade, the accuracy of the composed prefix against the
    accuracy of its own hops asked alone.
    """
    key = ["pid", "effort"]
    prefix = res.pivot_table(index=key, columns="depth", values="correct", aggfunc="first")
    geomean = res.pivot_table(index=key, columns="depth", values="geomean", aggfunc="first")
    fact = hops.pivot_table(index=key, columns="hop", values="correct", aggfunc="first")
    # The first hop asked alone is the depth-1 prefix.
    fact[1] = prefix[1]
    fact = fact.reindex(index=prefix.index, columns=DEPTHS).astype(bool)
    prefix = prefix.astype(bool)
    rows = []
    for d in DEPTHS[1:]:
        cell = pd.DataFrame({"right": prefix[d].to_numpy(),
                             "decade": np.floor(geomean[d]).clip(0, 7),
                             "facts_right": fact.loc[:, 1:d].sum(axis=1).to_numpy()})
        for decade, g in cell.groupby("decade"):
            n = len(g)
            acc, lo, hi = wilson(int(g.right.sum()), n)
            facc, flo, fhi = wilson(int(g.facts_right.sum()), n * d)
            rows.append({"depth": d, "decade": int(decade), "n": n, "prefix": acc,
                         "prefix_lo": lo, "prefix_hi": hi, "fact": facc, "fact_lo": flo,
                         "fact_hi": fhi})
    return pd.DataFrame(rows)


def fact_popularity_by_depth() -> None:
    """One panel per depth: the prefix's own hops asked alone against the composed prefix."""
    res = ladder()
    gap = facts_against_prefixes(res, single_hops(set(res.pid)))
    fig, axes = plt.subplots(3, 3, figsize=(7.0, 7.0 / style.GOLDEN), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, d in zip(axes.flat, DEPTHS[1:], strict=True):
        # Cells with fewer than 30 prefixes are too noisy to draw.
        g = gap[(gap.depth == d) & (gap.n >= 30)].sort_values("decade")
        x = g.decade + 0.5
        ax.fill_between(x, g.prefix, g.fact, color=style.RAMP[2], alpha=0.18, linewidth=0,
                        zorder=0, label="compositionality gap")
        for col, color, marker, label in (("fact", style.RAMP[3], "s", "its hops asked alone"),
                                          ("prefix", style.RAMP[1], "o", "composed prefix")):
            ax.errorbar(x, g[col], yerr=[g[col] - g[f"{col}_lo"], g[f"{col}_hi"] - g[col]],
                        color=color, marker=marker, markersize=2.6, linewidth=1.0, capsize=0,
                        elinewidth=0.5, label=label)
        ax.set_title(f"{d} hops", fontsize=7, pad=2)
        ax.yaxis.set_major_formatter(PERCENT)
        # Every decade is ticked but every other one labelled, so the labels fit.
        ax.set_xticks(range(2, 8), [f"$10^{t}$" if t % 2 == 0 else "" for t in range(2, 8)],
                      fontsize=6)
        ax.set_xlim(1.8, 7.7)
        style.plain_axes(ax)
    fig.supxlabel("Popularity of the prefix (pageviews)", fontsize=8)
    fig.supylabel("Accuracy", fontsize=8)
    # The legend sits above the grid, since inside a panel it would cover the curves.
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=5.5, frameon=False, loc="outside upper center", ncol=3)
    style.save(fig, "ladder_fact_popularity_by_depth")


def ladder_panel(ax, z: np.ndarray, decades: list[str], top: float, title: str) -> None:
    """Draw one effort's accuracy over decade x depth as 3D bars."""
    style.grid_bars(ax, z, top, labels=True)
    # Every depth and decade is ticked but every other one labelled, so the labels fit.
    ax.set_xticks(range(z.shape[1]), [t if i % 2 == 0 else "" for i, t in enumerate(DEPTHS)])
    ax.set_yticks(range(len(decades)), [style.decade_label(d) if i % 2 == 0 else ""
                                        for i, d in enumerate(decades)])
    ax.set_zticks(np.arange(0, top + 1, 20))
    ax.set_zlim(0, top)
    ax.set_xlabel("Depth (hops)", fontsize=5.5, labelpad=4)
    ax.set_ylabel("Popularity decade", fontsize=5.5, labelpad=6)
    ax.set_zlabel("Right at every\ndepth (%)", fontsize=5.5, labelpad=8, linespacing=1.0)
    ax.tick_params(labelsize=4.5, pad=0)
    ax.set_title(title, fontsize=6.5, y=0.95)
    ax.view_init(elev=25, azim=-62)
    # Wider than it is deep, so four panels fit a golden-ratio canvas.
    ax.set_box_aspect((2.4, 1.6 * len(decades) / 4, 0.9), zoom=0.92)
    style.white_panes(ax)


def popularity_depth_3d() -> None:
    """The share of chains answered right at every depth 1..d, by depth and popularity decade,
    one panel per effort on a shared scale.
    """
    res = ladder()
    wide = res.pivot_table(index=["effort", "bucket", "pid"], columns="depth", values="correct")
    acc = 100 * wide.astype(bool).cummin(axis=1).groupby(level=["effort", "bucket"]).mean()
    # The popular decades sit at the back, so they hide nothing.
    decades = sorted(res.bucket.unique())
    top = 10 * np.ceil(acc.to_numpy().max() / 10)
    fig = plt.figure(figsize=(7.0, 7.0 * 0.86))
    fig.subplots_adjust(left=0, right=0.97, bottom=0.05, top=0.97, wspace=0.05, hspace=0.08)
    axes = []
    for i, effort in enumerate(QWEN_EFFORTS):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d", computed_zorder=False)
        ladder_panel(ax, acc.loc[effort].reindex(index=decades, columns=DEPTHS).to_numpy(),
                     decades, top, effort)
        axes.append(ax)
    # Drawn 1.25 times the printed size, so the text prints at 8pt rather than 10pt.
    style.fit_for_paper(fig, "ladder_popularity_depth_3d", axes, style.QUARTERS, scale=1.25)
    style.save(fig, "ladder_popularity_depth_3d", scale=1.25)


FIGURES = {
    "ladder_popularity_depth_3d": popularity_depth_3d,
    "ladder_fact_popularity_by_depth": fact_popularity_by_depth,
}
