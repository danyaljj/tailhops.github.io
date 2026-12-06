"""Appendix figures on how popularity, effort and depth interact in Qwen's closed-book accuracy."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comptail.analysis.evalset import DECADES, HOPS, TAIL
from comptail.analysis.stats import wilson
from comptail.figures import style
from comptail.figures.runs import QWEN_EFFORTS, qwen_closed_book

SEED = 0


def chain_bootstrap(cell: pd.DataFrame, rng, reps: int = 2000) -> tuple[float, float, float]:
    """Accuracy with a 95% interval from resampling whole relation chains."""
    per_chain = cell.groupby("split").correct.agg(["sum", "size"])
    s, n = per_chain["sum"].to_numpy(float), per_chain["size"].to_numpy()
    idx = rng.integers(0, len(s), (reps, len(s)))
    lo, hi = np.percentile(s[idx].sum(1) / n[idx].sum(1), [2.5, 97.5])
    return s.sum() / n.sum(), float(lo), float(hi)


def decade_ticks(ax) -> None:
    """Label the x-axis with the lower edge of each pageview decade."""
    ax.set_xticks(range(len(DECADES)), [style.decade_label(d) for d in DECADES], fontsize=7)
    ax.set_xlabel("pv_geomean decade (lower edge)", fontsize=8)


def accuracy_vs_popularity() -> None:
    """Accuracy by pageview decade, pooled over hops and effort levels."""
    data = qwen_closed_book()
    fig, ax = plt.subplots(figsize=(7.0 * 0.55, 7.0 * 0.55 / style.GOLDEN),
                           constrained_layout=True)
    rng = np.random.default_rng(SEED)
    ci = np.array([chain_bootstrap(data[data.bucket == d], rng) for d in DECADES])
    ax.errorbar(range(len(DECADES)), ci[:, 0], yerr=[ci[:, 0] - ci[:, 1], ci[:, 2] - ci[:, 0]],
                color=style.RAMP[1], marker="o", markersize=2.6, linewidth=1.1,
                elinewidth=0.9, capsize=2.5, capthick=0.9)
    ax.set_ylim(0, 0.7)
    ax.set_ylabel("Accuracy", fontsize=8)
    decade_ticks(ax)
    style.plain_axes(ax)
    style.save(fig, "accuracy_vs_popularity")


def accuracy_by_popularity() -> None:
    """One accuracy-by-decade panel per hop count, then the two rarest decades across hops."""
    data = qwen_closed_book()
    tail = data[data.bucket.isin(TAIL)]
    fig, axes = plt.subplots(3, 4, figsize=(7.0, 7.0 / style.GOLDEN), constrained_layout=True)
    for ax, hops in zip(axes.flat, HOPS, strict=False):
        part = data[data.hops == hops]
        for effort in QWEN_EFFORTS:
            cells = part[part.effort == effort].groupby("bucket").correct.agg(["sum", "size"])
            xs, ps, err = [], [], [[], []]
            for bucket, (k, n) in cells.iterrows():
                p, lo, hi = wilson(int(k), int(n))
                xs.append(DECADES.index(bucket))
                ps.append(p)
                err[0].append(max(p - lo, 0.0))
                err[1].append(max(hi - p, 0.0))
            ax.errorbar(xs, ps, yerr=err, color=style.EFFORT_COLOR[effort], marker="o",
                        markersize=2.4, linewidth=0.9, capsize=0, elinewidth=0.5, label=effort)
        ax.set_title(f"{hops} hops", fontsize=8.5)
        ax.set_ylim(0, 0.85)
        # Every decade is ticked but every other one labelled, so the labels fit a narrow panel.
        ax.set_xticks(range(len(DECADES)), [style.decade_label(d) if i % 2 == 0 else ""
                                            for i, d in enumerate(DECADES)], fontsize=6)
        style.plain_axes(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Accuracy", fontsize=8)
    axes[-1, 1].set_xlabel("pv_geomean decade (lower edge)", fontsize=8)

    ax = axes.flat[-1]
    dashes = ((TAIL[1], "-"), (TAIL[0], "--"))
    for effort in QWEN_EFFORTS:
        for bucket, dash in dashes:
            g = tail[(tail.effort == effort) & (tail.bucket == bucket)]
            acc = g.groupby("hops").correct.mean()
            ax.plot(acc.index, acc.values, dash, color=style.EFFORT_COLOR[effort], linewidth=0.9,
                    marker="o" if bucket == TAIL[1] else None, markersize=2.2)
    line_keys = [ax.plot([], [], dash, color="#6b7280",
                         label=rf"$10^{int(bucket[1:])}$–$10^{int(bucket[1:]) + 1}$")[0]
                 for bucket, dash in dashes]
    ax.set_title("Two lowest\ndecades", fontsize=8.5, linespacing=1.0)
    ax.set_xlabel("Hops", fontsize=8)
    ax.set_xticks(range(2, 13, 2))
    # Headroom above the highest point keeps the top tick label clear of the panel title.
    ax.set_ylim(0, 1.3 * max(line.get_ydata().max() for line in ax.get_lines()
                             if len(line.get_ydata())))
    style.plain_axes(ax)
    for spare in axes.flat[len(HOPS):-1]:
        spare.axis("off")
    # One legend above the grid, so it covers no panel: effort colours, then the tail line styles.
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles + line_keys, labels + [h.get_label() for h in line_keys],
               loc="outside upper center", ncol=3, frameon=False, fontsize=6)
    style.save(fig, "accuracy_by_popularity")


def answer_transitions() -> None:
    """How many answers each step up in effort fixes and breaks, for rare and popular questions."""
    data = qwen_closed_book()
    group = np.select([data.bucket.isin(["d1", "d2", "d3", "d4"]), data.bucket.isin(["d6", "d7"])],
                      ["tail", "head"], "mid")
    wide = data.assign(group=group).pivot_table(
        index=["group", "hops", "item_id"], columns="effort", values="correct").dropna()
    pairs = list(zip(QWEN_EFFORTS, QWEN_EFFORTS[1:], strict=False))
    steps = [f"{a}→{b}" for a, b in pairs]
    fixed, broken = {}, {}
    for grp, g in wide.groupby(level="group"):
        fixed[grp] = np.array([(~g[a].astype(bool) & g[b].astype(bool)).mean() for a, b in pairs])
        broken[grp] = np.array([(g[a].astype(bool) & ~g[b].astype(bool)).mean() for a, b in pairs])
    fig, ax = plt.subplots(figsize=(7.0 * 0.62, 7.0 * 0.62 / style.GOLDEN),
                           constrained_layout=True)
    colors = {"tail": style.RAMP[1], "head": style.RAMP[3]}
    labels = {"tail": rf"$10^{DECADES[0][1:]}$–$10^5$", "head": r"$10^6$–$10^8$"}
    for i, grp in enumerate(["tail", "head"]):
        x = np.arange(len(steps)) + (i - 0.5) * 0.36
        ax.bar(x, fixed[grp], 0.34, color=colors[grp], label=labels[grp])
        ax.bar(x, -broken[grp], 0.34, color=colors[grp], alpha=0.45)
        # Upright labels, since two bars side by side are narrower than one horizontal label.
        for xi, top, net in zip(x, fixed[grp], fixed[grp] - broken[grp], strict=True):
            ax.text(xi, top + 0.01, f"net {net:+.0%}", ha="center", va="bottom", rotation=90,
                    fontsize=6)
    ax.axhline(0, color="#374151", linewidth=0.6)
    # The scale leaves room above the highest bar of any group, the middle decades included.
    ax.set_ylim(top=max(f.max() for f in fixed.values()) + 0.17)
    ax.set_xticks(range(len(steps)), [s.replace("→", "\n→") for s in steps], fontsize=7)
    ax.set_ylabel("Items corrected (up)\n/ regressed (down)", fontsize=7.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{abs(v):.0%}"))
    fig.legend(fontsize=6.5, frameon=False, loc="outside upper center", ncol=2)
    style.plain_axes(ax)
    style.save(fig, "answer_transitions")


FIGURES = {
    "accuracy_vs_popularity": accuracy_vs_popularity,
    "accuracy_by_popularity": accuracy_by_popularity,
    "answer_transitions": answer_transitions,
}
