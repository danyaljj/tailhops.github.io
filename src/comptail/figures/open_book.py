"""Figures on the open-book condition, read from the runs made after web search broke in the
first one (see CLAUDE.md's open-book notes).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patheffects import withStroke

from comptail.analysis.evalset import DECADES, DESIGN, HOPS, restrict
from comptail.analysis.golds import seen_in
from comptail.figures import style
from comptail.figures.runs import QWEN_EFFORTS, qwen_closed_book_last_line, read_jsonl, rescored

SERPENT = DESIGN / "open_book_serpent"
SERPENT_EXT = DESIGN / "open_book_serpent_ext"
YAHOO = DESIGN / "open_book_ddgs_ext"
RUNS = (SERPENT, SERPENT_EXT, YAHOO)
# The first run's `none` answers from before search broke, copied into each later run.
REUSED_NONE = "reused-none-ddgs-open_book-units00-07.jsonl"
# The Yahoo run asks one question from each of the 73 hop x decade cells in turn.
CELLS = 73


def gold_seen(row: dict) -> bool:
    """Whether any search in an episode returned snippets naming the gold or a vetted alias."""
    return any(seen_in(row["item_id"], " ".join(f"{x['title']} {x['snippet']}"
                                                 for x in s["results"]))
               for s in row.get("searches") or [] if s.get("error") != "malformed_call")


def answered_by_every_effort(ids: set[str]) -> set[str]:
    """The questions in `ids` that every searching effort level has an answer for."""
    done = None
    for effort in QWEN_EFFORTS[1:]:
        answered = {r["item_id"] for run in RUNS for p in run.glob(f"results-{effort}-*.jsonl")
                    for r in read_jsonl(p)}
        done = answered if done is None else done & answered
    return ids & done


def complete_layers(run) -> list[str]:
    """A round-robin run's questions up to its last full pass over the cells."""
    order = (run / "item_ids.txt").read_text().split()
    done = answered_by_every_effort(set(order))
    k = next((n for n, i in enumerate(order) if i not in done), len(order))
    return order[: k - k % CELLS]


def open_book() -> pd.DataFrame:
    """Every open-book answer, one row per question and effort level."""
    ids = {i for run in (SERPENT, SERPENT_EXT) for i in (run / "item_ids.txt").read_text().split()}
    ids |= set(complete_layers(YAHOO))
    rows = [row for run in RUNS if (run / REUSED_NONE).exists()
            for row in read_jsonl(run / REUSED_NONE)]
    rows += [r for p in sorted(p for run in RUNS for p in run.glob("results-*.jsonl"))
             for r in read_jsonl(p)]
    data = pd.DataFrame([{"item_id": r["item_id"], "split": r["dataset"], "hops": r["hops"],
                          "bucket": r["bucket"], "effort": r["effort"],
                          "correct": rescored(r)} for r in rows if r["item_id"] in ids])
    # A question re-asked after a failed attempt keeps its last answer.
    data = data.drop_duplicates(["item_id", "effort"], keep="last")
    assert len(data) == len(QWEN_EFFORTS) * len(ids)
    return restrict(data)


def accuracy_3d() -> None:
    """Open-book accuracy by hops and popularity decade, one panel per effort level."""
    opened = open_book()
    acc = 100 * opened.pivot_table(index=["effort", "bucket"], columns="hops", values="correct")
    decades = [d for d in DECADES if d in acc.index.get_level_values("bucket")]
    top = 10 * np.ceil(np.nanmax(acc.to_numpy()) / 10)
    fig = plt.figure(figsize=(7.0, 7.0 * 0.86))
    fig.subplots_adjust(left=0, right=0.97, bottom=0, top=0.97, wspace=0, hspace=0.02)
    axes = []
    for i, effort in enumerate(QWEN_EFFORTS):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d", computed_zorder=False)
        style.grid_bars(ax, acc.loc[effort].reindex(index=decades, columns=HOPS).to_numpy(), top)
        # Every hop and decade is ticked but every other one labelled, so the labels fit.
        ax.set_xticks(range(len(HOPS)), [h if i % 2 == 0 else "" for i, h in enumerate(HOPS)])
        ax.set_yticks(range(len(decades)), [style.decade_label(d) if i % 2 == 0 else ""
                                            for i, d in enumerate(decades)])
        ax.set_zticks(np.arange(0, top + 1, 40))
        ax.set_zlim(0, top)
        ax.set_xlabel("Depth (hops)", fontsize=5.5, labelpad=4)
        ax.set_ylabel("Popularity decade", fontsize=5.5, labelpad=6)
        ax.set_zlabel("Open-book\naccuracy (%)", fontsize=5.5, labelpad=8, linespacing=1.0)
        ax.tick_params(labelsize=4.5, pad=0)
        searched = "ddgs" if effort == "none" else "Serpent/ddgs"
        ax.set_title(f"{effort} ({searched})", fontsize=6.5, y=0.95)
        ax.view_init(elev=25, azim=-62)
        ax.set_box_aspect((2.4, 1.6 * len(decades) / 4, 0.9), zoom=1.05)
        style.white_panes(ax)
        axes.append(ax)
    # Drawn 1.25 times the printed size, so the text prints at 8pt rather than 10pt.
    style.fit_for_paper(fig, "open_accuracy_3d", axes, style.QUARTERS, scale=1.25)
    style.save(fig, "open_accuracy_3d", scale=1.25)


def gain_by_effort_and_popularity() -> None:
    """How much search raises accuracy over closed-book, by effort and popularity decade."""
    opened = open_book()
    closed = qwen_closed_book_last_line(set(opened.item_id))
    assert len(opened) == len(closed)
    acc = [100 * d.pivot_table(index="effort", columns="bucket", values="correct")
           for d in (opened, closed)]
    decades = [d for d in DECADES[::-1] if d in acc[0].columns]
    # xhigh in front and none at the back, since none's tall bars would hide every other row.
    efforts = QWEN_EFFORTS[::-1]
    gain = (acc[0] - acc[1]).reindex(index=efforts, columns=decades)
    top = 10 * np.ceil(np.nanmax(gain.to_numpy()) / 10)
    cmap = style.colormap()
    fig = plt.figure(figsize=(7.0 * 0.8, 7.0 * 0.62))
    fig.subplots_adjust(left=0, right=0.94, bottom=0.03, top=1)
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    x, y = np.meshgrid(np.arange(len(decades)), np.arange(len(efforts)))
    x, y, h = x.ravel(), y.ravel(), gain.to_numpy().ravel()
    assert (h > 0).all(), "a negative gain would need grey bars"
    # One bar at a time, back to front, each label just above its bar, so nearer bars cover both.
    for xi, yi, hi in sorted(zip(x, y, h, strict=True), key=lambda c: c[0] - c[1]):
        order = 3 * (xi - yi + len(efforts))
        ax.bar3d(xi - 0.35, yi - 0.25, 0, 0.7, 0.5, hi, color=cmap(hi / top), edgecolor="white",
                 linewidth=0.3, shade=True, zorder=order)
        label = ax.text(xi, yi, hi + 1.2, f"+{hi:.0f}", ha="center", va="bottom", fontsize=5,
                        color=style.INK, zorder=order + 1, gid=style.VALUE_GID)
        label.set_path_effects([withStroke(linewidth=1.6, foreground="#ffffff")])
    ax.set_xticks(range(len(decades)), [style.decade_label(d) for d in decades])
    ax.set_yticks(range(len(efforts)), efforts)
    ax.set_zticks(np.arange(0, top + 1, 10))
    ax.set_zlim(0, top)
    ax.set_xlabel("Popularity decade", fontsize=7, labelpad=6)
    ax.set_ylabel("Effort", fontsize=7, labelpad=14)
    ax.set_zlabel("Open $-$ closed\n(points)", fontsize=7, labelpad=8, linespacing=1.0)
    ax.tick_params(labelsize=6, pad=0)
    ax.tick_params(axis="y", pad=4)
    # Seen from higher up than the other 3D figures, since rows of similar height hide each other.
    ax.view_init(elev=40, azim=-62)
    ax.set_box_aspect((1.7, 1.6, 0.7), zoom=1.05)
    style.white_panes(ax)
    name = "open_minus_closed_effort_popularity_3d"
    style.fit_for_paper(fig, name, [ax], [(0.0, 1.0, 0.0, 1.0)])
    style.save(fig, name)


FIGURES = {
    "open_minus_closed_effort_popularity_3d": gain_by_effort_and_popularity,
    "open_accuracy_3d": accuracy_3d,
}
