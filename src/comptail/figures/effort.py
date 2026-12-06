"""Figures on reasoning effort: accuracy by effort and popularity, and accuracy against tokens."""

from __future__ import annotations

import json
import re
from collections import defaultdict

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patheffects import withStroke

from comptail.analysis.evalset import DECADES, questions, run_files
from comptail.eval.scoring import is_correct
from comptail.figures import style
from comptail.figures.runs import ASTRA_EFFORTS, QWEN_EFFORTS, astra, qwen_closed_book

SEED = 0
NAMES = ("Qwen3.8-27B", "gpt-6-astra")
# How far each 3D panel is zoomed into its half of the figure.
ZOOM = 1.4
# The norm of `set_box_aspect`'s aspect vector at zoom 1, which matplotlib (3.9+) scales to.
MPL_BOX_SCALE = 1.8294640721620434 * 25 / 24
ELEVATION = 30


def paired_gain(wide: pd.DataFrame, a: str, b: str, rng, reps: int = 2000):
    """Mean change in correctness from effort `a` to `b` on the same questions, with a 95%
    bootstrap interval that resamples whole relation chains.
    """
    d = wide[b].astype(float) - wide[a].astype(float)
    per_chain = d.groupby(wide.split).agg(["sum", "size"])
    s, n = per_chain["sum"].to_numpy(), per_chain["size"].to_numpy()
    idx = rng.integers(0, len(s), (reps, len(s)))
    estimates = s[idx].sum(1) / n[idx].sum(1)
    return float(d.mean()), *np.percentile(estimates, [2.5, 97.5])


def accuracy_table(data: pd.DataFrame, efforts: list[str]) -> pd.DataFrame:
    """Accuracy in percent by effort (rows) and decade (columns, most popular first)."""
    return 100 * data.pivot_table(index="effort", columns="bucket", values="correct").reindex(
        index=efforts, columns=DECADES[::-1])


def step_gains(data: pd.DataFrame, efforts: list[str]) -> pd.DataFrame:
    """The change in accuracy (points) between each pair of adjacent efforts, per decade."""
    rng = np.random.default_rng(SEED)
    wide = data.pivot_table(index=["bucket", "split", "item_id"], columns="effort",
                            values="correct").dropna().reset_index()
    rows = []
    for a, b in zip(efforts, efforts[1:], strict=False):
        for d in DECADES:
            mu, lo, hi = paired_gain(wide[wide.bucket == d], a, b, rng)
            rows.append({"step": f"{a}→{b}", "bucket": d, "gain": 100 * mu, "lo": 100 * lo,
                         "hi": 100 * hi, "clear": lo > 0 or hi < 0})
    return pd.DataFrame(rows)


def value_label(ax, x, y, z, text: str, bold: bool = False) -> None:
    """Print a bar's value just above it, with a white outline so it reads over other bars."""
    label = ax.text(x, y, z, text, ha="center", va="bottom", fontsize=5, color=style.INK,
                    zorder=10, gid=style.VALUE_GID, fontweight="bold" if bold else "normal")
    label.set_path_effects([withStroke(linewidth=1.6, foreground="#ffffff")])


def draw_accuracy_bars(ax, acc: pd.DataFrame, top: float) -> None:
    """Draw an effort x decade accuracy table as 3D bars, coloured up to `top`."""
    cmap = style.colormap()
    decades, efforts = list(acc.columns), list(acc.index)
    x, y = np.meshgrid(np.arange(len(decades)), np.arange(len(efforts)))
    x, y, h = x.ravel(), y.ravel(), acc.to_numpy().ravel()
    ax.bar3d(x - 0.4, y - 0.3, 0, 0.8, 0.6, h, color=cmap(h / top), edgecolor="white",
             linewidth=0.3, shade=True)
    for xi, yi, hi in zip(x, y, h, strict=True):
        value_label(ax, xi, yi, hi + 2.5, f"{hi:.0f}" if hi >= 10 else f"{hi:.1f}")
    ax.set_xticks(range(len(decades)), [style.decade_label(d) for d in decades])
    ax.set_yticks(range(len(efforts)), efforts)
    ax.set_zticks(np.arange(0, top + 1, 40))
    ax.set_zlim(0, top)
    ax.set_xlabel("Popularity decade", fontsize=7, labelpad=6)
    ax.set_ylabel("Effort", fontsize=7, labelpad=14)
    ax.set_zlabel("Accuracy (%)", fontsize=7, labelpad=2)
    ax.tick_params(labelsize=6, pad=0)
    ax.tick_params(axis="y", pad=4)
    ax.view_init(elev=ELEVATION, azim=-72)
    # A deeper effort axis keeps its tick labels apart at the paper's text size.
    ax.set_box_aspect((2.0, 2.4 * len(efforts) / 4, 0.8), zoom=ZOOM)
    style.white_panes(ax)


def draw_step_bars(ax, gain: pd.DataFrame, efforts: list[str], top: float,
                   bottom: float) -> None:
    """Draw the per-decade gains between adjacent efforts as 3D bars, bold where the 95%
    interval excludes zero, with the first step at the back.
    """
    decades = DECADES[::-1]
    steps = [f"{a}→{b}" for a, b in zip(efforts, efforts[1:], strict=False)][::-1]
    g = gain.set_index(["step", "bucket"])
    h = np.array([[g.loc[(s, d), "gain"] for d in decades] for s in steps]).round(1) + 0.0
    clear = np.array([[g.loc[(s, d), "clear"] for d in decades] for s in steps])
    cmap = style.colormap()
    x, y = np.meshgrid(np.arange(len(decades)), np.arange(len(steps)))
    x, y, hv, cv = x.ravel(), y.ravel(), h.ravel(), clear.ravel()
    colors = [cmap(v / top) if v >= 0 else "#9ca3af" for v in hv]
    ax.bar3d(x - 0.4, y - 0.3, np.minimum(hv, 0), 0.8, 0.6, np.abs(hv), color=colors,
             edgecolor="white", linewidth=0.3, shade=True)
    for xi, yi, hi, ci in zip(x, y, hv, cv, strict=True):
        value_label(ax, xi, yi, max(hi, 0) + 1.2, f"{hi:+.1f}" if abs(hi) < 10 else f"{hi:+.0f}",
                    bold=ci)
    ax.set_xticks(range(len(decades)), [style.decade_label(d) for d in decades])
    # Each step is named by the level it moves to, e.g. "Δlow", to fit at the paper's text size.
    ax.set_yticks(range(len(steps)), ["Δ" + s.split("→")[1] for s in steps])
    ax.set_zticks(np.arange(0, top + 1, 10))
    ax.set_zlim(bottom, top)
    ax.set_xlabel("Popularity decade", fontsize=7, labelpad=6)
    ax.set_ylabel("Change in Effort", fontsize=7, labelpad=12)
    ax.set_zlabel("Change in accuracy\n(points)", fontsize=7, labelpad=8, linespacing=1.0)
    ax.tick_params(labelsize=6, pad=0)
    # Keep each Δ clear of the effort axis line.
    ax.tick_params(axis="y", pad=9)
    ax.view_init(elev=ELEVATION, azim=-72)
    # Deeper rows than the bars need, so the step names do not collide.
    ax.set_box_aspect((2.0, 2.6 * 0.3125 * len(steps), 0.9), zoom=ZOOM)
    style.white_panes(ax)


# Laying out two 3D panels side by side at the golden ratio.

def pair_figure(height: float):
    """A figure with two 3D panels side by side, each model's name above its panel."""
    fig = plt.figure(figsize=(7.0 * 1.6, 7.0 * height))
    axes = [fig.add_axes((x, 0.0, 0.5, 0.97), projection="3d", computed_zorder=False)
            for x in (0.0, 0.5)]
    for x, name in zip((0.25, 0.75), NAMES, strict=True):
        fig.text(x, 1.0, name, ha="center", va="top", fontsize=9, fontweight="bold",
                 color=style.INK)
    return fig, axes


def resize(fig, axes, height: float, shift: float = 0.0, texts=()) -> None:
    """Change the canvas height, keeping the panels' and `texts`' sizes in inches and raising
    them by `shift` inches.
    """
    w, h = fig.get_size_inches()
    boxes = [ax.get_position() for ax in axes]
    places = [t.get_position() for t in texts]
    fig.set_size_inches(w, height)
    for ax, b in zip(axes, boxes, strict=True):
        ax.set_position((b.x0, (b.y0 * h + shift) / height, b.width, b.height * h / height))
    for t, (x, y) in zip(texts, places, strict=True):
        t.set_position((x, (y * h + shift) / height))


def lowest_label(fig, axes) -> float:
    """The bottom of the lowest label of either panel, in inches from the canvas bottom."""
    fig.canvas.draw()
    renderer, to_figure = fig.canvas.get_renderer(), fig.transFigure.inverted()
    low = min(style.drawn_text_box(ax, renderer).transformed(to_figure).y0 for ax in axes)
    return low * fig.get_figheight()


def trim_bottom(fig, axes, pad: float = 0.03) -> None:
    """Cut the canvas to `pad` inches below the lowest label."""
    cut = max(0.0, lowest_label(fig, axes) - pad)
    resize(fig, axes, fig.get_figheight() - cut, shift=-cut)


def add_bottom_label(fig, axes, text: str, gap: float = 0.06, pad: float = 0.03) -> None:
    """Grow the canvas downwards and centre `text` under both panels."""
    label = fig.text(0.5, 0.0, text, ha="center", va="bottom", fontsize=style.BODY_PT)
    low = lowest_label(fig, axes)
    height = label.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi
    grow = height + gap + pad - low
    new_height = fig.get_figheight() + grow
    resize(fig, axes, new_height, shift=grow, texts=[t for t in fig.texts if t is not label])
    label.set_position((0.5, pad / new_height))


def fit_level(fig, axes) -> None:
    """Zoom both panels by the same amount to fill their halves, with their floors level."""
    style.print_size(fig, 1.0)
    for _ in range(20):
        fig.canvas.draw()
        to_figure = fig.transFigure.inverted()
        top = min(t.get_window_extent().transformed(to_figure).y0 for t in fig.texts) - 0.01
        halves = [(0.0, 0.5, 0.0, top), (0.5, 1.0, 0.0, top)]
        style.fit_3d_panels(fig, axes, halves)
        zoom = min(np.linalg.norm(ax._box_aspect) / MPL_BOX_SCALE for ax in axes)
        style.fit_3d_panels(fig, axes, halves, start=zoom)
        left, right = (ax.get_position() for ax in axes)
        axes[1].set_position((right.x0, left.y0, right.width, right.height))
        fig.canvas.draw()
        box = style.drawn_text_box(axes[1], fig.canvas.get_renderer()).transformed(to_figure)
        # Levelling can push the right panel past the edge, so bring it back.
        shift = min(0.0, 0.995 - box.x1)
        axes[1].set_position((right.x0 + shift, left.y0, right.width, right.height))
        if box.y1 <= top and box.y0 >= 0.0:
            trim_bottom(fig, axes)
            return
        w, h = fig.get_size_inches()
        fig.set_size_inches(w, h * 1.03)
    raise RuntimeError("the panels did not fit")


def share_axis_titles(fig, axes) -> None:
    """Label the side axes once at the outer right and the floor axis once, under both panels."""
    floor = axes[0].get_xlabel()
    for ax in axes:
        ax.set_xlabel("")
    axes[0].set_ylabel("")
    axes[0].set_zlabel("")
    fit_level(fig, axes)
    add_bottom_label(fig, axes, floor)


def trim_top(fig, axes, gap: float = 0.08, pad: float = 0.03) -> None:
    """Hang the model names `gap` inches above the panels and cut the canvas `pad` above them."""
    fig.canvas.draw()
    renderer, to_figure = fig.canvas.get_renderer(), fig.transFigure.inverted()
    h = fig.get_figheight()
    panels = max(style.drawn_text_box(ax, renderer).transformed(to_figure).y1 for ax in axes) * h
    names = [t for t in fig.texts if t.get_va() == "top"]
    tallest = max(t.get_window_extent(renderer).height for t in names) / fig.dpi
    new_height = panels + gap + tallest + pad
    resize(fig, axes, new_height, texts=[t for t in fig.texts if t not in names])
    for t in names:
        t.set_position((t.get_position()[0], (new_height - pad) / new_height))


def pad_to_height(fig, axes, height: float) -> None:
    """Grow the canvas evenly above and below to `height` inches."""
    resize(fig, axes, height, shift=(height - fig.get_figheight()) / 2, texts=list(fig.texts))


def golden_pair(build):
    """Lay the two panels out as large as they fit undistorted, shrinking them if needed, then
    pad the canvas to the golden ratio; `build(height)` returns a laid-out (fig, axes).
    """
    target = style.TEXT_WIDTH_IN / style.GOLDEN
    fig, axes = build(1.6)
    trim_top(fig, axes)
    if fig.get_figheight() > target:
        plt.close(fig)
        lo, hi = 0.4, 1.6
        for _ in range(10):
            mid = (lo + hi) / 2
            fig, axes = build(mid)
            trim_top(fig, axes)
            lo, hi = (mid, hi) if fig.get_figheight() <= target else (lo, mid)
            plt.close(fig)
        fig, axes = build(lo)
        trim_top(fig, axes)
    pad_to_height(fig, axes, target)
    return fig


def draw_pair(name: str, draw) -> None:
    """Draw one panel per model with `draw(ax, i)`, lay them out, and save the figure."""

    def build(height: float):
        fig, axes = pair_figure(height)
        for i, ax in enumerate(axes):
            draw(ax, i)
        share_axis_titles(fig, axes)
        return fig, axes

    style.save(golden_pair(build), name)


def accuracy_by_effort_and_popularity() -> None:
    """Accuracy by effort and popularity decade for Qwen and Astra, on one vertical scale."""
    # Accuracy can use every answered question for both models; the paired steps below cannot.
    tables = [accuracy_table(qwen_closed_book(), QWEN_EFFORTS),
              accuracy_table(astra(only_where_max_answered=False), ASTRA_EFFORTS)]
    top = 10 * np.ceil(max(t.to_numpy().max() for t in tables) / 10)
    draw_pair("accuracy_effort_popularity_3d_qwen_astra",
              lambda ax, i: draw_accuracy_bars(ax, tables[i], top))


def accuracy_gain_per_effort_step() -> None:
    """The gain from each step up in effort, by popularity decade, for Qwen and Astra."""
    gains = [step_gains(qwen_closed_book(), QWEN_EFFORTS), step_gains(astra(), ASTRA_EFFORTS)]
    values = np.concatenate([g.gain.round(1).to_numpy() for g in gains])
    top, bottom = 5 * np.ceil(values.max() / 5), min(0, np.floor(values.min()))
    efforts = (QWEN_EFFORTS, ASTRA_EFFORTS)

    def draw(ax, i):
        draw_step_bars(ax, gains[i], efforts[i], top, bottom)
        if i == 1:
            # Room for the long "Δmedium" tick label.
            ax.yaxis.labelpad += 12

    draw_pair("accuracy_effort_step_3d_qwen_astra", draw)


# Accuracy against reasoning tokens, for all four models.

TOKEN_RUNS = {"Qwen3.8-27B": "native", "gpt-oss-20b": "native_openai-gpt-oss-20b",
              "Muse-Glimmer-30B": "native_meta-models-muse-glimmer-30b"}
ASTRA = "gpt-6-astra"
ALL_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
# Where the zero-token level sits on the log axis, left of the axis break.
ZERO_X = 40
LOWER_PANEL_MIN = 6
# The Astra panel's height as a share of the panel below it.
TOP_SHARE = 0.45
MARKERS = {"Qwen3.8-27B": (style.RAMP[0], "o"), "gpt-oss-20b": (style.RAMP[2], "s"),
           "Muse-Glimmer-30B": (style.RAMP[3], "^"), ASTRA: (style.RAMP[1], "D")}


def final_text(row: dict) -> str:
    """The visible answer text of a response, after any reasoning and special tokens."""
    t = row["text"]
    if "to=user<|message|>" in t:
        t = t.split("to=user<|message|>", 1)[1]
    elif "<|channel|>final<|message|>" in t:
        t = t.rsplit("<|channel|>final<|message|>", 1)[1]
    elif "</think>" in t:
        t = t.rsplit("</think>", 1)[1]
    return re.sub(r"<\|[^|]*\|>.*$", "", t, flags=re.S).strip()


def answer_after_examples(row: dict, question: str) -> str | None:
    """The answer to the real question when a model first re-answered the few-shot examples,
    which ends its stored answer early, or None when it did not.
    """
    lines = [x.strip() for x in final_text(row).split("\n") if x.strip()]
    lower = [x.lower() for x in lines]
    # Bonn answers the last few-shot example; the three before it name these.
    bonn = next((i for i, x in enumerate(lower) if "bonn" in x), None)
    if not bonn:
        return None
    if not all(a in " ".join(lower[:bonn]) for a in ("james cameron", "paris", "philip k. dick")):
        return None
    for line in lines[bonn + 1:]:
        rest = line.replace("*", "").strip()
        at = rest.lower().find(question)
        if at >= 0:
            rest = (rest[:at] + rest[at + len(question):]).strip()
        rest = re.sub(r"^(question|answer)\s*:\s*", "", rest, flags=re.I)
        if re.search(r"\w", re.sub(r"^\W*\d+\W*", "", rest)):
            return rest
    return None


def chain_bootstrap(y: np.ndarray, chains: np.ndarray, seed: int = 0) -> np.ndarray:
    """A 95% interval for the mean of `y` from 2,000 resamples of whole relation chains."""
    uniq, inv = np.unique(chains, return_inverse=True)
    s, n = np.bincount(inv, y), np.bincount(inv)
    rng = np.random.default_rng(seed)
    draws = [(w * s).sum() / (w * n).sum() for w in
             (np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
              for _ in range(2000))]
    return np.percentile(draws, [2.5, 97.5])


def token_table() -> pd.DataFrame:
    """Accuracy and median reasoning tokens for each model and effort."""
    prompts = {r["item_id"]: r for path in run_files("native", "prompts.jsonl")
               for r in map(json.loads, path.open())}
    runs = {}
    for model, run in TOKEN_RUNS.items():
        paths = run_files(run, "results-*.jsonl") + run_files(f"{run}/none", "results-*.jsonl")
        runs[model] = [json.loads(x) for p in paths for x in open(p)]
    rows = [json.loads(x) for run in ("gateway_gpt-6-astra", "gateway_gpt-6-astra_max")
            for p in run_files(run, "results.jsonl") for x in open(p)]
    # Astra's max level answered fewer questions, so every Astra level keeps only those.
    reached = {r["item_id"] for r in rows if r["effort"] == "max"}
    runs[ASTRA] = [r for r in rows if r["item_id"] in reached]
    keep = set(questions().index)

    def score(r: dict) -> bool:
        item = prompts[r["item_id"]]
        answer = None
        if r["answer_complete"]:
            answer = answer_after_examples(r, item["question"].lower())
        return bool(r["correct_full"]) if answer is None else is_correct(answer, item["golds"])

    out = []
    for model, rows in runs.items():
        by_effort = defaultdict(list)
        for r in rows:
            if r["item_id"] in keep:
                by_effort[r["effort"]].append(r)
        for effort in ALL_EFFORTS:
            cell = by_effort.get(effort)
            if not cell:
                continue
            assert len({r["item_id"] for r in cell}) == len(cell)
            y = np.array([score(r) for r in cell], float)
            lo, hi = chain_bootstrap(y, np.array([r["dataset"] for r in cell]))
            tokens = float(np.median([r["reasoning_tokens"] or 0 for r in cell]))
            out.append({"model": model, "effort": effort, "accuracy": y.mean() * 100,
                        "ci_low": lo * 100, "ci_high": hi * 100, "tokens": tokens})
    return pd.DataFrame(out)


def accuracy_vs_tokens() -> None:
    """Accuracy against median reasoning tokens per effort, Astra on a separate upper panel."""
    df = token_table()
    plt.rcParams.update({"font.size": style.BODY_PT})
    upper = df[df.model == ASTRA]
    top_lo, top_hi = 5 * np.floor(upper.ci_low.min() / 5), 5 * np.ceil(upper.ci_high.max() / 5)
    fig, (top, ax) = plt.subplots(2, 1, sharex=True,
                                  figsize=(7.0, 7.0 / style.GOLDEN * (1 + TOP_SHARE)),
                                  gridspec_kw={"height_ratios": [TOP_SHARE, 1]},
                                  constrained_layout=True)
    for model, (color, marker) in MARKERS.items():
        g = df[df.model == model].copy()
        g["x"] = g.tokens.where(g.tokens > 0, ZERO_X)
        g = g.sort_values("x")
        panel = top if model == ASTRA else ax
        panel.plot(g.x, g.accuracy, color=color, linewidth=1.6, zorder=2)
        panel.errorbar(g.x, g.accuracy, yerr=[g.accuracy - g.ci_low, g.ci_high - g.accuracy],
                       fmt=marker, color=color, markersize=7, markeredgecolor="white",
                       markeredgewidth=0.8, elinewidth=1.0, capsize=2.5, zorder=3, label=model)
    ax.set_xscale("log")
    ax.set_xlim(28, 42000)
    ax.set_ylim(LOWER_PANEL_MIN, 26)
    top.set_ylim(top_lo, top_hi)
    # Ticks every 20 points, so the short upper panel's labels do not touch.
    top.set_yticks(np.arange(10 * np.ceil(top_lo / 10), top_hi + 0.1, 20))
    ax.set_xticks([ZERO_X, 100, 1000, 10000], ["0", "100", "1,000", "10,000"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.FixedLocator(
        [m * d for d in (100, 1000, 10000) for m in range(2, 10) if m * d <= 40000]))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Median reasoning tokens per response (log scale)")
    fig.supylabel("Accuracy (%)", fontsize=11)
    # Mark the break between the zero-token point and the log axis.
    ax.text(63, LOWER_PANEL_MIN, "//", ha="center", va="center", fontsize=11, color="#555555",
            clip_on=False, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    for a in (top, ax):
        a.grid(axis="y", color="#e6e6e6", linewidth=0.7)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
    top.spines["bottom"].set_visible(False)
    top.tick_params(axis="x", which="both", bottom=False)
    # Diagonal marks on the y-axis where the two panels are cut apart.
    mark = {"marker": [(-1, -0.5), (1, 0.5)], "markersize": 8, "linestyle": "none",
            "color": "k", "mec": "k", "mew": 0.8, "clip_on": False}
    top.plot([0], [0], transform=top.transAxes, **mark)
    ax.plot([0], [1], transform=ax.transAxes, **mark)
    handles, labels = [], []
    for a in (top, ax):
        h, lab = a.get_legend_handles_labels()
        handles += h
        labels += lab
    fig.legend(handles, labels, frameon=False, loc="outside right center", ncol=1)
    style.save(fig, "accuracy_vs_tokens_astra")


FIGURES = {
    "accuracy_effort_popularity_3d_qwen_astra": accuracy_by_effort_and_popularity,
    "accuracy_effort_step_3d_qwen_astra": accuracy_gain_per_effort_step,
    "accuracy_vs_tokens_astra": accuracy_vs_tokens,
}
