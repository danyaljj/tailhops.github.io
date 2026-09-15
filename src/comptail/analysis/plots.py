"""Every `plot_*` figure in one place, each saving under `figure_dir(split, model, condition)`
and returning the path it wrote; run `python -m comptail.analysis.plots --help` for the per-figure
subcommands.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from comptail import config
from comptail.analysis.join import load_merged
from comptail.analysis.palette import (
    CONDITION_GEOMEAN_RAMP,
    CONDITION_MARKER,
    sample_ramp,
)
from comptail.analysis.stats import binned_rate, decade_bins, log_bins, wilson
from comptail.config import CLOSED_BOOK, FIGURES_DIR, OPEN_BOOK, model_tag
from comptail.data import BASE_SPLITS, CHAIN_SPLITS, GRAPH_SPLITS
from comptail.data import SPLITS as TWOHOP_SPLITS
from comptail.data.chains import CHAIN_SPECS
from comptail.data.graphs import GRAPH_SPECS
from comptail.data.naming import base_split, n_hops
from comptail.data.paths import freq_table_path, out_path_for
from comptail.data.templated import SCHEMAS
from comptail.eval.io import load_results
from comptail.eval.runner import EFFORT_LEVELS, FULL_HOP
from comptail.freq.pvtable import (
    add_canonical_axes,
    geomean_freq,
    leg_axes,
    node_axes,
    path_axes,
)

# ---------------------------------------------------------------------------
# Palette, labels, and binning — shared so every figure reads as one system.
# ---------------------------------------------------------------------------

# Deep palette, keyed by the role each entity plays in the 2-hop chain.
COL_HEAD = "#4C72B0"      # blue
COL_BRIDGE = "#DD8452"    # orange
COL_ANSWER = "#55A868"    # green
COL_LONGTAIL = "#C44E52"  # red — the rare-answer group
COL_DENSE = "#4C72B0"     # blue — the common-answer group
FREQ_COLORS = {"f_head": COL_HEAD, "f_bridge": COL_BRIDGE, "f_answer": COL_ANSWER}

# Okabe-Ito by slot POSITION for the factorial main-effects figure, where every slot shares one axis
# and the COL_HEAD/BRIDGE/ANSWER trio's orange/green pair is indistinguishable under protanopia.
SLOT_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
# Redundant shape encoding, so the lines survive greyscale printing too.
SLOT_MARKERS = ["o", "s", "^", "D"]

# Per-hop line colors/markers, whose first two keep the 2-hop figures' existing look.
HOP_COLORS = [COL_HEAD, COL_BRIDGE, "#8172B2", COL_LONGTAIL]
HOP_MARKERS = ["s", "^", "D", "v"]


def _chain_label(spec) -> str:
    """A split's title fragment: its node names in chain order."""
    return "Chain: " + " → ".join(spec.node_names)


# Every pool the two registries define, since a `ChainSchema` now carries node names too.
POOL_SPECS = {**SCHEMAS, **CHAIN_SPECS}
# How each subset qualifies its pool's label.
_VARIANT_LABEL = {
    "_stratified": "factorial",
    "_stratified_mini": "factorial, mini",
    "_sample": "sample",
    "_mini": "mini",
}

def _graph_label(spec) -> str:
    """A parallel split's title fragment: its combinator, its width, and one leg's chain."""
    legs = " | ".join(
        dict.fromkeys(" → ".join(CHAIN_SPECS[leg.pool].node_names) for leg in spec.legs)
    )
    return f"{spec.combinator.value.title()} {spec.n_legs}× ({legs})"


SPLIT_LABEL = {
    **{key: _chain_label(spec) for key, spec in POOL_SPECS.items()},
    **{key: _graph_label(spec) for key, spec in GRAPH_SPECS.items()},
    **{
        f"{key}{suffix}": f"{_chain_label(spec)} ({note})"
        for suffix, note in _VARIANT_LABEL.items()
        for key, spec in POOL_SPECS.items()
    },
    **{
        f"{key}{suffix}": f"{_graph_label(spec)} ({note})"
        for suffix, note in _VARIANT_LABEL.items()
        for key, spec in GRAPH_SPECS.items()
    },
}

# The selectable splits are whichever have been built; `--split all` expands to the base pools.
SPLITS = [*TWOHOP_SPLITS, *CHAIN_SPLITS, *GRAPH_SPLITS]

DEFAULT_HOPS = ("acc_A (hop A)", "acc_B (hop B)")
# The whole alphabet, since a parallel pool spans one edge per leg hop plus the combination.
_HOP_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# The 2-hop slot names, used only for a split no registry knows.
TWOHOP_SLOTS = ("head", "bridge", "answer")


def spec_for(split: str):
    """The `ChainSpec` or `ChainSchema` behind a split, or None for a non-chain benchmark."""
    return POOL_SPECS.get(base_split(split))


def graph_spec_for(split: str):
    """The `GraphSpec` behind a parallel split, or None when the slug is not one."""
    return GRAPH_SPECS.get(base_split(split))


def chain_shape(split: str) -> tuple[int, tuple[str, ...]]:
    """`(edges the composed question spans, one name per DESIGN slot)`, so no figure calls a 3-hop
    chain 2-hop.

    A parallel pool's slots are its legs rather than its nodes, matching the axis its design
    stratifies on — see "Conventions & gotchas".
    """
    if (graph := graph_spec_for(split)) is not None:
        return n_hops(split), tuple(f"leg{j + 1}" for j in range(graph.n_legs))
    spec = spec_for(split)
    if spec is None:
        return n_hops(split), TWOHOP_SLOTS
    return spec.n_hops, tuple(spec.node_names[: spec.n_entity_nodes])


def answer_is_measurable(split: str) -> bool:
    """Whether the composed answer carries a popularity axis, i.e. is an entity not a date
    literal.
    """
    # A comparison answers with one of its own heads, which always carries a pageview.
    if graph_spec_for(split) is not None:
        return True
    spec = spec_for(split)
    return spec is None or not spec.terminal_literal


def split_label(split: str) -> str:
    """Human-readable split name for a title."""
    return SPLIT_LABEL.get(split, split)


def acc_label(split: str) -> str:
    """Axis/legend name for the composed question's accuracy, which is N-hop on a chain split."""
    n = chain_shape(split)[0]
    return "accuracy" if n == 1 else f"{n}-hop accuracy"


def composed_answer_label(split: str) -> str:
    """How to name the composed answer in prose, e.g. `3-hop answer`."""
    n = chain_shape(split)[0]
    return "answer" if n == 1 else f"{n}-hop answer"


def penalty_label(split: str) -> str:
    """What the compositional penalty subtracts, which past 2 hops is the product over every hop."""
    n = chain_shape(split)[0]
    return f"mean penalty = {n}hop − " + "·".join(f"acc_{_HOP_LETTERS[i]}" for i in range(n))


def hop_labels(split: str) -> tuple[str, ...]:
    """One legend label per single-hop control, naming the nodes that hop connects."""
    if (graph := graph_spec_for(split)) is not None:
        return _graph_hop_labels(graph)
    spec = spec_for(split)
    if spec is None:
        return DEFAULT_HOPS
    names = spec.node_names
    return tuple(
        f"acc_{_HOP_LETTERS[i]} ({names[i]}→{names[i + 1]})" for i in range(spec.n_hops)
    )


def _graph_hop_labels(graph) -> tuple[str, ...]:
    """A parallel pool's edge labels: every leg's hops in order, then the combination itself."""
    out: list[str] = []
    for j, leg in enumerate(graph.legs):
        names = CHAIN_SPECS[leg.pool].node_names
        for i in range(len(names) - 1):
            out.append(f"acc_{_HOP_LETTERS[len(out)]} (L{j + 1} {names[i]}→{names[i + 1]})")
    out.append(f"acc_{_HOP_LETTERS[len(out)]} ({graph.combinator.value})")
    return tuple(out)


def hop_correct(df: pd.DataFrame) -> list[np.ndarray]:
    """One per-hop correctness column per hop, off `correct_hops` at any chain length."""
    hops = np.array(df.correct_hops.tolist(), dtype=bool)
    return [hops[:, i] for i in range(hops.shape[1])]

REASONING_MODEL_DEFAULT = "Qwen/Qwen3.5-9B"
FACTORIAL_MODEL_DEFAULT = "Qwen/Qwen3.5-9B"
VLLM_EFFORT_ORDER = list(EFFORT_LEVELS)  # none, low, medium, high, xhigh
# Gateway reasoning budgets — keep in sync with OPENAI_REASONING_EFFORTS in eval/runner.py.
OPENAI_EFFORT_ORDER = ["minimal", "low", "medium", "high"]


def effort_order(backend: str) -> list[str]:
    """The effort ladder `backend` writes result subdirs for, low->high."""
    return OPENAI_EFFORT_ORDER if backend == "openai" else VLLM_EFFORT_ORDER




def _set_decade_xticks(ax: plt.Axes, bins: np.ndarray) -> None:
    """Symlog x-axis (a literal 0 origin, log past `bins[0]`) with ticks forced onto `decade_bins`'
    own edges plus 0, or matplotlib's default locator drops to non-decade subticks that stop lining
    up with the bins."""
    linthresh = float(bins[0])
    ax.set_xscale("symlog", linthresh=linthresh, linscale=0.4)
    ticks = np.concatenate([[0.0], bins])
    ax.set_xticks(ticks)
    ax.set_xticks([], minor=True)

    def _fmt(x: float, _pos: int) -> str:
        if x == 0:
            return "0"
        return f"$10^{{{round(np.log10(x))}}}$"

    ax.xaxis.set_major_formatter(mtick.FuncFormatter(_fmt))
    ax.set_xlim(left=0)


def _fit_decade_xlim(ax: plt.Axes, plotted_cx: Sequence[np.ndarray]) -> None:
    """Narrow the x-axis to the extreme bin centers actually drawn plus a small log-space margin,
    dropping the unused origin and the headroom `decade_bins` leaves for the whole pool.
    """
    cx = np.concatenate(plotted_cx)
    pad = 10**0.15
    ax.set_xlim(cx.min() / pad, cx.max() * pad)


def yerr(rate: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Asymmetric error-bar array for matplotlib, clamped at 0 since the shifted Wilson center can
    put
    p outside [lo, hi].
    """
    return np.clip(np.vstack([rate - lo, hi - rate]), 0, None)


def run_results_path(
    split: str, model: str, effort: str | None, *, condition: str = CLOSED_BOOK
) -> Path:
    """Sweep-tree results path for one (split, model, effort), delegating to the one definition
    in `config` so this never drifts from what the runners write.
    """
    # backend="vllm" only steers the flat legacy branch, which a non-None effort already rules out.
    return out_path_for(split, "vllm", model, effort or "default", condition=condition)


def available_efforts(
    split: str, model: str, backend: str, *, condition: str = CLOSED_BOOK
) -> list[str]:
    """Effort levels (in ladder order) that have a frozen results file."""
    out = []
    for effort in effort_order(backend):
        path = run_results_path(split, model, effort, condition=condition)
        if not path.exists():
            print(f"skip {effort}: {path.name} not found")
        elif path.stat().st_size == 0:
            print(f"skip {effort}: {path.name} is empty (a crashed or unstarted run)")
        else:
            out.append(effort)
    return out


def models_tag(model: str | Sequence[str]) -> str:
    """The directory (and filename) slug for the model a figure reads, which past one model is a
    count rather than a name.
    """
    if isinstance(model, str):
        return model_tag(model)
    return model_tag(model[0]) if len(model) == 1 else f"{len(model)}models"


def figure_dir(
    split: str, model: str | Sequence[str] | None = None, condition: str | None = None
) -> Path:
    """Where a figure lives — `figures/{n}-hop/{pool}/{model}/{condition}/`, each segment dropped
    from the right when the figure does not read one, so scope reads off depth.
    """
    out = FIGURES_DIR / f"{chain_shape(split)[0]}-hop" / base_split(split)
    if model is None:
        return out
    out = out / models_tag(model)
    return out if condition is None else out / condition


def _save(
    fig, split: str, name: str, *, model: str | Sequence[str] | None = None,
    condition: str | None = None, tight_bbox: bool = False,
) -> Path:
    out = figure_dir(split, model, condition) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, **({"bbox_inches": "tight"} if tight_bbox else {}))
    plt.close(fig)
    print(f"wrote {out}")
    return out


# ---------------------------------------------------------------------------
# H1/H2 — accuracy & penalty vs answer popularity (the pageview axis).
# ---------------------------------------------------------------------------
def plot_acc_vs_popularity(
    split: str, model: str | None = None, effort: str | None = None
) -> Path:
    """Binned composed-question accuracy (every single hop overlaid) and mean compositional penalty
    vs the answer entity's Wikipedia pageviews, reading one run from the sweep tree when `model` is
    given.
    """
    path = run_results_path(split, model, effort) if model else None
    if path is not None and not path.exists():
        raise SystemExit(f"no results at {path}")
    df = load_merged(split, results_path=path)
    pop_col = "pv_answer" if "pv_answer" in df.columns else "f_answer"
    pop = df[pop_col].to_numpy(float)
    bins = log_bins(pop, n=12)

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )

    # --- top: accuracies -----------------------------------------------------
    labels = hop_labels(split)
    series = [(acc_label(split), df.correct_full.to_numpy(bool), COL_ANSWER, "o", "-")]
    series += [
        (labels[i], correct, HOP_COLORS[i % len(HOP_COLORS)],
         HOP_MARKERS[i % len(HOP_MARKERS)], "--")
        for i, correct in enumerate(hop_correct(df))
    ]
    for label, correct, color, marker, ls in series:
        cx, rate, lo, hi, n = binned_rate(pop, correct, bins)
        ax.errorbar(
            cx, rate, yerr=yerr(rate, lo, hi), color=color, marker=marker,
            linestyle=ls, capsize=2, label=label, linewidth=1.5,
        )
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1)
    run = f"\n{model} — reasoning effort: {effort or 'default'}" if model else ""
    ax.set_title(
        f"{split_label(split)}: accuracy vs answer popularity "
        f"(n={len(df)}){run}"
    )
    ax.legend()

    # --- bottom: mean penalty per bin ---------------------------------------
    cx, pen, plo, phi, n = binned_rate(pop, df.penalty.to_numpy(float), bins)
    ax2.errorbar(cx, pen, yerr=yerr(pen, plo, phi), color=COL_LONGTAIL, marker="D",
                 capsize=2, linewidth=1.5, label=penalty_label(split))
    ax2.axhline(0, color="0.6", linewidth=0.8)
    ax2.set_ylabel("penalty")
    ax2.set_xlabel("answer Wikipedia pageviews (log scale)")
    ax2.set_xscale("log")
    ax2.legend()

    fig.tight_layout()
    suffix = f"__{model_tag(model)}__{effort or 'default'}" if model else ""
    return _save(
        fig, split, f"acc_vs_popularity_{split}{suffix}.png",
        model=model, condition=CLOSED_BOOK if model else None,
    )


# ---------------------------------------------------------------------------
# H1 — accuracy vs f_answer over log bins.
# ---------------------------------------------------------------------------
def plot_acc_vs_fanswer(split: str) -> Path:
    """Binned composed-question accuracy (every single hop overlaid) vs the answer's corpus
    frequency, with p25/p75 axvlines marking the long-tail and dense cutoffs.
    """
    df = load_merged(split)
    f = df.f_answer.to_numpy(float)
    bins = log_bins(f, n=12)

    labels = hop_labels(split)
    series = [(acc_label(split), df.correct_full.to_numpy(bool), COL_ANSWER, "o", "-")]
    series += [
        (labels[i], correct, HOP_COLORS[i % len(HOP_COLORS)],
         HOP_MARKERS[i % len(HOP_MARKERS)], "--")
        for i, correct in enumerate(hop_correct(df))
    ]

    fig, ax = plt.subplots(figsize=(10, 6))
    for label, correct, color, marker, ls in series:
        cx, rate, lo, hi, n = binned_rate(f, correct, bins)
        ax.errorbar(
            cx, rate, yerr=yerr(rate, lo, hi), color=color, marker=marker,
            linestyle=ls, capsize=2, label=label, linewidth=1.5,
        )

    p25, p75 = np.quantile(f[f > 0], [0.25, 0.75])
    for val, name, c in [(p25, "p25 (long-tail)", "#C44E52"), (p75, "p75 (dense)", "#8172B2")]:
        ax.axvline(val, color=c, linestyle=":", linewidth=1)
        ax.text(val, 0.02, f"{name}\n{val:,.0f}", rotation=90, va="bottom", ha="right",
                fontsize=8, color=c)

    ax.set_xscale("log")
    ax.set_xlabel("f_answer (log scale)")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1)
    ax.set_title(
        f"{split_label(split)}: accuracy vs answer frequency (n={len(df)})"
    )
    ax.legend()
    fig.tight_layout()
    return _save(fig, split, f"acc_vs_fanswer_{split}.png")


# ---------------------------------------------------------------------------
# H1 — composed-question accuracy against each frequency axis, on a shared y.
# ---------------------------------------------------------------------------
def plot_acc_vs_freq_3panel(split: str) -> Path:
    """The same binned composed-question accuracy against each of f_head / f_bridge / f_answer on a
    shared y-axis, so the slopes are directly comparable.
    """
    df = load_merged(split)
    correct = df.correct_full.to_numpy(bool)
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
        ax.set_title(f"{acc_label(split)} vs {col}")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel(acc_label(split))

    fig.suptitle(
        f"{split_label(split)}: {acc_label(split)} across the three "
        f"frequency axes (n={len(df)})"
    )
    fig.tight_layout()
    return _save(fig, split, f"acc_vs_freq_3panel_{split}.png", tight_bbox=True)


# ---------------------------------------------------------------------------
# H2 — 2-D accuracy heatmaps.
# ---------------------------------------------------------------------------
HEATMAP_MIN_COUNT = 5


def _heatmap_grid(xf: np.ndarray, yf: np.ndarray, correct: np.ndarray, xb, yb):
    """Mean accuracy per (x,y) cell; cells with < HEATMAP_MIN_COUNT items are NaN."""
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
            if n >= HEATMAP_MIN_COUNT:
                acc[j, i] = correct[sel].mean()
    return acc, cnt


def _heatmap_panel(ax, xf, yf, correct, xlabel, ylabel, n_bins=6):
    xb = log_bins(xf, n=n_bins)
    yb = log_bins(yf, n=n_bins)
    acc, cnt = _heatmap_grid(xf, yf, correct, xb, yb)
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
            if cnt[j, i] >= HEATMAP_MIN_COUNT:
                ax.text(xc[i], yc[j], f"{acc[j, i]:.2f}\nn={cnt[j, i]}",
                        ha="center", va="center", fontsize=7,
                        color="white" if acc[j, i] < 0.5 else "black")
    return im


def plot_acc_heatmap(split: str) -> Path:
    """Isolate the f_answer effect at fixed other-hop frequency, binning accuracy over
    f_bridge x f_answer (left) and f_head x f_answer (right).
    """
    df = load_merged(split)
    correct = df.correct_full.to_numpy(bool)
    fa = df.f_answer.to_numpy(float)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    im = _heatmap_panel(axes[0], df.f_bridge.to_numpy(float), fa, correct,
                        "f_bridge (log scale)", "f_answer (log scale)")
    _heatmap_panel(axes[1], df.f_head.to_numpy(float), fa, correct,
                   "f_head (log scale)", "f_answer (log scale)")
    axes[0].set_title(f"{acc_label(split)} over f_bridge × f_answer")
    axes[1].set_title(f"{acc_label(split)} over f_head × f_answer")

    cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cbar.set_label(acc_label(split))
    fig.suptitle(
        f"{split_label(split)}: f_answer effect on accuracy at fixed "
        f"other-hop frequency (n={len(df)}, cells with n<{HEATMAP_MIN_COUNT} blank)"
    )
    return _save(fig, split, f"acc_heatmap_{split}.png", tight_bbox=True)


# ---------------------------------------------------------------------------
# The rareness axis itself — pageview distribution per role.
# ---------------------------------------------------------------------------
_PV_COLS = ["pv_head", "pv_bridge", "pv_answer"]
_PV_ROLE = {
    "pv_head": "head (work)",
    "pv_bridge": "bridge (author)",
    "pv_answer": "answer (birthplace)",
}


def plot_freq_hist(split: str, cols: int = 4) -> Path:
    """Log-x pageview histograms, one small multiple per chain node plus the `pv_geomean` axis the
    study actually regresses on, wrapped into a grid rather than one very wide strip.
    """
    from comptail.freq.pvtable import geomean_freq

    df = pd.read_csv(freq_table_path(split))
    axes_cols = node_axes(df) or _PV_COLS
    names = chain_shape(split)[1]
    roles = dict(zip(axes_cols, names, strict=False)) if node_axes(df) else _PV_ROLE
    panels = [*axes_cols, "pv_geomean"]
    df = df.assign(pv_geomean=geomean_freq(df))

    # Every node panel shares one x-range, which is the whole point of a small multiple: the shift
    # from a long-tail head to a hub terminal is the thing to see.
    node_vals = df[axes_cols].to_numpy(dtype=float)
    nz = node_vals[node_vals > 0]
    span = (max(nz.min(), 1.0), nz.max())
    n_rows = -(-len(panels) // cols)
    fig, grid = plt.subplots(n_rows, cols, figsize=(3.6 * cols, 3.1 * n_rows),
                             sharex=False, sharey=False)
    flat = list(np.atleast_1d(grid).ravel())

    for ax, col in zip(flat, panels, strict=False):
        vals = df[col].to_numpy(dtype=float)
        nonzero = vals[vals > 0]
        n_zero = int((vals == 0).sum())
        # `pv_geomean` is a different quantity from a raw node count, so it gets its own hue and
        # its own range rather than borrowing the shared one.
        composite = col == "pv_geomean"
        lo, hi = (max(nonzero.min(), 1.0), nonzero.max()) if composite else span
        bins = np.logspace(np.log10(lo), np.log10(hi), 33)
        ax.hist(nonzero, bins=bins, color=COL_LONGTAIL if composite else COL_HEAD,
                edgecolor="white", linewidth=0.4)
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        median = float(np.median(nonzero)) if nonzero.size else 0.0
        ax.axvline(median, color="#333333", ls="--", lw=1.1, zorder=3)
        title = "chain geometric mean" if composite else roles.get(col, col)
        # The median rides in the title rather than beside its own rule, which on a 33-bin panel
        # lands the text on top of the bars it is meant to annotate.
        # A zero is "the article postdates the pageview window", which is a stratum of its own and
        # never ordinary tail, so the count is on the face of the panel rather than in a caption.
        zeros = f"{n_zero:,} zero-pageview" if n_zero else "no zeros"
        ax.set_title(f"{title}\nmedian {median:,.0f}  ·  {zeros}", fontsize=9)
        ax.tick_params(labelsize=7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color="#E6E6E6", lw=0.6)
        ax.set_axisbelow(True)

    for ax in flat[len(panels):]:
        ax.set_visible(False)
    for ax in flat[:len(panels)]:
        ax.set_xlabel("pageviews 2022-24 (log)", fontsize=7.5)
    for r in range(n_rows):
        flat[r * cols].set_ylabel("items", fontsize=8)

    fig.suptitle(
        f"{split_label(split)} — pageviews per chain node (n={len(df):,} items)", fontsize=11
    )
    fig.tight_layout()
    return _save(fig, split, f"freq_hist_{split}.png")


def plot_freq_hist_compare(split: str) -> Path:
    """Side-by-side log-histograms of each measurable node's *pageviews*, with the factorial's
    quartile cuts drawn where the design splits tail from dense.
    """
    from comptail.analysis.stratification import DENSE_Q, TAIL_Q, quantile_bounds

    raw = pd.read_csv(freq_table_path(split))
    df = add_canonical_axes(raw)
    # A parallel table splits by leg and an N-hop one by node, so plot whichever the design uses
    # rather than the 2-hop mirror.
    shaped = leg_axes(raw) or node_axes(raw)
    cols = shaped or _PV_COLS
    roles = dict(zip(cols, chain_shape(split)[1], strict=False)) if shaped else _PV_ROLE
    colors = [HOP_COLORS[i % len(HOP_COLORS)] for i in range(len(cols))]
    if cols == _PV_COLS:
        colors = [COL_HEAD, COL_BRIDGE, COL_ANSWER]

    fig, axes = plt.subplots(1, len(cols), figsize=(5 * len(cols), 5), sharey=True)

    for ax, col, color in zip(axes, cols, colors, strict=True):
        vals = df[col].to_numpy()
        nonzero = vals[vals > 0]
        n_zero = int((vals == 0).sum())
        median = float(np.median(nonzero))
        # Cuts come from the WHOLE axis, zeros included, since that is what the design splits on.
        lo, hi = quantile_bounds(vals.astype(float))

        bins = np.logspace(0, np.log10(nonzero.max()), 40)
        ax.hist(nonzero, bins=bins, color=color, edgecolor="white", linewidth=0.3)
        ax.set_xscale("log")
        # Left of the first cut is the tail level, right of the second is dense; they coincide
        # unless a design deliberately discards what lies between them.
        if hi > lo:
            ax.axvspan(max(lo, 1), hi, color="#EDEDED", zorder=0)
        cuts = {f"p{TAIL_Q * 100:.0f} = {lo:,.0f}": lo} | (
            {f"p{DENSE_Q * 100:.0f} = {hi:,.0f}": hi} if hi > lo else {}
        )
        for name, cut in cuts.items():
            ax.axvline(max(cut, 1), color=COL_LONGTAIL, ls="--", lw=1.2, zorder=3)
            ax.text(max(cut, 1), 0.02, f" {name} ", rotation=90, va="bottom", ha="right",
                    fontsize=7.5, color=COL_LONGTAIL, transform=ax.get_xaxis_transform())
        ax.set_xlabel(f"{roles.get(col, col)} — Wikipedia pageviews 2022–24 (log)")
        if ax is axes[0]:
            ax.set_ylabel("count of items")
        ax.set_title(f"{roles.get(col, col)}\n(median={median:,.0f}, {n_zero} zero excluded)")

    fig.suptitle(
        f"{split_label(split)}: pageviews per chain node (n={len(df)}); "
        f"dashed = the factorial's tail/dense cut at p{TAIL_Q * 100:.0f}"
    )
    fig.tight_layout()
    return _save(fig, split, f"freq_hist_compare_{split}.png")


def plot_cell_occupancy(split: str) -> Path:
    """How many pool items land in each factorial cell, against the balanced design the smallest
    cell allows and the floor below which `stratify` refuses to write one.
    """
    from comptail.analysis.stratification import (
        MIN_CELL,
        all_scenarios,
        assign_scenarios,
        axes_for,
        in_design,
        scenario_counts,
    )

    pool = pd.read_csv(freq_table_path(split))
    axes = axes_for(pool)
    tagged = assign_scenarios(pool, axes=axes)
    design = tagged[in_design(tagged)]
    counts = scenario_counts(design, axes)
    codes = all_scenarios(axes)
    per_cell = min(counts.values())
    slots = factorial_slots(split, codes[0])

    fig, ax = plt.subplots(figsize=(9, 5.2))
    heights = [counts[c] for c in codes]
    colors = [NTAIL_COLORS[c.count("t")] for c in codes]
    ax.bar(range(len(codes)), heights, width=0.66, color=colors, zorder=2)
    for i, h in enumerate(heights):
        ax.text(i, h, f"{h:,}", ha="center", va="bottom", fontsize=8.5)

    ax.axhline(per_cell, color="#333333", ls="--", lw=1.2, zorder=3,
               label=f"balanced design = {per_cell}/cell ({per_cell * len(codes):,} items)")
    # Below the floor the pool cannot carry a factorial at all, whatever the cell counts look like.
    ax.axhline(MIN_CELL, color=COL_LONGTAIL, ls=":", lw=1.4, zorder=3,
               label=f"--min-cell floor = {MIN_CELL}")

    ax.set_xticks(range(len(codes)))
    ax.set_xticklabels(codes, fontweight="bold")
    ax.set_xlabel(_scenario_key(slots, sep="\n"), fontsize=8.5)
    ax.set_ylabel("pool items in the cell")
    # Keep the floor on the canvas even when no cell reaches it, since that is the whole verdict.
    ax.set_ylim(0, max(max(heights) * 1.16, MIN_CELL * 1.12))
    ax.set_title(
        f"{split_label(split)} — factorial cell occupancy\n"
        f"pool n={len(pool):,};  {len(design):,} ({len(design) / len(pool):.1%}) take a level on "
        f"all {len(axes)} axes"
    )
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", fontsize=9)
    fig.tight_layout()
    out = _save(fig, split, f"cell_occupancy_{split}.png")
    print("  " + "  ".join(f"{c}={counts[c]}" for c in codes))
    return out


# ---------------------------------------------------------------------------
# H3 — the reasoning-effort ladder.
# ---------------------------------------------------------------------------
def _budget_axis_label(backend: str, vllm_label: str = "thinking-token budget") -> str:
    """What the effort rungs actually spend, per backend, with `vllm_label` preserving each ladder
    figure's wording.
    """
    return "gateway budget" if backend == "openai" else vllm_label


def _effort_shades(backend: str) -> dict[str, tuple]:
    """Sequential palette over the full ladder — light = least thinking, dark = most — so a partial
    sweep keeps consistent colors.
    """
    order = effort_order(backend)
    cmap = plt.get_cmap("viridis")
    shades = np.linspace(0.12, 0.88, len(order))
    return {e: cmap(v) for e, v in zip(order, shades, strict=True)}


def plot_acc_vs_reasoning_bar(
    split: str, model: str, efforts: list[str], backend: str = "vllm", *,
    condition: str = CLOSED_BOOK,
) -> Path:
    """Mean composed-question accuracy at each effort level, as a bar chart with Wilson 95% CIs."""
    rates, los, his, ns = [], [], [], []
    for effort in efforts:
        results = load_results(run_results_path(split, model, effort, condition=condition))
        n = len(results)
        k = sum(r.correct_full for r in results)
        p, lo, hi = wilson(k, n)
        rates.append(p)
        los.append(lo)
        his.append(hi)
        ns.append(n)

    x = range(len(efforts))
    yerr_bar = [
        [r - lo for r, lo in zip(rates, los, strict=True)],
        [hi - r for r, hi in zip(rates, his, strict=True)],
    ]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x, rates, width=0.62, color=COL_ANSWER, zorder=2)
    ax.errorbar(
        x, rates, yerr=yerr_bar, fmt="none", ecolor="#333333", elinewidth=1.3,
        capsize=4, zorder=3,
    )
    for xi, r, hi in zip(x, rates, his, strict=True):
        ax.text(xi, hi + 0.015, f"{r:.2f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(list(x))
    ax.set_xticklabels(efforts)
    ax.set_xlabel(f"reasoning effort  ({_budget_axis_label(backend)} →)")
    ax.set_ylabel(acc_label(split))
    ax.set_ylim(0, min(1.0, max(his) + 0.12))
    ax.set_title(
        f"{model} — {acc_label(split)} vs reasoning effort{_condition_label(condition)}\n"
        f"{split_label(split)}  (n={ns[0]})"
    )
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    out = _save(
        fig, split, f"acc_vs_reasoning_{_figure_tag(condition)}{split}__{model_tag(model)}.png",
        model=model, condition=condition,
    )
    print("  " + "  ".join(
        f"{e}={r:.3f}(n={n})" for e, r, n in zip(efforts, rates, ns, strict=True)
    ))
    return out


def plot_acc_vs_popularity_by_reasoning(
    split: str, model: str, efforts: list[str], backend: str = "vllm", *,
    condition: str = CLOSED_BOOK,
) -> Path:
    """Composed-question accuracy vs answer popularity, one line per effort level."""
    freq = add_canonical_axes(pd.read_csv(freq_table_path(split)))
    pop_col = "pv_answer" if "pv_answer" in freq.columns else "f_answer"
    freq = freq[["item_id", pop_col]]

    # Shared bins over the full range so the curves are comparable bin-for-bin.
    bins = log_bins(freq[pop_col].to_numpy(float), n=8)
    colors = _effort_shades(backend)

    fig, ax = plt.subplots(figsize=(10, 6))
    n_items = None
    for effort in efforts:
        path = run_results_path(split, model, effort, condition=condition)
        res = pd.read_json(path, lines=True)
        m = freq.merge(res[["item_id", "correct_full"]], on="item_id", how="inner")
        n_items = len(m)
        pop = m[pop_col].to_numpy(float)
        correct = m.correct_full.to_numpy(bool)
        cx, rate, lo, hi, n = binned_rate(pop, correct, bins)
        # Drop sparse bins, whose full-height CIs would swamp the real trend.
        keep = n >= 10
        cx, rate, lo, hi = cx[keep], rate[keep], lo[keep], hi[keep]
        ax.errorbar(
            cx, rate, yerr=yerr(rate, lo, hi), color=colors[effort], marker="o",
            markersize=4, linestyle="-", linewidth=1.6, capsize=2,
            elinewidth=0.9, label=effort,
        )

    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("answer Wikipedia pageviews (log scale)")
    ax.set_ylabel(acc_label(split))
    ax.set_title(
        f"{model} — {acc_label(split)} vs answer popularity, by reasoning effort"
        f"{_condition_label(condition)}\n"
        f"{split_label(split)}  (n={n_items})"
    )
    ax.grid(True, which="major", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="reasoning effort", frameon=False)
    fig.tight_layout()
    return _save(
        fig, split,
        f"acc_vs_popularity_reasoning_{_figure_tag(condition)}{split}"
        f"__{model_tag(model)}.png",
        model=model, condition=condition,
    )


# Dashes cycle per model so several ladders can share one geometric-mean axis.
_MODEL_STYLES = ["-", "--", ":", "-."]


def geomean_axis(split: str) -> tuple[pd.DataFrame, list[str]]:
    """A pool's `pv_geomean` axis beside its item ids, plus the node columns it averages over."""
    freq = pd.read_csv(freq_table_path(split))
    return freq[["item_id"]].assign(pv_geomean=geomean_freq(freq)), path_axes(freq)


def _geomean_curve(
    freq: pd.DataFrame, split: str, model: str, effort: str, bins: np.ndarray, *,
    condition: str, min_bin: int,
):
    """One binned accuracy curve over `pv_geomean`, as (centers, rate, lo, hi, items joined)."""
    path = run_results_path(split, model, effort, condition=condition)
    res = pd.read_json(path, lines=True)
    m = freq.merge(res[["item_id", "correct_full"]], on="item_id", how="inner")
    cx, rate, lo, hi, n = binned_rate(
        m.pv_geomean.to_numpy(float), m.correct_full.to_numpy(bool), bins
    )
    # Drop sparse bins, whose full-height CIs would swamp the real trend.
    keep = n >= min_bin
    return cx[keep], rate[keep], lo[keep], hi[keep], len(m)


def plot_acc_vs_geomean_by_reasoning(
    split: str, models: Sequence[str], efforts_by_model: dict[str, list[str]],
    backend: str = "vllm", *, condition: str = CLOSED_BOOK, min_bin: int = 10,
) -> Path:
    """Composed-question accuracy vs the geometric mean of the chain's node pageviews, one line per
    (model, effort level).
    """
    freq, axes = geomean_axis(split)

    # Shared decade bins over the whole pool so every curve is comparable bin-for-bin.
    bins = decade_bins(freq.pv_geomean.to_numpy(float))
    colors = _effort_shades(backend)

    fig, ax = plt.subplots(figsize=(10, 6))
    counts: list[int] = []
    plotted_cx: list[np.ndarray] = []
    for m_i, model in enumerate(models):
        style = _MODEL_STYLES[m_i % len(_MODEL_STYLES)]
        for effort in efforts_by_model[model]:
            cx, rate, lo, hi, n_items = _geomean_curve(
                freq, split, model, effort, bins, condition=condition, min_bin=min_bin
            )
            counts.append(n_items)
            plotted_cx.append(cx)
            ax.errorbar(
                cx, rate, yerr=yerr(rate, lo, hi), color=colors[effort], marker="o",
                markersize=4, linestyle=style, linewidth=1.6, capsize=2, elinewidth=0.9,
                label=effort if len(models) == 1 else f"{model_tag(model)} · {effort}",
            )

    _set_decade_xticks(ax, bins)
    _fit_decade_xlim(ax, plotted_cx)
    ax.set_ylim(0, 1)
    ax.set_xlabel(
        f"geometric mean pageviews over the {len(axes)} chain nodes (log scale, one bin per decade)"
    )
    ax.set_ylabel(acc_label(split))
    title_model = models[0] if len(models) == 1 else f"{len(models)} models"
    ax.set_title(
        f"{title_model} — {acc_label(split)} vs chain-mean popularity, by reasoning effort"
        f"{_condition_label(condition)}\n"
        f"{split_label(split)}  (n={min(counts)}-{max(counts)})"
    )
    ax.grid(True, which="major", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        title=f"reasoning effort ({_budget_axis_label(backend)} →)", frameon=False,
        ncol=1 if len(models) == 1 else 2,
    )
    fig.tight_layout()
    tag = models_tag(models)
    return _save(
        fig, split, f"acc_vs_geomean_reasoning_{_figure_tag(condition)}{split}__{tag}.png",
        model=models, condition=condition,
    )


def grouped_measures(split: str, n_hops: int) -> list[tuple[str, str, str]]:
    """One `(key, label, color)` per single-hop control plus the composition, so an N-hop chain
    shows every hop rather than the 2-hop projection.
    """
    measures = [
        (f"hop{i}", f"acc_{_HOP_LETTERS[i].lower()}  (hop {_HOP_LETTERS[i]})",
         HOP_COLORS[i % len(HOP_COLORS)])
        for i in range(n_hops)
    ]
    return [*measures, ("full", acc_label(split), COL_ANSWER)]


def _measure_value(result, key: str) -> bool:
    """One measure off an `ItemResult`, where `hop{i}` indexes the per-hop account."""
    return result.correct_full if key == "full" else result.correct_hops[int(key[3:])]


def plot_grouped_acc_reasoning(
    split: str, model: str, efforts: list[str], backend: str = "vllm", *,
    condition: str = CLOSED_BOOK,
) -> Path:
    """Grouped bars of every single-hop accuracy and the composed one across the reasoning ladder,
    each with a Wilson 95% CI.
    """
    per_effort = [
        load_results(run_results_path(split, model, effort, condition=condition))
        for effort in efforts
    ]
    measures = grouped_measures(split, len(per_effort[0][0].correct_hops))
    # rates[key][effort_idx] -> (p, lo, hi); n is shared per effort.
    rates: dict[str, list[tuple[float, float, float]]] = {k: [] for k, _, _ in measures}
    ns: list[int] = []
    for results in per_effort:
        ns.append(len(results))
        for key, _, _ in measures:
            k = sum(_measure_value(r, key) for r in results)
            rates[key].append(wilson(k, len(results)))

    x = np.arange(len(efforts))
    width = 0.78 / len(measures)

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (key, label, color) in enumerate(measures):
        vals = rates[key]
        ps = [p for p, _, _ in vals]
        los = [lo for _, lo, _ in vals]
        his = [hi for _, _, hi in vals]
        offset = (i - (len(measures) - 1) / 2) * width  # center the group on its tick
        bars_x = x + offset
        ax.bar(bars_x, ps, width=width, color=color, label=label, zorder=2)
        ax.errorbar(
            bars_x, ps,
            yerr=[
                [p - lo for p, lo in zip(ps, los, strict=True)],
                [hi - p for p, hi in zip(ps, his, strict=True)],
            ],
            fmt="none", ecolor="#333333", elinewidth=1.1, capsize=3, zorder=3,
        )
        for xi, p, hi in zip(bars_x, ps, his, strict=True):
            ax.text(xi, hi + 0.012, f"{p:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(efforts)
    ax.set_xlabel(f"reasoning effort  ({_budget_axis_label(backend, 'thinking budget')} →)")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_title(
        f"{model} — single-hop vs {acc_label(split)} across the reasoning ladder"
        f"{_condition_label(condition)}\n"
        f"{split_label(split)}  (n={ns[0]})"
    )
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=len(measures), loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()

    out = _save(
        fig, split,
        f"grouped_acc_reasoning_{_figure_tag(condition)}{split}__{model_tag(model)}.png",
        model=model, condition=condition, tight_bbox=True,
    )
    for idx, (e, n) in enumerate(zip(efforts, ns, strict=True)):
        row = "  ".join(
            f"{lbl.split()[0]}={rates[key][idx][0]:.3f}" for key, lbl, _ in measures
        )
        print(f"  {e:<8} n={n}  {row}")
    return out


def plot_token_hist(
    tokens_by_effort: dict[str, list[int]],
    budgets: dict[str, int],
    split: str,
    model: str,
    which: str = FULL_HOP,
    condition: str = CLOSED_BOOK,
) -> Path | None:
    """Histogram of generated-token counts per effort with each level's budget marked, or None when
    there are no tokens.
    """
    colors = _effort_shades("vllm")  # both ladders share their rung names
    all_tok = [t for toks in tokens_by_effort.values() for t in toks]
    if not all_tok:
        print("no traces to plot")
        return None
    bins = np.logspace(np.log10(1), np.log10(max(all_tok) * 1.05), 40).tolist()

    fig, ax = plt.subplots(figsize=(10, 6))
    for effort, toks in tokens_by_effort.items():
        if not toks:
            continue
        ax.hist(
            toks, bins=bins, histtype="step", linewidth=1.8, color=colors[effort], label=effort,
        )
        # Where the cap sits relative to what the model actually used.
        ax.axvline(budgets[effort], color=colors[effort], linestyle=":", linewidth=1.2, alpha=0.7)

    ax.set_xscale("log")
    # The budget charges for trace tokens only, so plotting the total would miss the cap it marks.
    ax.set_xlabel(
        f"thinking tokens on the {composed_answer_label(split)}  "
        "(dotted line = effort budget)"
    )
    ax.set_ylabel("number of items")
    ax.set_title(
        f"{model} — how much thinking is actually spent per effort level\n"
        f"{split_label(split)}  (hop: {which})"
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="reasoning effort", frameon=False)
    fig.tight_layout()
    # Tag the filename with the model so a sweep on another model doesn't overwrite it.
    return _save(
        fig, split, f"trace_tokens_{_figure_tag(condition)}{split}__{model_tag(model)}.png",
        model=model, condition=condition,
    )


# ---------------------------------------------------------------------------
# H2 — the 2^k factorial: dense/tail crossed over the chain's measurable nodes, where the
# `scenario` code's cells are k binary axes rather than 2^k unordered categories.
# ---------------------------------------------------------------------------
SLOTS = TWOHOP_SLOTS


def factorial_slots(split: str, code: str) -> tuple[str, ...]:
    """The scenario code's slot names, falling back to positional ones if the chain disagrees on how
    many nodes the stratification measured.
    """
    slots = chain_shape(split)[1]
    return slots if len(slots) == len(code) else tuple(f"slot{i}" for i in range(len(code)))


def _scenario_key(slots: Sequence[str], sep: str = "   ") -> str:
    """The footnote spelling out which slot each letter of a scenario code is."""
    return (
        "scenario code = " + "·".join(slots) + sep
        + "(t = bottom pageview quartile of that axis, d = the remaining three quarters)"
    )


def scenario_flags(scenario: pd.Series, slots: Sequence[str] = SLOTS) -> pd.DataFrame:
    """Split the `scenario` code into one bool column per slot (True = long-tail)."""
    return pd.DataFrame(
        {slot: scenario.str[i].eq("t") for i, slot in enumerate(slots)},
        index=scenario.index,
    )


def load_factorial(
    split: str, model: str, efforts: list[str], *, condition: str = CLOSED_BOOK
) -> pd.DataFrame:
    """Tidy frame over the whole sweep — one row per (item, effort), carrying `scenario`, the slot
    flags, and correctness.
    """
    freq = pd.read_csv(freq_table_path(split))[["item_id", "scenario"]]
    frames = []
    for effort in efforts:
        res = pd.read_json(
            run_results_path(split, model, effort, condition=condition), lines=True
        )
        # `correct_hops` rides along so a per-hop panel reads every hop, not a 2-hop projection.
        res = res[["item_id", "correct_full", "correct_hops", "correct_prefixes"]].copy()
        res["effort"] = effort
        frames.append(res)
    df = pd.concat(frames, ignore_index=True).merge(freq, on="item_id", how="inner")
    if df.empty:
        raise ValueError(f"no overlap between {freq_table_path(split).name} and the results")
    return df.join(scenario_flags(df.scenario, factorial_slots(split, df.scenario.iloc[0])))


# The long-tail count orders the eight scenarios almost perfectly, so it — not "which
# slot" — is the encoding that makes a single panel readable.
_LEVEL_WORD = {False: "dense", True: "long-tail"}

# Sequential one-hue ramp over the tail count (0..3), light = all-dense, dark = all-rare,
# compressed away from white so every step clears 3:1 contrast.
NTAIL_COLORS = ["#4C9BD1", "#1F6FB2", "#134E86", "#0A2A54"]


def _declutter(values: list[float], min_gap: float) -> list[float]:
    """Nudge end-of-line label positions apart, preserving their vertical order, so tied scenarios
    don't stack.
    """
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = list(values)
    for prev, cur in zip(order, order[1:], strict=False):
        if out[cur] - out[prev] < min_gap:
            out[cur] = out[prev] + min_gap
    return out


def plot_factorial_grid(
    split: str, model: str, efforts: list[str], backend: str = "vllm",
    *, condition: str = CLOSED_BOOK,
) -> Path:
    """Fig 1 — every scenario across the effort ladder in one panel, colored by how many of the
    chain's slots are rare.
    """
    df = load_factorial(split, model, efforts, condition=condition)
    slots = factorial_slots(split, df.scenario.iloc[0])
    df = df.assign(ntail=df[list(slots)].sum(axis=1))
    x = np.arange(len(efforts))

    fig, ax = plt.subplots(figsize=(9, 6.5))
    ends: list[tuple[float, str, str]] = []
    for scenario, sub in df.groupby("scenario"):
        ntail = int(sub.ntail.iloc[0])
        rate, err = [], []
        for effort in efforts:
            cell = sub[sub.effort == effort]
            p, lo, hi = wilson(int(cell.correct_full.sum()), len(cell))
            rate.append(p)
            err.append((p - lo, hi - p))
        y = np.array(rate, dtype=float)
        color = NTAIL_COLORS[ntail]
        ax.errorbar(
            x, y, yerr=np.clip(np.array(err).T, 0, None), color=color, marker="o",
            markersize=5, linewidth=2, markeredgecolor="white", markeredgewidth=0.8,
            elinewidth=0.8, capsize=2, zorder=2 + ntail,
        )
        ends.append((y[-1], scenario, color))

    # Direct-label every line at its right end; the tail count is the legend.
    ends.sort()
    positions = _declutter([e[0] for e in ends], min_gap=0.022)
    for pos, (_, scenario, color) in zip(positions, ends, strict=True):
        ax.annotate(
            scenario, (x[-1], pos), textcoords="offset points", xytext=(8, 0),
            va="center", fontsize=9, color=color, fontweight="bold",
        )

    # The high-prior-guessing story below is a closed-book reading of a stratified ANSWER slot, so
    # skip it on a chain whose last stratified node is a bridge rather than the answer.
    mark_none = (condition == CLOSED_BOOK and efforts[0] == "none"
                 and answer_is_measurable(split))
    if mark_none:
        ax.axvspan(-0.35, 0.35, color="#F0F0F0", zorder=0)

    handles = [
        plt.Line2D([], [], color=NTAIL_COLORS[k], linewidth=2.5, marker="o",
                   markersize=5, label=f"{k} rare slot{'' if k == 1 else 's'}")
        for k in range(len(slots) + 1)
    ]
    ax.legend(handles=handles, frameon=False, loc="upper left",
              title="entities in the long tail")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{e}*" if mark_none and e == efforts[0] else e for e in efforts])
    ax.set_xlim(-0.45, len(efforts) - 0.55)
    ax.set_ylim(0, None)
    ax.set_xlabel(f"reasoning effort  ({_budget_axis_label(backend)} \u2192)")
    ax.set_ylabel(acc_label(split))
    # Report the smallest cell rather than the mean, so a part-written rung can't inflate it.
    n_cell = int(df.groupby(["effort", "scenario"]).size().min())
    ax.set_title(
        f"{model} \u2014 {acc_label(split)} over the dense/long-tail factorial"
        f"{_condition_label(condition)}\n"
        f"{split_label(split)}  (n\u2265{n_cell} per cell)"
    )
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=(0, 0.07 if mark_none else 0.04, 1, 1))
    fig.text(
        0.01, 0.045 if mark_none else 0.012,
        _scenario_key(slots),
        fontsize=7.5, color="#444444",
    )
    if mark_none:
        fig.text(
            0.01, 0.012,
            "* with no reasoning the model guesses high-prior answers, which pays off "
            "only when the answer is dense \u2014 the one rung where the ordering breaks.",
            fontsize=8, color="#666666",
        )
    return _save(
        fig, split, f"factorial_grid_{_figure_tag(condition)}{split}__{model_tag(model)}.png",
        model=model, condition=condition,
    )


def _logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


def plot_factorial_main_effects(
    split: str, model: str, efforts: list[str], backend: str = "vllm",
    *, condition: str = CLOSED_BOOK,
) -> Path:
    """Fig 2 — the factorial collapsed to the per-effort log-odds cost of making each slot long-
    tail, marginalised over the others.
    """
    df = load_factorial(split, model, efforts, condition=condition)
    slots = factorial_slots(split, df.scenario.iloc[0])
    x = np.arange(len(efforts))

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for pos, slot in enumerate(slots):
        effect, err = [], []
        for effort in efforts:
            cell = df[df.effort == effort]
            dense, tail = cell[~cell[slot]], cell[cell[slot]]
            kd, nd = int(dense.correct_full.sum()), len(dense)
            kt, nt = int(tail.correct_full.sum()), len(tail)
            effect.append(_logit(kd / nd) - _logit(kt / nt))
            # Delta-method SE of a log-odds difference.
            err.append(
                1.96 * np.sqrt(1 / kd + 1 / (nd - kd) + 1 / kt + 1 / (nt - kt))
            )
        y = np.array(effect, dtype=float)
        half = np.array(err, dtype=float)
        color = SLOT_COLORS[pos % len(SLOT_COLORS)]
        ax.fill_between(x, y - half, y + half, color=color, alpha=0.15,
                        linewidth=0, zorder=1)
        ax.plot(x, y, color=color, marker=SLOT_MARKERS[pos % len(SLOT_MARKERS)], markersize=7,
                linewidth=2, markeredgecolor="white", markeredgewidth=1.0,
                label=f"{slot} rare", zorder=2)
        ax.annotate(slot, (x[-1], y[-1]), textcoords="offset points",
                    xytext=(7, 0), va="center", fontsize=9, color=color)

    ax.axhline(0, color="#999999", linewidth=1, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(efforts)
    ax.set_xlabel(f"reasoning effort  ({_budget_axis_label(backend)} →)")
    ax.set_ylabel("log-odds cost of a long-tail slot\n(higher = rareness hurts more)")
    ax.set_xlim(-0.2, len(efforts) - 0.55)
    n_hops = chain_shape(split)[0]
    ax.set_title(
        f"{model} — which slot's rareness drives {n_hops}-hop failure?"
        f"{_condition_label(condition)}\n"
        f"{split_label(split)}  (main effects, 2^{len(slots)} factorial)"
    )
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    return _save(
        fig, split,
        f"factorial_main_effects_{_figure_tag(condition)}{split}__{model_tag(model)}.png",
        model=model, condition=condition,
    )


# ---------------------------------------------------------------------------
# H3 — the two retrieval conditions side by side on the nested dense->tail ladder.
# ---------------------------------------------------------------------------

# The nested ladder, where each step makes one more slot rare, so the ramp index is the tail count.
COMPARE_SCENARIOS = ("ddd", "ddt", "dtt", "ttt")


def compare_scenarios(split: str) -> tuple[str, ...]:
    """The nested dense->tail ladder at this pool's slot count, since a parallel or 4-node pool
    has more or fewer slots than the three the 2-hop ladder assumed.
    """
    n = len(chain_shape(split)[1])
    if not n:
        return COMPARE_SCENARIOS
    return tuple("d" * (n - k) + "t" * k for k in range(n + 1))

# Closed-book takes a red ordinal ramp stepped to the same OKLCH lightness and chroma as the blue
# one, so hue alone carries the condition; see "Conventions & gotchas" for how these were derived.
CLOSED_RAMP = ["#DB6D68", "#B63A38", "#882222", "#54080F"]
OPEN_RAMP = NTAIL_COLORS
CONDITION_RAMP = {CLOSED_BOOK: CLOSED_RAMP, OPEN_BOOK: OPEN_RAMP}

CONDITION_TITLE = {CLOSED_BOOK: "closed-book", OPEN_BOOK: "open-book (+ web search)"}


def load_condition_pair(split: str, model: str, efforts: list[str]) -> pd.DataFrame:
    """Both retrieval ladders in one frame, restricted to the nested dense->tail scenarios."""
    frames = [
        load_factorial(split, model, efforts, condition=cond).assign(condition=cond)
        for cond in (CLOSED_BOOK, OPEN_BOOK)
    ]
    df = pd.concat(frames, ignore_index=True)
    return df[df.scenario.isin(compare_scenarios(split))].copy()


def _ramp_step(n_tail: int, n_slots: int, ramp: list[str]) -> str:
    """A ladder step's colour, spread over the four validated ones so a pool of any width uses
    both ends — exact for the three-slot ladder the ramps were solved against.
    """
    if n_slots <= 0:
        return ramp[min(n_tail, len(ramp) - 1)]
    return ramp[round(n_tail * (len(ramp) - 1) / n_slots)]


def _errbars(spans: list[tuple[float, float]]) -> np.ndarray:
    """Asymmetric yerr array for `errorbar`, clipped so float noise can't make a negative arm."""
    return np.clip(np.array(spans, dtype=float).T, 0, None)


def plot_factorial_condition_compare(
    split: str, model: str, efforts: list[str], backend: str = "vllm",
) -> Path:
    """Fig 3 — the nested dense->tail ladder in both retrieval conditions on one axis."""
    df = load_condition_pair(split, model, efforts)
    x = np.arange(len(efforts))
    fig, ax_lvl = plt.subplots(figsize=(9, 6.5))

    def acc(condition: str, scenario: str, effort: str) -> tuple[int, int]:
        """Correct count and cell size for one (condition, scenario, effort)."""
        cell = df[
            (df.condition == condition) & (df.scenario == scenario) & (df.effort == effort)
        ]
        return int(cell.correct_full.sum()), len(cell)

    scenarios = compare_scenarios(split)
    n_slots = len(chain_shape(split)[1])
    ends: list[tuple[float, str, str]] = []
    for condition in (CLOSED_BOOK, OPEN_BOOK):
        ramp = CONDITION_RAMP[condition]
        for scenario in scenarios:
            rate, err = [], []
            for effort in efforts:
                k, n = acc(condition, scenario, effort)
                p, lo, hi = wilson(k, n)
                rate.append(p)
                err.append((p - lo, hi - p))
            y = np.array(rate, dtype=float)
            color = _ramp_step(scenario.count("t"), n_slots, ramp)
            ax_lvl.errorbar(
                x, y, yerr=_errbars(err), color=color, marker=CONDITION_MARKER[condition],
                markersize=5, linewidth=2, markeredgecolor="white", markeredgewidth=0.8,
                elinewidth=0.8, capsize=2, zorder=2 + scenario.count("t"),
            )
            ends.append((float(y[-1]), scenario, color))

    ends.sort()
    for pos, (_, scenario, color) in zip(
        _declutter([e[0] for e in ends], min_gap=0.021), ends, strict=True
    ):
        ax_lvl.annotate(
            scenario, (x[-1], pos), textcoords="offset points", xytext=(8, 0),
            va="center", fontsize=8.5, color=color, fontweight="bold",
        )

    # Two entries, not eight: hue is the condition, and the direct labels already name the
    # scenario, so an eight-entry legend would only collide with the lines it describes.
    ax_lvl.legend(
        handles=[
            plt.Line2D([], [], color=CONDITION_RAMP[cond][1], linewidth=2.5,
                       marker=CONDITION_MARKER[cond], markersize=5, label=CONDITION_TITLE[cond])
            for cond in (CLOSED_BOOK, OPEN_BOOK)
        ],
        frameon=False, loc="upper left", fontsize=9,
        title="condition  (darker = more rare slots)", title_fontsize=9,
    )
    ax_lvl.set_ylim(0, 1.06)
    ax_lvl.set_ylabel(acc_label(split))
    ax_lvl.set_xticks(x)
    ax_lvl.set_xticklabels(efforts)
    ax_lvl.set_xlim(-0.45, len(efforts) - 0.55)
    ax_lvl.set_xlabel(f"reasoning effort  ({_budget_axis_label(backend)} →)")
    ax_lvl.grid(axis="y", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax_lvl.spines[["top", "right"]].set_visible(False)

    n_cell = int(df.groupby(["condition", "effort", "scenario"]).size().min())
    ax_lvl.set_title(
        f"{model} — closed-book vs open-book over the nested dense/long-tail ladder\n"
        f"{split_label(split)}  (n≥{n_cell} per cell)"
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    # The scenario code names this chain's own slots, which past 2 hops are not head/bridge/answer.
    fig.text(
        0.01, 0.012,
        _scenario_key(factorial_slots(split, scenarios[0])),
        fontsize=7.5, color="#444444",
    )
    # No condition segment, since this figure reads both ladders and belongs to neither.
    return _save(
        fig, split, f"factorial_compare_conditions_{split}__{model_tag(model)}.png",
        model=model,
    )


def _condition_shades(condition: str, backend: str) -> dict[str, str]:
    """One shade per effort rung in the condition's own ramp, so hue carries the condition and
    lightness the rung.
    """
    order = effort_order(backend)
    shades = sample_ramp(CONDITION_GEOMEAN_RAMP[condition], len(order))
    return dict(zip(order, shades, strict=True))


def _count_range(counts: Sequence[int]) -> str:
    """A joined-item count as one number when every curve joined the same set, else a range."""
    return str(min(counts)) if min(counts) == max(counts) else f"{min(counts)}-{max(counts)}"


def plot_acc_vs_geomean_conditions(
    split: str, model: str, efforts: list[str], backend: str = "vllm", *, min_bin: int = 10,
) -> Path:
    """Composed-question accuracy vs chain-mean popularity in both retrieval conditions on one
    axis, with hue carrying the condition and lightness the effort rung.
    """
    freq, axes = geomean_axis(split)

    # Shared decade bins over the whole pool so both ladders are comparable bin-for-bin.
    bins = decade_bins(freq.pv_geomean.to_numpy(float))
    shades = {cond: _condition_shades(cond, backend) for cond in (CLOSED_BOOK, OPEN_BOOK)}

    fig, ax = plt.subplots(figsize=(10, 6))
    counts: list[int] = []
    plotted_cx: list[np.ndarray] = []
    for condition in (CLOSED_BOOK, OPEN_BOOK):
        for effort in efforts:
            cx, rate, lo, hi, n_items = _geomean_curve(
                freq, split, model, effort, bins, condition=condition, min_bin=min_bin
            )
            counts.append(n_items)
            plotted_cx.append(cx)
            ax.errorbar(
                cx, rate, yerr=yerr(rate, lo, hi), color=shades[condition][effort],
                marker=CONDITION_MARKER[condition], markersize=4, linewidth=1.6, capsize=2,
                elinewidth=0.9, markeredgecolor="white", markeredgewidth=0.5,
                zorder=2 + (condition == OPEN_BOOK),
            )

    _set_decade_xticks(ax, bins)
    _fit_decade_xlim(ax, plotted_cx)
    ax.set_ylim(0, 1)
    ax.set_xlabel(
        f"geometric mean pageviews over the {len(axes)} chain nodes (log scale, one bin per decade)"
    )
    ax.set_ylabel(acc_label(split))
    ax.set_title(
        f"{model} — {acc_label(split)} vs chain-mean popularity, closed-book vs open-book\n"
        f"{split_label(split)}  (n={_count_range(counts)} per ladder)"
    )
    ax.grid(True, which="major", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)

    # One legend per condition, each drawn in that condition's own ramp, so a swatch reads as
    # exactly the (condition, rung) pair it labels.
    for i, condition in enumerate((CLOSED_BOOK, OPEN_BOOK)):
        legend = ax.legend(
            handles=[
                plt.Line2D(
                    [], [], color=shades[condition][e], linewidth=2.5,
                    marker=CONDITION_MARKER[condition], markersize=4, label=e,
                )
                for e in efforts
            ],
            title=CONDITION_TITLE[condition], frameon=False, loc="upper left",
            bbox_to_anchor=(0.20 * i, 1.0), fontsize=9, title_fontsize=9,
        )
        ax.add_artist(legend)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    # The rungs are listed in ladder order, so name what that order spends.
    fig.text(
        0.01, 0.012, f"effort rungs in ladder order ({_budget_axis_label(backend)} →)",
        fontsize=7.5, color="#444444",
    )
    # No condition segment, since this figure reads both ladders and belongs to neither.
    return _save(
        fig, split, f"acc_vs_geomean_conditions_{split}__{model_tag(model)}.png", model=model
    )


def _hop_shades(splits: Sequence[str]) -> dict[str, tuple]:
    """One viridis shade per split, ordered by hop count so depth reads as lightness."""
    order = sorted(splits, key=lambda s: chain_shape(s)[0])
    cmap = plt.get_cmap("viridis")
    shades = np.linspace(0.12, 0.88, len(order))
    return {s: cmap(v) for s, v in zip(order, shades, strict=True)}


def plot_acc_vs_geomean_hops(
    splits: Sequence[str], model: str, effort: str | None, backend: str = "vllm", *,
    condition: str = CLOSED_BOOK, min_bin: int = 10,
) -> Path:
    """Composed-question accuracy vs each pool's own `pv_geomean`, one line per split, so the
    tail-accuracy trend can be read across hop depths on one shared (log-pageview) x-axis.
    """
    shades = _hop_shades(splits)
    fig, ax = plt.subplots(figsize=(10, 6))
    plotted_cx: list[np.ndarray] = []
    for split in sorted(splits, key=lambda s: chain_shape(s)[0]):
        freq, _ = geomean_axis(split)
        bins = decade_bins(freq.pv_geomean.to_numpy(float))
        cx, rate, lo, hi, n_items = _geomean_curve(
            freq, split, model, effort, bins, condition=condition, min_bin=min_bin
        )
        if len(cx) == 0:
            print(f"skip {split}: no bin clears min_bin={min_bin}")
            continue
        plotted_cx.append(cx)
        n = chain_shape(split)[0]
        ax.errorbar(
            cx, rate, yerr=yerr(rate, lo, hi), color=shades[split], marker="o", markersize=4,
            linewidth=1.6, capsize=2, elinewidth=0.9, markeredgecolor="white",
            markeredgewidth=0.5, label=f"{n}-hop  {split_label(split)}  (n={n_items})",
        )

    _set_decade_xticks(ax, decade_bins(np.concatenate(plotted_cx)))
    _fit_decade_xlim(ax, plotted_cx)
    ax.set_ylim(0, 1)
    ax.set_xlabel("geometric mean pageviews over the chain's own nodes (log scale)")
    ax.set_ylabel("composed-question accuracy")
    ax.set_title(
        f"{model} — accuracy vs chain-mean popularity across hop depths"
        f"{_condition_label(condition)}  (effort: {effort or 'default'})"
    )
    ax.grid(True, which="major", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="hop depth (viridis, light=shallow)", frameon=False, fontsize=8, title_fontsize=8)
    fig.tight_layout()

    out = FIGURES_DIR / "eval_runs" / "crosshop_popularity" / condition
    out.mkdir(parents=True, exist_ok=True)
    name = f"acc_vs_geomean_hops__{model_tag(model)}__{effort or 'default'}.png"
    fig.savefig(out / name, dpi=150)
    plt.close(fig)
    print(f"wrote {out / name}")
    return out / name


# ---------------------------------------------------------------------------
# The depth ladder — the same question truncated to its leading 1..N hops.
# ---------------------------------------------------------------------------
def plot_acc_vs_depth(
    split: str, model: str, efforts: list[str], backend: str = "vllm", *,
    condition: str = CLOSED_BOOK,
) -> Path:
    """Accuracy against truncation depth, with what adding each hop cost below it."""
    from comptail.analysis.depth import load_depth_ladder

    ladders = {}
    for effort in efforts:
        try:
            ladders[effort] = load_depth_ladder(
                split, model, effort, condition=condition
            )
        except FileNotFoundError as exc:
            print(f"skip {effort}: {exc}")
    if not ladders:
        raise SystemExit(f"no {condition} depth ladder for {split} / {model}")

    shades = _condition_shades(condition, backend)
    marker = CONDITION_MARKER[condition]
    n_hops = max(lad.n_hops for lad in ladders.values())
    x = np.arange(1, n_hops + 1)

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(9, 7.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )

    # --- top: accuracy at each truncation depth ------------------------------
    for effort, lad in ladders.items():
        rungs = range(1, lad.n_hops + 1)
        y = np.array(lad.acc, dtype=float)
        err = _errbars([(p - lo, hi - p) for p, (lo, hi) in
                        ((lad.at(d), lad.interval(d)) for d in rungs)])
        ax.errorbar(
            np.array(rungs), y, yerr=err, color=shades[effort], marker=marker, markersize=5,
            linewidth=2, markeredgecolor="white", markeredgewidth=0.8, elinewidth=0.8,
            capsize=2, label=f"effort={effort}",
        )
    # The full-independence baseline: every hop up to here known, composed for free.
    deepest = max(ladders.values(), key=lambda lad: lad.n_hops)
    if deepest.product:
        ax.plot(
            np.arange(1, len(deepest.product) + 1), deepest.product, color="0.55",
            linestyle=":", linewidth=1.4, marker="", label="∏acc_hop (independence)",
        )
    ax.set_ylabel("accuracy")
    ax.set_ylim(bottom=0)
    # The chain is spelled out on the x axis, so the title carries only the run it describes.
    ax.set_title(
        f"accuracy vs truncation depth — {CONDITION_TITLE[condition]}\n"
        f"{base_split(split)}  ·  {model}  ·  n={deepest.n[0]:,}"
    )
    ax.legend(fontsize=8)

    # --- bottom: what adding each hop cost -----------------------------------
    width = 0.8 / max(len(ladders), 1)
    for i, (effort, lad) in enumerate(ladders.items()):
        drawn = [(d, m) for d, m in enumerate(lad.marginal, start=1) if m is not None]
        offset = (i - (len(ladders) - 1) / 2) * width
        ax2.bar(
            np.array([d for d, _ in drawn], dtype=float) + offset,
            [m for _, m in drawn], width=width,
            color=shades[effort], edgecolor="white", linewidth=0.5, label=effort,
        )
    ax2.axhline(0, color="0.4", linewidth=0.8)
    ax2.set_ylabel("marginal penalty")
    ax2.set_xlabel("truncation depth — the node each truncation answers with")
    ax2.set_xticks(x)
    # Naming the terminal node is what makes a depth readable as a question rather than a number.
    slots = chain_shape(split)[1]
    ax2.set_xticklabels(
        [f"{d}\n{slots[d]}" if d < len(slots) else f"{d}" for d in x], fontsize=8
    )

    # A depth whose prediction has collapsed cannot show a penalty, so say so rather than let the
    # bar be read.
    flat = [
        d for d in range(2, deepest.n_hops + 1)
        if deepest.acc_hop and not deepest.stats(d).has_headroom
    ]
    if flat:
        ax2.text(
            0.99, 0.04,
            f"no headroom at depth {', '.join(str(d) for d in flat)} — ∏acc has collapsed",
            transform=ax2.transAxes, ha="right", va="bottom", fontsize=7, color="0.35",
        )

    fig.tight_layout()
    tag = _figure_tag(condition)
    return _save(
        fig, split, f"{tag}acc_vs_depth_{split}__{model_tag(model)}.png",
        model=model, condition=condition, tight_bbox=True,
    )


# ---------------------------------------------------------------------------
# CLI — one subcommand per figure.
# ---------------------------------------------------------------------------
def _expand(split: str) -> list[str]:
    """`all` -> the base (non-factorial) splits."""
    return list(BASE_SPLITS) if split == "all" else [split]


def _resolve_model(model: str | None, backend: str) -> str:
    if model is not None:
        return model
    if backend == "openai":
        return config.GATEWAY_MODEL or config.DEFAULT_MODEL
    return REASONING_MODEL_DEFAULT


def _condition_label(condition: str) -> str:
    """Title fragment naming the condition, so an open-book figure cannot be mistaken for the
    closed-book ladder.
    """
    return "  [+ web search]" if condition == OPEN_BOOK else ""


def _figure_tag(condition: str) -> str:
    """Filename fragment for a condition, empty for closed-book so its figure names are stable."""
    return f"{OPEN_BOOK}_" if condition == OPEN_BOOK else ""


def _reasoning_efforts(
    split: str, model: str, backend: str, condition: str = CLOSED_BOOK
) -> list[str]:
    efforts = available_efforts(split, model, backend, condition=condition)
    if not efforts:
        raise SystemExit(
            f"no {backend} result files for {split} / {model} "
            f"under {condition}/<effort>/"
        )
    return efforts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m comptail.analysis.plots",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="figure", required=True)

    def _freq_axis(name: str, help_: str):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--split", choices=[*SPLITS, "all"], default="all")
        return p

    def _reasoning(name: str, help_: str):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--split", default="wd_birthplace")
        p.add_argument("--backend", choices=["vllm", "openai"], default="vllm")
        p.add_argument(
            "--model", default=None,
            help="model id (default: Qwen for --backend vllm, config.GATEWAY_MODEL for openai)",
        )
        p.add_argument(
            "--condition", choices=[CLOSED_BOOK, OPEN_BOOK], default=CLOSED_BOOK,
            help="which ladder to read: the plain one, or the agentic web-search one",
        )
        return p

    p_pop = sub.add_parser("acc-vs-popularity", help="accuracy & penalty vs answer pageviews")
    p_pop.add_argument("--split", default="wd_birthplace_stratified")
    p_pop.add_argument("--model", default=None, help="read the sweep tree for this model id")
    p_pop.add_argument("--effort", default=None, help="reasoning effort subdir (with --model)")

    _freq_axis("acc-vs-fanswer", "accuracy vs f_answer over log bins")
    _freq_axis("acc-vs-freq-3panel", "accuracy vs each of f_head / f_bridge / f_answer")
    _freq_axis("acc-heatmap", "2-D accuracy heatmaps over f_bridge/f_head x f_answer")

    p_fh = sub.add_parser(
        "freq-hist", help="log-x pageview histogram per chain node, plus the geomean axis"
    )
    p_fh.add_argument("--split", required=True)
    p_fh.add_argument("--cols", type=int, default=4, help="panels per row in the grid")

    p_hist = sub.add_parser("freq-hist-compare", help="pageview histograms per chain role")
    p_hist.add_argument("--split", default="wd_birthplace")

    p_cells = sub.add_parser(
        "cell-occupancy", help="pool items per factorial cell, against the balanced design"
    )
    p_cells.add_argument("--split", default="wd_birthplace")

    _reasoning("acc-vs-reasoning", "accuracy across the effort ladder (bar + popularity lines)")
    _reasoning("grouped-acc-reasoning", "per-hop + composed bars across the effort ladder")
    _reasoning(
        "acc-vs-depth",
        "accuracy vs truncation depth — the same question asked at 1..N hops",
    )

    p_geo = sub.add_parser(
        "acc-vs-geomean",
        help="accuracy vs the geometric mean of the chain's node pageviews, per effort rung",
    )
    p_geo.add_argument("--split", default="wd_birthplace_stratified")
    p_geo.add_argument("--backend", choices=["vllm", "openai"], default="vllm")
    p_geo.add_argument(
        "--model", nargs="+", default=None,
        help="one or more model ids, drawn as separate line styles on shared bins",
    )
    p_geo.add_argument(
        "--condition", choices=[CLOSED_BOOK, OPEN_BOOK], default=CLOSED_BOOK,
        help="which ladder to read: the plain one, or the agentic web-search one",
    )
    p_geo.add_argument("--min-bin", type=int, default=10, help="drop bins under this many items")

    # Reads both conditions at once, so it takes no --condition.
    p_geo_cmp = sub.add_parser(
        "acc-vs-geomean-conditions",
        help="accuracy vs chain-mean pageviews, closed-book vs open-book on one axis",
    )
    p_geo_cmp.add_argument("--split", default="wd_birthplace_stratified")
    p_geo_cmp.add_argument("--backend", choices=["vllm", "openai"], default="vllm")
    p_geo_cmp.add_argument("--model", default=FACTORIAL_MODEL_DEFAULT)
    p_geo_cmp.add_argument(
        "--min-bin", type=int, default=10, help="drop bins under this many items"
    )

    p_geo_hops = sub.add_parser(
        "acc-vs-geomean-hops",
        help="accuracy vs chain-mean pageviews, one line per hop depth on a shared axis",
    )
    p_geo_hops.add_argument("--split", nargs="+", required=True, help="one split per hop depth")
    p_geo_hops.add_argument("--backend", choices=["vllm", "openai"], default="vllm")
    p_geo_hops.add_argument("--model", default=None, help="read the sweep tree for this model id")
    p_geo_hops.add_argument("--effort", default=None, help="reasoning effort subdir")
    p_geo_hops.add_argument(
        "--condition", choices=[CLOSED_BOOK, OPEN_BOOK], default=CLOSED_BOOK,
    )
    p_geo_hops.add_argument("--min-bin", type=int, default=10, help="drop bins under this many items")

    def _factorial(name: str, help_: str):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--split", default="wd_birthplace_stratified")
        p.add_argument("--backend", choices=["vllm", "openai"], default="vllm")
        p.add_argument("--model", default=FACTORIAL_MODEL_DEFAULT)
        p.add_argument(
            "--condition", choices=[CLOSED_BOOK, OPEN_BOOK], default=CLOSED_BOOK,
            help="which ladder to read: the plain one, or the agentic web-search one",
        )
        return p

    _factorial("factorial-grid", "composed accuracy over every dense/tail scenario")
    _factorial("factorial-main-effects", "log-odds cost per slot across the effort ladder")
    _factorial("factorial-all", "both factorial figures")

    # Reads both conditions at once, so it takes no --condition.
    p_cmp = sub.add_parser(
        "factorial-compare",
        help="closed-book vs open-book on the nested ddd/ddt/dtt/ttt ladder, with both deltas",
    )
    p_cmp.add_argument("--split", default="wd_birthplace_stratified")
    p_cmp.add_argument("--backend", choices=["vllm", "openai"], default="vllm")
    p_cmp.add_argument("--model", default=FACTORIAL_MODEL_DEFAULT)

    args = ap.parse_args(argv)

    if args.figure == "acc-vs-popularity":
        plot_acc_vs_popularity(args.split, args.model, args.effort)
    elif args.figure == "acc-vs-fanswer":
        for ds in _expand(args.split):
            plot_acc_vs_fanswer(ds)
    elif args.figure == "acc-vs-freq-3panel":
        for ds in _expand(args.split):
            plot_acc_vs_freq_3panel(ds)
    elif args.figure == "acc-heatmap":
        for ds in _expand(args.split):
            plot_acc_heatmap(ds)
    elif args.figure == "freq-hist":
        plot_freq_hist(args.split, args.cols)
    elif args.figure == "freq-hist-compare":
        plot_freq_hist_compare(args.split)
    elif args.figure == "cell-occupancy":
        plot_cell_occupancy(args.split)
    elif args.figure == "acc-vs-reasoning":
        model = _resolve_model(args.model, args.backend)
        efforts = _reasoning_efforts(args.split, model, args.backend, args.condition)
        plot_acc_vs_reasoning_bar(
            args.split, model, efforts, args.backend, condition=args.condition
        )
        plot_acc_vs_popularity_by_reasoning(
            args.split, model, efforts, args.backend, condition=args.condition
        )
    elif args.figure == "acc-vs-depth":
        model = _resolve_model(args.model, args.backend)
        plot_acc_vs_depth(
            args.split,
            model,
            _reasoning_efforts(args.split, model, args.backend, args.condition),
            args.backend,
            condition=args.condition,
        )
    elif args.figure == "acc-vs-geomean":
        models = [_resolve_model(m, args.backend) for m in (args.model or [None])]
        by_model = {
            m: _reasoning_efforts(args.split, m, args.backend, args.condition) for m in models
        }
        if empty := [m for m, e in by_model.items() if not e]:
            raise SystemExit(f"no effort rung has results for {', '.join(empty)}")
        plot_acc_vs_geomean_by_reasoning(
            args.split, models, by_model, args.backend, condition=args.condition,
            min_bin=args.min_bin,
        )
    elif args.figure == "acc-vs-geomean-conditions":
        # Only rungs both ladders have run are comparable, so intersect rather than union.
        closed = _reasoning_efforts(args.split, args.model, args.backend, CLOSED_BOOK)
        opened = _reasoning_efforts(args.split, args.model, args.backend, OPEN_BOOK)
        efforts = [e for e in closed if e in opened]
        if not efforts:
            raise SystemExit(
                f"no effort rung has results under both {CLOSED_BOOK}/ and {OPEN_BOOK}/"
            )
        plot_acc_vs_geomean_conditions(
            args.split, args.model, efforts, args.backend, min_bin=args.min_bin
        )
    elif args.figure == "acc-vs-geomean-hops":
        model = _resolve_model(args.model, args.backend)
        plot_acc_vs_geomean_hops(
            args.split, model, args.effort, args.backend, condition=args.condition,
            min_bin=args.min_bin,
        )
    elif args.figure == "grouped-acc-reasoning":
        model = _resolve_model(args.model, args.backend)
        efforts = _reasoning_efforts(args.split, model, args.backend, args.condition)
        plot_grouped_acc_reasoning(
            args.split, model, efforts, args.backend, condition=args.condition
        )
    elif args.figure == "factorial-compare":
        # Only rungs both ladders have run are comparable, so intersect rather than union.
        closed = _reasoning_efforts(args.split, args.model, args.backend, CLOSED_BOOK)
        opened = _reasoning_efforts(args.split, args.model, args.backend, OPEN_BOOK)
        efforts = [e for e in closed if e in opened]
        if not efforts:
            raise SystemExit(
                f"no effort rung has results under both {CLOSED_BOOK}/ and {OPEN_BOOK}/"
            )
        plot_factorial_condition_compare(args.split, args.model, efforts, args.backend)
    elif args.figure.startswith("factorial"):
        efforts = _reasoning_efforts(args.split, args.model, args.backend, args.condition)
        want = args.figure.removeprefix("factorial-")
        if want in ("grid", "all"):
            plot_factorial_grid(
                args.split, args.model, efforts, args.backend, condition=args.condition
            )
        if want in ("main-effects", "all"):
            plot_factorial_main_effects(
                args.split, args.model, efforts, args.backend, condition=args.condition
            )


if __name__ == "__main__":
    main()
