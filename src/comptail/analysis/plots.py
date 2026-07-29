"""Every `plot_*` figure in one place, each saving to `config.FIGURES_DIR` and returning the path
it wrote; run `python -m comptail.analysis.plots --help` for the per-figure subcommands.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comptail import config
from comptail.analysis.join import load_merged
from comptail.config import (
    CLOSED_BOOK,
    DATA_DIR,
    FIGURES_DIR,
    OPEN_BOOK,
    model_tag,
    out_path_for,
)
from comptail.eval.io import load_results
from comptail.eval.runner import EFFORT_LEVELS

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

# Okabe-Ito for the factorial main-effects figure, where all three slots share one axis
# and the COL_HEAD/BRIDGE/ANSWER trio's orange/green pair is indistinguishable under protanopia.
SLOT_COLORS = {"head": "#0072B2", "bridge": "#D55E00", "answer": "#009E73"}
# Redundant shape encoding, so the lines survive greyscale printing too.
SLOT_MARKERS = {"head": "o", "bridge": "s", "answer": "^"}

DATASET_LABEL = {
    "wd_birthplace": "Templated: birthplace-of-author",
    "wd_birthplace_stratified": "Templated: birthplace-of-author (factorial)",
}

# The selectable datasets, in a stable order; `--dataset all` expands to the base ones.
DATASETS = list(DATASET_LABEL)
BASE_DATASETS = ["wd_birthplace"]

# Per-dataset single-hop legend labels, since the hops are dataset-specific.
_BIRTHPLACE_HOPS = ("acc_A (work→author)", "acc_B (author→birthplace)")
HOP_LABELS = {
    "wd_birthplace": _BIRTHPLACE_HOPS,
    "wd_birthplace_stratified": _BIRTHPLACE_HOPS,
}
DEFAULT_HOPS = ("acc_A (hop A)", "acc_B (hop B)")

REASONING_MODEL_DEFAULT = "Qwen/Qwen3-8B"
# The factorial sweep ran on Qwen3.5, not Qwen3.
FACTORIAL_MODEL_DEFAULT = "Qwen/Qwen3.5-9B"
VLLM_EFFORT_ORDER = list(EFFORT_LEVELS)  # none, low, medium, high, xhigh
# Gateway reasoning budgets — keep in sync with OPENAI_REASONING_EFFORTS in eval/runner.py.
OPENAI_EFFORT_ORDER = ["minimal", "low", "medium", "high"]


def effort_order(backend: str) -> list[str]:
    """The effort ladder `backend` writes result subdirs for, low->high."""
    return OPENAI_EFFORT_ORDER if backend == "openai" else VLLM_EFFORT_ORDER


def log_bins(x: np.ndarray, n: int = 12) -> np.ndarray:
    """`n` log-spaced bin edges spanning the nonzero range of `x`."""
    nz = x[x > 0]
    lo, hi = np.log10(nz.min()), np.log10(nz.max())
    return np.logspace(lo, hi, n + 1)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Point estimate + Wilson 95% CI (lo, hi) for a binomial rate."""
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def binned_rate(freq: np.ndarray, correct: np.ndarray, bins: np.ndarray):
    """Per-bin accuracy of `correct` (0/1) against `freq`, as (centers, rate, lo, hi, n) with Wilson
    bounds.
    """
    mask = freq > 0
    freq, correct = freq[mask], correct[mask].astype(float)
    idx = np.digitize(freq, bins) - 1
    centers, rate, lo, hi, counts = [], [], [], [], []
    for b in range(len(bins) - 1):
        sel = idx == b
        n = int(sel.sum())
        if n == 0:
            continue
        p, clo, chi = wilson(int(correct[sel].sum()), n)
        centers.append(np.sqrt(bins[b] * bins[b + 1]))  # geometric center
        rate.append(p)
        lo.append(clo)
        hi.append(chi)
        counts.append(n)
    return (np.array(centers), np.array(rate), np.array(lo), np.array(hi), np.array(counts))


def yerr(rate: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Asymmetric error-bar array for matplotlib, clamped at 0 since the shifted Wilson center can
    put
    p outside [lo, hi].
    """
    return np.clip(np.vstack([rate - lo, hi - rate]), 0, None)


def run_results_path(
    dataset: str, model: str, effort: str | None, *, condition: str = CLOSED_BOOK
) -> Path:
    """Sweep-tree results path for one (dataset, model, effort), delegating to the one definition
    in `config` so this never drifts from what the runners write.
    """
    # backend="vllm" only steers the flat legacy branch, which a non-None effort already rules out.
    return out_path_for(dataset, "vllm", model, effort or "default", condition=condition)


def available_efforts(
    dataset: str, model: str, backend: str, *, condition: str = CLOSED_BOOK
) -> list[str]:
    """Effort levels (in ladder order) that have a frozen results file."""
    out = []
    for effort in effort_order(backend):
        path = run_results_path(dataset, model, effort, condition=condition)
        if path.exists():
            out.append(effort)
        else:
            print(f"skip {effort}: {path.name} not found")
    return out


def _save(fig, name: str, *, tight_bbox: bool = False) -> Path:
    out = FIGURES_DIR / name
    fig.savefig(out, dpi=150, **({"bbox_inches": "tight"} if tight_bbox else {}))
    plt.close(fig)
    print(f"wrote {out}")
    return out


# ---------------------------------------------------------------------------
# H1/H2 — accuracy & penalty vs answer popularity (the pageview axis).
# ---------------------------------------------------------------------------
def plot_acc_vs_popularity(
    dataset: str, model: str | None = None, effort: str | None = None
) -> Path:
    """Binned 2-hop accuracy (acc_A / acc_B overlaid) and mean compositional penalty vs the
    answer entity's Wikipedia pageviews, reading one run from the sweep tree when `model` is given.
    """
    path = run_results_path(dataset, model, effort) if model else None
    if path is not None and not path.exists():
        raise SystemExit(f"no results at {path}")
    df = load_merged(dataset, results_path=path)
    pop_col = "pv_answer" if "pv_answer" in df.columns else "f_answer"
    pop = df[pop_col].to_numpy(float)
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
    run = f"\n{model} — reasoning effort: {effort or 'default'}" if model else ""
    ax.set_title(
        f"{DATASET_LABEL.get(dataset, dataset)}: accuracy vs answer popularity "
        f"(n={len(df)}){run}"
    )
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
    suffix = f"__{model_tag(model)}__{effort or 'default'}" if model else ""
    return _save(fig, f"acc_vs_popularity_{dataset}{suffix}.png")


# ---------------------------------------------------------------------------
# H1 — accuracy vs f_answer over log bins.
# ---------------------------------------------------------------------------
def plot_acc_vs_fanswer(dataset: str) -> Path:
    """Binned 2-hop accuracy (acc_A / acc_B overlaid) vs the answer's corpus frequency, with
    p25/p75 axvlines marking the long-tail and dense cutoffs.
    """
    df = load_merged(dataset)
    f = df.f_answer.to_numpy(float)
    bins = log_bins(f, n=12)

    series = [
        ("2-hop accuracy", df.correct_2hop.to_numpy(bool), COL_ANSWER, "o", "-"),
        ("acc_A (head→bridge)", df.correct_a.to_numpy(bool), COL_HEAD, "s", "--"),
        ("acc_B (bridge→answer)", df.correct_b.to_numpy(bool), COL_BRIDGE, "^", "--"),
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
        f"{DATASET_LABEL.get(dataset, dataset)}: accuracy vs answer frequency (n={len(df)})"
    )
    ax.legend()
    fig.tight_layout()
    return _save(fig, f"acc_vs_fanswer_{dataset}.png")


# ---------------------------------------------------------------------------
# H1 — 2-hop accuracy against each frequency axis, on a shared y.
# ---------------------------------------------------------------------------
def plot_acc_vs_freq_3panel(dataset: str) -> Path:
    """The same binned 2-hop accuracy against each of f_head / f_bridge / f_answer on a shared
    y-axis, so the slopes are directly comparable.
    """
    df = load_merged(dataset)
    correct = df.correct_2hop.to_numpy(bool)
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
        ax.set_title(f"2-hop accuracy vs {col}")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("2-hop accuracy")

    fig.suptitle(
        f"{DATASET_LABEL.get(dataset, dataset)}: 2-hop accuracy across the three "
        f"frequency axes (n={len(df)})"
    )
    fig.tight_layout()
    return _save(fig, f"acc_vs_freq_3panel_{dataset}.png", tight_bbox=True)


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


def plot_acc_heatmap(dataset: str) -> Path:
    """Isolate the f_answer effect at fixed other-hop frequency, binning accuracy over
    f_bridge x f_answer (left) and f_head x f_answer (right).
    """
    df = load_merged(dataset)
    correct = df.correct_2hop.to_numpy(bool)
    fa = df.f_answer.to_numpy(float)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    im = _heatmap_panel(axes[0], df.f_bridge.to_numpy(float), fa, correct,
                        "f_bridge (log scale)", "f_answer (log scale)")
    _heatmap_panel(axes[1], df.f_head.to_numpy(float), fa, correct,
                   "f_head (log scale)", "f_answer (log scale)")
    axes[0].set_title("2-hop accuracy over f_bridge × f_answer")
    axes[1].set_title("2-hop accuracy over f_head × f_answer")

    cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cbar.set_label("2-hop accuracy")
    fig.suptitle(
        f"{DATASET_LABEL.get(dataset, dataset)}: f_answer effect on accuracy at fixed "
        f"other-hop frequency (n={len(df)}, cells with n<{HEATMAP_MIN_COUNT} blank)"
    )
    return _save(fig, f"acc_heatmap_{dataset}.png", tight_bbox=True)


# ---------------------------------------------------------------------------
# The rareness axis itself — pageview distribution per role.
# ---------------------------------------------------------------------------
_PV_COLS = ["pv_head", "pv_bridge", "pv_answer"]
_PV_ROLE = {
    "pv_head": "head (work)",
    "pv_bridge": "bridge (author)",
    "pv_answer": "answer (birthplace)",
}


def plot_freq_hist_compare(dataset: str) -> Path:
    """Side-by-side log-histograms of head/bridge/answer *pageviews*, with a vertical line at each
    role's median.
    """
    df = pd.read_csv(DATA_DIR / f"freq_table_{dataset}.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    for ax, col, color in zip(axes, _PV_COLS, [COL_HEAD, COL_BRIDGE, COL_ANSWER], strict=True):
        vals = df[col].to_numpy()
        nonzero = vals[vals > 0]
        n_zero = int((vals == 0).sum())
        median = float(np.median(nonzero))

        bins = np.logspace(0, np.log10(nonzero.max()), 40)
        ax.hist(nonzero, bins=bins, color=color, edgecolor="white", linewidth=0.3)
        ax.set_xscale("log")
        ax.axvline(median, color=COL_LONGTAIL, ls="--", lw=1.2)
        ax.set_xlabel(f"{col} — Wikipedia pageviews 2022–24 (log)")
        if ax is axes[0]:
            ax.set_ylabel("count of items")
        ax.set_title(f"{_PV_ROLE.get(col, col)}\n(median={median:,.0f}, {n_zero} zero excluded)")

    fig.suptitle(
        f"Templated birthplace-of-author: pv_head / pv_bridge / pv_answer compared "
        f"(n={len(df)})"
    )
    fig.tight_layout()
    return _save(fig, f"freq_hist_compare_{dataset}.png")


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
    dataset: str, model: str, efforts: list[str], backend: str = "vllm", *,
    condition: str = CLOSED_BOOK,
) -> Path:
    """Mean 2-hop accuracy at each effort level, as a bar chart with Wilson 95% CIs."""
    rates, los, his, ns = [], [], [], []
    for effort in efforts:
        results = load_results(run_results_path(dataset, model, effort, condition=condition))
        n = len(results)
        k = sum(r.correct_2hop for r in results)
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
    ax.set_ylabel("2-hop accuracy")
    ax.set_ylim(0, min(1.0, max(his) + 0.12))
    ax.set_title(
        f"{model} — 2-hop accuracy vs reasoning effort{_condition_label(condition)}\n"
        f"{DATASET_LABEL.get(dataset, dataset)}  (n={ns[0]})"
    )
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    out = _save(fig, f"acc_vs_reasoning_{_figure_tag(condition)}{dataset}__{model_tag(model)}.png")
    print("  " + "  ".join(
        f"{e}={r:.3f}(n={n})" for e, r, n in zip(efforts, rates, ns, strict=True)
    ))
    return out


def plot_acc_vs_popularity_by_reasoning(
    dataset: str, model: str, efforts: list[str], backend: str = "vllm", *,
    condition: str = CLOSED_BOOK,
) -> Path:
    """2-hop accuracy vs answer popularity, one line per effort level."""
    freq = pd.read_csv(DATA_DIR / f"freq_table_{dataset}.csv")
    pop_col = "pv_answer" if "pv_answer" in freq.columns else "f_answer"
    freq = freq[["item_id", pop_col]]

    # Shared bins over the full range so the curves are comparable bin-for-bin.
    bins = log_bins(freq[pop_col].to_numpy(float), n=8)
    colors = _effort_shades(backend)

    fig, ax = plt.subplots(figsize=(10, 6))
    n_items = None
    for effort in efforts:
        path = run_results_path(dataset, model, effort, condition=condition)
        res = pd.read_json(path, lines=True)
        m = freq.merge(res[["item_id", "correct_2hop"]], on="item_id", how="inner")
        n_items = len(m)
        pop = m[pop_col].to_numpy(float)
        correct = m.correct_2hop.to_numpy(bool)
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
    ax.set_ylabel("2-hop accuracy")
    ax.set_title(
        f"{model} — 2-hop accuracy vs answer popularity, by reasoning effort"
        f"{_condition_label(condition)}\n"
        f"{DATASET_LABEL.get(dataset, dataset)}  (n={n_items})"
    )
    ax.grid(True, which="major", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="reasoning effort", frameon=False)
    fig.tight_layout()
    return _save(
        fig,
        f"acc_vs_popularity_reasoning_{_figure_tag(condition)}{dataset}"
        f"__{model_tag(model)}.png",
    )


# The three measures, in composition order: sub-fact A, sub-fact B, then their composition.
_GROUPED_MEASURES = [
    ("correct_a", "acc_a  (hop A)", COL_HEAD),
    ("correct_b", "acc_b  (hop B)", COL_BRIDGE),
    ("correct_2hop", "2-hop acc", COL_ANSWER),
]


def plot_grouped_acc_reasoning(
    dataset: str, model: str, efforts: list[str], backend: str = "vllm", *,
    condition: str = CLOSED_BOOK,
) -> Path:
    """Grouped bars of acc_a, acc_b, and 2-hop accuracy across the reasoning ladder, each with a
    Wilson
    95% CI.
    """
    # rates[field][effort_idx] -> (p, lo, hi); n is shared per effort.
    rates: dict[str, list[tuple[float, float, float]]] = {f: [] for f, _, _ in _GROUPED_MEASURES}
    ns: list[int] = []
    for effort in efforts:
        results = load_results(run_results_path(dataset, model, effort, condition=condition))
        ns.append(len(results))
        for field, _, _ in _GROUPED_MEASURES:
            k = sum(getattr(r, field) for r in results)
            rates[field].append(wilson(k, len(results)))

    x = np.arange(len(efforts))
    width = 0.26

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (field, label, color) in enumerate(_GROUPED_MEASURES):
        vals = rates[field]
        ps = [p for p, _, _ in vals]
        los = [lo for _, lo, _ in vals]
        his = [hi for _, _, hi in vals]
        offset = (i - 1) * width  # center the three bars on each group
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
        f"{model} — single-hop vs 2-hop accuracy across the reasoning ladder"
        f"{_condition_label(condition)}\n"
        f"{DATASET_LABEL.get(dataset, dataset)}  (n={ns[0]})"
    )
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()

    out = _save(
        fig,
        f"grouped_acc_reasoning_{_figure_tag(condition)}{dataset}__{model_tag(model)}.png",
        tight_bbox=True,
    )
    for idx, (e, n) in enumerate(zip(efforts, ns, strict=True)):
        row = "  ".join(
            f"{lbl.split()[0]}={rates[f][idx][0]:.3f}" for f, lbl, _ in _GROUPED_MEASURES
        )
        print(f"  {e:<8} n={n}  {row}")
    return out


def plot_token_hist(
    tokens_by_effort: dict[str, list[int]],
    budgets: dict[str, int],
    dataset: str,
    model: str,
    which: str = "2hop",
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
    bins = np.logspace(np.log10(1), np.log10(max(all_tok) * 1.05), 40)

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
    ax.set_xlabel("thinking tokens on the 2-hop answer  (dotted line = effort budget)")
    ax.set_ylabel("number of items")
    ax.set_title(
        f"{model} — how much thinking is actually spent per effort level\n"
        f"{DATASET_LABEL.get(dataset, dataset)}  (hop: {which})"
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="reasoning effort", frameon=False)
    fig.tight_layout()
    # Tag the filename with the model so a sweep on another model doesn't overwrite it.
    return _save(fig, f"trace_tokens_{_figure_tag(condition)}{dataset}__{model_tag(model)}.png")


# ---------------------------------------------------------------------------
# H2 — the 2^3 factorial: dense/tail crossed over head x bridge x answer, where the
# `scenario` code's eight cells are three binary axes rather than eight unordered categories.
# ---------------------------------------------------------------------------
SLOTS = ("head", "bridge", "answer")


def scenario_flags(scenario: pd.Series) -> pd.DataFrame:
    """Split the `scenario` code into one bool column per slot (True = long-tail)."""
    return pd.DataFrame(
        {slot: scenario.str[i].eq("t") for i, slot in enumerate(SLOTS)},
        index=scenario.index,
    )


def load_factorial(
    dataset: str, model: str, efforts: list[str], *, condition: str = CLOSED_BOOK
) -> pd.DataFrame:
    """Tidy frame over the whole sweep — one row per (item, effort), carrying `scenario`, the slot
    flags, and correctness.
    """
    freq = pd.read_csv(DATA_DIR / f"freq_table_{dataset}.csv")[["item_id", "scenario"]]
    frames = []
    for effort in efforts:
        res = pd.read_json(
            run_results_path(dataset, model, effort, condition=condition), lines=True
        )
        res = res[["item_id", "correct_2hop", "correct_a", "correct_b"]].copy()
        res["effort"] = effort
        frames.append(res)
    df = pd.concat(frames, ignore_index=True).merge(freq, on="item_id", how="inner")
    if df.empty:
        raise ValueError(f"no overlap between freq_table_{dataset}.csv and the sweep results")
    return df.join(scenario_flags(df.scenario))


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
    dataset: str, model: str, efforts: list[str], backend: str = "vllm",
    *, condition: str = CLOSED_BOOK,
) -> Path:
    """Fig 1 — all 8 scenarios across the effort ladder in one panel, colored by how many of the
    three
    slots are rare.
    """
    df = load_factorial(dataset, model, efforts, condition=condition)
    df = df.assign(ntail=df[list(SLOTS)].sum(axis=1))
    x = np.arange(len(efforts))

    fig, ax = plt.subplots(figsize=(9, 6.5))
    ends: list[tuple[float, str, str]] = []
    for scenario, sub in df.groupby("scenario"):
        ntail = int(sub.ntail.iloc[0])
        rate, err = [], []
        for effort in efforts:
            cell = sub[sub.effort == effort]
            p, lo, hi = wilson(int(cell.correct_2hop.sum()), len(cell))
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

    # The high-prior-guessing story below is a closed-book reading, so only mark the rung there.
    mark_none = condition == CLOSED_BOOK and efforts[0] == "none"
    if mark_none:
        ax.axvspan(-0.35, 0.35, color="#F0F0F0", zorder=0)

    handles = [
        plt.Line2D([], [], color=NTAIL_COLORS[k], linewidth=2.5, marker="o",
                   markersize=5, label=f"{k} rare slot{'' if k == 1 else 's'}")
        for k in range(4)
    ]
    ax.legend(handles=handles, frameon=False, loc="upper left",
              title="entities in the long tail")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{e}*" if mark_none and e == efforts[0] else e for e in efforts])
    ax.set_xlim(-0.45, len(efforts) - 0.55)
    ax.set_ylim(0, None)
    ax.set_xlabel(f"reasoning effort  ({_budget_axis_label(backend)} \u2192)")
    ax.set_ylabel("2-hop accuracy")
    # Report the smallest cell rather than the mean, so a part-written rung can't inflate it.
    n_cell = int(df.groupby(["effort", "scenario"]).size().min())
    ax.set_title(
        f"{model} \u2014 2-hop accuracy over the dense/long-tail factorial"
        f"{_condition_label(condition)}\n"
        f"{DATASET_LABEL.get(dataset, dataset)}  (n\u2265{n_cell} per cell)"
    )
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=(0, 0.07 if mark_none else 0.04, 1, 1))
    fig.text(
        0.01, 0.045 if mark_none else 0.012,
        "scenario code = head\u00b7bridge\u00b7answer   (d = dense, t = long-tail)",
        fontsize=8, color="#444444",
    )
    if mark_none:
        fig.text(
            0.01, 0.012,
            "* with no reasoning the model guesses high-prior answers, which pays off "
            "only when the answer is dense \u2014 the one rung where the ordering breaks.",
            fontsize=8, color="#666666",
        )
    return _save(
        fig, f"factorial_grid_{_figure_tag(condition)}{dataset}__{model_tag(model)}.png"
    )


def _logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


def plot_factorial_main_effects(
    dataset: str, model: str, efforts: list[str], backend: str = "vllm",
    *, condition: str = CLOSED_BOOK,
) -> Path:
    """Fig 2 — the factorial collapsed to the per-effort log-odds cost of making each slot long-
    tail,
    marginalised over the other two.
    """
    df = load_factorial(dataset, model, efforts, condition=condition)
    x = np.arange(len(efforts))

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for slot in SLOTS:
        effect, err = [], []
        for effort in efforts:
            cell = df[df.effort == effort]
            dense, tail = cell[~cell[slot]], cell[cell[slot]]
            kd, nd = int(dense.correct_2hop.sum()), len(dense)
            kt, nt = int(tail.correct_2hop.sum()), len(tail)
            effect.append(_logit(kd / nd) - _logit(kt / nt))
            # Delta-method SE of a log-odds difference.
            err.append(
                1.96 * np.sqrt(1 / kd + 1 / (nd - kd) + 1 / kt + 1 / (nt - kt))
            )
        y = np.array(effect, dtype=float)
        half = np.array(err, dtype=float)
        color = SLOT_COLORS[slot]
        ax.fill_between(x, y - half, y + half, color=color, alpha=0.15,
                        linewidth=0, zorder=1)
        ax.plot(x, y, color=color, marker=SLOT_MARKERS[slot], markersize=7,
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
    ax.set_title(
        f"{model} — which slot's rareness drives 2-hop failure?{_condition_label(condition)}\n"
        f"{DATASET_LABEL.get(dataset, dataset)}  (main effects, 2³ factorial)"
    )
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    return _save(
        fig, f"factorial_main_effects_{_figure_tag(condition)}{dataset}__{model_tag(model)}.png"
    )


# ---------------------------------------------------------------------------
# H3 — the two retrieval conditions side by side on the nested dense->tail ladder.
# ---------------------------------------------------------------------------

# The nested ladder, where each step makes one more slot rare, so the ramp index is the tail count.
COMPARE_SCENARIOS = ("ddd", "ddt", "dtt", "ttt")

# Closed-book takes a red ordinal ramp stepped to the same OKLCH lightness and chroma as the blue
# one, so hue alone carries the condition; see "Conventions & gotchas" for how these were derived.
CLOSED_RAMP = ["#DB6D68", "#B63A38", "#882222", "#54080F"]
OPEN_RAMP = NTAIL_COLORS
CONDITION_RAMP = {CLOSED_BOOK: CLOSED_RAMP, OPEN_BOOK: OPEN_RAMP}

# Redundant shape encoding, so the condition survives greyscale printing and colour-blind vision.
CONDITION_MARKER = {CLOSED_BOOK: "o", OPEN_BOOK: "s"}

CONDITION_TITLE = {CLOSED_BOOK: "closed-book", OPEN_BOOK: "open-book (+ web search)"}


def load_condition_pair(dataset: str, model: str, efforts: list[str]) -> pd.DataFrame:
    """Both retrieval ladders in one frame, restricted to the nested dense->tail scenarios."""
    frames = [
        load_factorial(dataset, model, efforts, condition=cond).assign(condition=cond)
        for cond in (CLOSED_BOOK, OPEN_BOOK)
    ]
    df = pd.concat(frames, ignore_index=True)
    return df[df.scenario.isin(COMPARE_SCENARIOS)].copy()


def _errbars(spans: list[tuple[float, float]]) -> np.ndarray:
    """Asymmetric yerr array for `errorbar`, clipped so float noise can't make a negative arm."""
    return np.clip(np.array(spans, dtype=float).T, 0, None)


def plot_factorial_condition_compare(
    dataset: str, model: str, efforts: list[str], backend: str = "vllm",
) -> Path:
    """Fig 3 — the nested dense->tail ladder in both retrieval conditions on one axis."""
    df = load_condition_pair(dataset, model, efforts)
    x = np.arange(len(efforts))
    fig, ax_lvl = plt.subplots(figsize=(9, 6.5))

    def acc(condition: str, scenario: str, effort: str) -> tuple[int, int]:
        """Correct count and cell size for one (condition, scenario, effort)."""
        cell = df[
            (df.condition == condition) & (df.scenario == scenario) & (df.effort == effort)
        ]
        return int(cell.correct_2hop.sum()), len(cell)

    ends: list[tuple[float, str, str]] = []
    for condition in (CLOSED_BOOK, OPEN_BOOK):
        ramp = CONDITION_RAMP[condition]
        for scenario in COMPARE_SCENARIOS:
            rate, err = [], []
            for effort in efforts:
                k, n = acc(condition, scenario, effort)
                p, lo, hi = wilson(k, n)
                rate.append(p)
                err.append((p - lo, hi - p))
            y = np.array(rate, dtype=float)
            color = ramp[scenario.count("t")]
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
    ax_lvl.set_ylabel("2-hop accuracy")
    ax_lvl.set_xticks(x)
    ax_lvl.set_xticklabels(efforts)
    ax_lvl.set_xlim(-0.45, len(efforts) - 0.55)
    ax_lvl.set_xlabel(f"reasoning effort  ({_budget_axis_label(backend)} →)")
    ax_lvl.grid(axis="y", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax_lvl.spines[["top", "right"]].set_visible(False)

    n_cell = int(df.groupby(["condition", "effort", "scenario"]).size().min())
    ax_lvl.set_title(
        f"{model} — closed-book vs open-book over the nested dense/long-tail ladder\n"
        f"{DATASET_LABEL.get(dataset, dataset)}  (n≥{n_cell} per cell)"
    )
    fig.tight_layout()
    return _save(fig, f"factorial_compare_conditions_{dataset}__{model_tag(model)}.png")


# ---------------------------------------------------------------------------
# CLI — one subcommand per figure.
# ---------------------------------------------------------------------------
def _expand(dataset: str) -> list[str]:
    """`all` -> the base (non-factorial) datasets."""
    return list(BASE_DATASETS) if dataset == "all" else [dataset]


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
    dataset: str, model: str, backend: str, condition: str = CLOSED_BOOK
) -> list[str]:
    efforts = available_efforts(dataset, model, backend, condition=condition)
    if not efforts:
        raise SystemExit(
            f"no {backend} result files for {dataset} / {model} "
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
        p.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
        return p

    def _reasoning(name: str, help_: str):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--dataset", default="wd_birthplace")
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
    p_pop.add_argument("--dataset", default="wd_birthplace_stratified")
    p_pop.add_argument("--model", default=None, help="read the sweep tree for this model id")
    p_pop.add_argument("--effort", default=None, help="reasoning effort subdir (with --model)")

    _freq_axis("acc-vs-fanswer", "accuracy vs f_answer over log bins")
    _freq_axis("acc-vs-freq-3panel", "accuracy vs each of f_head / f_bridge / f_answer")
    _freq_axis("acc-heatmap", "2-D accuracy heatmaps over f_bridge/f_head x f_answer")

    p_hist = sub.add_parser("freq-hist-compare", help="pageview histograms per chain role")
    p_hist.add_argument("--dataset", default="wd_birthplace")

    _reasoning("acc-vs-reasoning", "accuracy across the effort ladder (bar + popularity lines)")
    _reasoning("grouped-acc-reasoning", "acc_a / acc_b / 2-hop bars across the effort ladder")

    def _factorial(name: str, help_: str):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--dataset", default="wd_birthplace_stratified")
        p.add_argument("--backend", choices=["vllm", "openai"], default="vllm")
        p.add_argument("--model", default=FACTORIAL_MODEL_DEFAULT)
        p.add_argument(
            "--condition", choices=[CLOSED_BOOK, OPEN_BOOK], default=CLOSED_BOOK,
            help="which ladder to read: the plain one, or the agentic web-search one",
        )
        return p

    _factorial("factorial-grid", "2-hop accuracy over all 8 dense/tail scenarios")
    _factorial("factorial-main-effects", "log-odds cost per slot across the effort ladder")
    _factorial("factorial-all", "both factorial figures")

    # Reads both conditions at once, so it takes no --condition.
    p_cmp = sub.add_parser(
        "factorial-compare",
        help="closed-book vs open-book on the nested ddd/ddt/dtt/ttt ladder, with both deltas",
    )
    p_cmp.add_argument("--dataset", default="wd_birthplace_stratified")
    p_cmp.add_argument("--backend", choices=["vllm", "openai"], default="vllm")
    p_cmp.add_argument("--model", default=FACTORIAL_MODEL_DEFAULT)

    args = ap.parse_args(argv)

    if args.figure == "acc-vs-popularity":
        plot_acc_vs_popularity(args.dataset, args.model, args.effort)
    elif args.figure == "acc-vs-fanswer":
        for ds in _expand(args.dataset):
            plot_acc_vs_fanswer(ds)
    elif args.figure == "acc-vs-freq-3panel":
        for ds in _expand(args.dataset):
            plot_acc_vs_freq_3panel(ds)
    elif args.figure == "acc-heatmap":
        for ds in _expand(args.dataset):
            plot_acc_heatmap(ds)
    elif args.figure == "freq-hist-compare":
        plot_freq_hist_compare(args.dataset)
    elif args.figure == "acc-vs-reasoning":
        model = _resolve_model(args.model, args.backend)
        efforts = _reasoning_efforts(args.dataset, model, args.backend, args.condition)
        plot_acc_vs_reasoning_bar(
            args.dataset, model, efforts, args.backend, condition=args.condition
        )
        plot_acc_vs_popularity_by_reasoning(
            args.dataset, model, efforts, args.backend, condition=args.condition
        )
    elif args.figure == "grouped-acc-reasoning":
        model = _resolve_model(args.model, args.backend)
        efforts = _reasoning_efforts(args.dataset, model, args.backend, args.condition)
        plot_grouped_acc_reasoning(
            args.dataset, model, efforts, args.backend, condition=args.condition
        )
    elif args.figure == "factorial-compare":
        # Only rungs both ladders have run are comparable, so intersect rather than union.
        closed = _reasoning_efforts(args.dataset, args.model, args.backend, CLOSED_BOOK)
        opened = _reasoning_efforts(args.dataset, args.model, args.backend, OPEN_BOOK)
        efforts = [e for e in closed if e in opened]
        if not efforts:
            raise SystemExit(
                f"no effort rung has results under both {CLOSED_BOOK}/ and {OPEN_BOOK}/"
            )
        plot_factorial_condition_compare(args.dataset, args.model, efforts, args.backend)
    elif args.figure.startswith("factorial"):
        efforts = _reasoning_efforts(args.dataset, args.model, args.backend, args.condition)
        want = args.figure.removeprefix("factorial-")
        if want in ("grid", "all"):
            plot_factorial_grid(
                args.dataset, args.model, efforts, args.backend, condition=args.condition
            )
        if want in ("main-effects", "all"):
            plot_factorial_main_effects(
                args.dataset, args.model, efforts, args.backend, condition=args.condition
            )


if __name__ == "__main__":
    main()
