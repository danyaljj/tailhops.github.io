"""Where a composed reasoning trace loses the chain: which gold bridges it names, the first it
never names, and whether naming every one still ends in a wrong answer.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comptail.analysis.compgap import (
    EFFORTS,
    MIN_CELL,
    Run,
    _print,
    _style,
    attach_popularity,
    figure_root,
    item_frame,
    iter_runs,
    load_or_build,
)
from comptail.analysis.plots import _effort_shades, yerr
from comptail.analysis.stats import binned_rate, decade_bins, wilson
from comptail.config import CLOSED_BOOK, model_tag
from comptail.data.schema import Entity
from comptail.eval.runner import HopTrace, ItemResult
from comptail.eval.sample_design import SplitDesign, load_manifest, manifest_path
from comptail.eval.scoring import normalize_answer

OUTCOMES = (
    "named all, correct",
    "named all, wrong",
    "lost a bridge, correct",
    "lost a bridge, wrong",
)


def item_bridges(item: Any) -> tuple[Entity, ...]:
    """The unstated intermediates of a `MultiHopItem` or a `TwoHopItem`, head to answer."""
    return tuple(item.bridges) if hasattr(item, "bridges") else (item.bridge,)


def named_bridges(text: str, bridges: Sequence[Entity]) -> tuple[bool, ...]:
    """Per bridge, whether any of its surface forms appears in `text` under the scorer's own
    normalized containment.
    """
    norm = normalize_answer(text)
    return tuple(
        any((f := normalize_answer(s)) and f in norm for s in b.surface_forms()) for b in bridges
    )


def first_unnamed(named: Sequence[bool]) -> int:
    """Index of the first bridge the trace never names, or `len(named)` when it names them all."""
    return next((i for i, ok in enumerate(named) if not ok), len(named))


def outcome(named: Sequence[bool], correct: bool) -> str:
    """One of `OUTCOMES`, crossing whether every bridge was named with whether the answer was
    right.
    """
    return OUTCOMES[(0 if all(named) else 2) + (0 if correct else 1)]


def _bridge_columns(
    run: Run, r: ItemResult, full: HopTrace | None, item: Any
) -> dict[str, Any] | None:
    """The `item_frame` extra holding one item's named-bridge vector, dropping items with no
    trace.
    """
    if full is None or item is None:
        return None
    named = named_bridges(full.text, item_bridges(item))
    return {
        "named": "".join("1" if ok else "0" for ok in named),
        "first_unnamed": first_unnamed(named),
        "n_bridges": len(named),
        "outcome": outcome(named, bool(r.correct_full)),
    }


def at_risk_frame(df: pd.DataFrame) -> pd.DataFrame:
    """One row per bridge still at risk — every earlier bridge named — with whether it was named
    and that bridge node's own log10 pageviews.
    """
    rows = []
    for rec in df.itertuples(index=False):
        for d, ok in enumerate(rec.named):
            if d > rec.first_unnamed:
                break
            rows.append({
                "effort": rec.effort, "hops": rec.hops, "position": d + 1,
                "lost": ok == "0", "lg_bridge": getattr(rec, f"lg_node{d + 1}", np.nan),
            })
    return pd.DataFrame(rows)


def outcome_table(df: pd.DataFrame, by: Sequence[str] = ("hops", "effort")) -> pd.DataFrame:
    """Share of each `OUTCOMES` category per group, plus the group's size."""
    t = pd.crosstab([df[c] for c in by], df.outcome, normalize="index").reindex(
        columns=list(OUTCOMES), fill_value=0.0
    )
    t["n"] = df.groupby(list(by)).size()
    return t.reset_index()


def hazard_table(risk: pd.DataFrame) -> pd.DataFrame:
    """Per (effort, bridge position), P(bridge lost | every earlier bridge named) with Wilson
    bounds.
    """
    rows = []
    for (effort, pos), g in risk.groupby(["effort", "position"]):
        rate, lo, hi = wilson(int(g.lost.sum()), len(g))
        rows.append({"effort": effort, "position": pos, "n": len(g), "hazard": rate,
                     "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def plot_outcomes(ot: pd.DataFrame, efforts: Sequence[str], title: str, out: Path) -> Path:
    """Stacked outcome shares per hop count, one panel per rung."""
    colors = ["#2ca02c", "#ff7f0e", "#9467bd", "#d62728"]
    rungs = [e for e in efforts if e in set(ot.effort)]
    fig, axes = plt.subplots(1, len(rungs), figsize=(4.4 * len(rungs), 4.6), sharey=True)
    for ax, effort in zip(np.atleast_1d(axes), rungs, strict=True):
        g = ot[ot.effort == effort].sort_values("hops")
        bottom = np.zeros(len(g))
        for name, color in zip(OUTCOMES, colors, strict=True):
            ax.bar(g.hops, g[name], bottom=bottom, color=color, label=name, width=0.8)
            bottom += g[name].to_numpy(float)
        ax.set_title(effort)
        ax.set_xlabel("hops")
        ax.set_ylim(0, 1)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("share of items")
    np.atleast_1d(axes)[-1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_hazard(
    ht: pd.DataFrame, risk: pd.DataFrame, efforts: Sequence[str], title: str, out: Path
) -> Path:
    """Left, the hazard by bridge position; right, the hazard against that bridge's own
    pageviews.
    """
    colors = _effort_shades("vllm")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    known = risk.dropna(subset=["lg_bridge"])
    bins = decade_bins(10.0 ** known.lg_bridge.to_numpy(float)) if len(known) else None
    for effort in efforts:
        g = ht[(ht.effort == effort) & (ht.n >= MIN_CELL)].sort_values("position")
        if len(g):
            rate = g.hazard.to_numpy(float)
            a1.errorbar(g.position, rate, yerr=yerr(rate, g.lo.to_numpy(float),
                        g.hi.to_numpy(float)), color=colors[effort], marker="o", markersize=4,
                        capsize=2, elinewidth=0.9, label=effort)
        k = known[known.effort == effort]
        if bins is not None and len(k):
            cx, rate, lo, hi, n = binned_rate(10.0 ** k.lg_bridge.to_numpy(float),
                                              k.lost.to_numpy(bool), bins)
            keep = n >= MIN_CELL
            a2.errorbar(cx[keep], rate[keep], yerr=yerr(rate[keep], lo[keep], hi[keep]),
                        color=colors[effort], marker="o", markersize=4, capsize=2,
                        elinewidth=0.9, label=effort)
    a1.set_xlabel("bridge position (1 = the first unstated intermediate)")
    a1.set_ylabel("P(bridge not named | every earlier bridge named)")
    a2.set_xscale("log")
    a2.set_xlabel("that bridge's own pageviews (decade bins)")
    for ax in (a1, a2):
        ax.set_ylim(0, 1)
        _style(ax)
    a1.legend(title="reasoning effort", frameon=False)
    fig.suptitle(f"{title}\ncells with n < {MIN_CELL} dropped", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def run_report(
    designs: Sequence[SplitDesign], model: str, efforts: Sequence[str], *, seed: int,
    results_root: Path | str, condition: str = CLOSED_BOOK, fresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Build (or reuse) the bridge frame, write every table as csv and every figure, and return
    the tables.
    """
    out = figure_root(seed, "bridges")
    tag = model_tag(model)
    df = load_or_build(
        out / f"items__{tag}__{condition}.parquet",
        lambda: attach_popularity(item_frame(iter_runs(
            designs, model, efforts, results_root=results_root, condition=condition,
        ), extra=_bridge_columns)),
        fresh,
    )
    head = f"{model} — {condition}, seed={seed}, {df.split.nunique()} splits"
    risk = at_risk_frame(df)
    tables = {
        "outcomes": outcome_table(df),
        "outcomes_all_known": outcome_table(df[df.all_known]),
        "hazard": hazard_table(risk),
    }
    for name, t in tables.items():
        t.to_csv(out / f"{name}__{tag}__{condition}.csv", index=False)
        _print(name, t)
    for fig in (
        plot_outcomes(tables["outcomes"], efforts,
                      f"{head}\ndoes the composed trace name every gold bridge?",
                      out / f"outcomes__{tag}__{condition}.png"),
        plot_outcomes(tables["outcomes_all_known"], efforts,
                      f"{head}\nitems whose every hop was answered on its own",
                      out / f"outcomes_all_known__{tag}__{condition}.png"),
        plot_hazard(tables["hazard"], risk, efforts,
                    f"{head}\nwhere the trace first loses the chain",
                    out / f"hazard__{tag}__{condition}.png"),
    ):
        print(f"wrote {fig}")
    return tables


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--design-root", default="data/eval_runs/designs/uniform")
    ap.add_argument("--model", required=True)
    ap.add_argument("--efforts", nargs="+", default=list(EFFORTS))
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--condition", default=CLOSED_BOOK)
    ap.add_argument("--fresh", action="store_true", help="re-parse the traces, ignoring the cache")
    args = ap.parse_args()
    manifest = load_manifest(manifest_path(args.seed, args.design_root))
    run_report(
        manifest.splits, args.model, args.efforts, seed=args.seed,
        results_root=args.results_root, condition=args.condition, fresh=args.fresh,
    )


if __name__ == "__main__":
    main()
