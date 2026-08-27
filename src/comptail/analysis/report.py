"""The automated read of a finished sweep: the effort ladder, the factorial cells, what the
realised per-cell count can actually detect, and the leakage-gated open-book curve.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from comptail.analysis.join import load_merged
from comptail.analysis.penalty import PenaltyStats, penalty_over_group
from comptail.analysis.plots import (
    available_efforts,
    chain_shape,
    factorial_slots,
    figure_dir,
    run_results_path,
)
from comptail.analysis.stats import (
    mde_two_proportions,
    popularity_localization,
    popularity_regression,
    wilson,
)
from comptail.config import CLOSED_BOOK, OPEN_BOOK, model_tag
from comptail.data.paths import freq_table_path
from comptail.eval.io import load_results, load_traces
from comptail.eval.runner import FULL_HOP

# The accuracy the power arithmetic is quoted at, near where composed accuracy actually sits.
REFERENCE_P = 0.3


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """A GitHub-flavoured markdown table."""
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _pct(x: float | None) -> str:
    return "-" if x is None or x != x else f"{x:.1%}"


def _signed(x: float | None) -> str:
    return "-" if x is None or x != x else f"{x:+.3f}"


def stats_for(results: Sequence) -> PenaltyStats:
    """Aggregate one group of `ItemResult`s into the penalty account."""
    return penalty_over_group(
        [r.correct_full for r in results],
        [r.correct_hops for r in results],
        [r.correct_prefixes for r in results],
    )


# --- the ladder --------------------------------------------------------------
def ladder_section(dataset: str, model: str, efforts: list[str], condition: str) -> str:
    """One row per rung: composed accuracy with its interval, every hop, and both penalties."""
    slots = chain_shape(dataset)[1]
    hop_names = [f"acc({s})" for s in slots[1:]] or ["acc(hop)"]
    headers = ["effort", "n", "acc(full)", "95% CI", *hop_names, "∏acc", "penalty",
               "marginal", "headroom"]
    rows = []
    for effort in efforts:
        results = load_results(run_results_path(dataset, model, effort, condition=condition))
        if not results:
            continue
        st = stats_for(results)
        _, lo, hi = wilson(round(st.acc_full * st.n), st.n)
        rows.append([
            effort, f"{st.n:,}", _pct(st.acc_full), f"{lo:.3f}–{hi:.3f}",
            *[_pct(a) for a in st.acc_hops],
            f"{st.expected_independent:.3f}", _signed(st.penalty),
            _signed(st.penalty_marginal), "yes" if st.has_headroom else "NO",
        ])
    if not rows:
        return f"_No {condition} results._"
    note = ("\nThe penalty is only readable where `∏acc` has not collapsed, which is what the "
            "headroom column gates.")
    return _md_table(headers, rows) + "\n" + note


# --- the factorial cells and what they can resolve ---------------------------
def cell_frame(dataset: str, model: str, efforts: list[str], condition: str) -> pd.DataFrame:
    """One row per (scenario, effort) with its realised n and composed accuracy."""
    freq = pd.read_csv(freq_table_path(dataset))
    if "scenario" not in freq.columns:
        return pd.DataFrame()
    scen = dict(zip(freq.item_id, freq.scenario, strict=True))
    rows = []
    for effort in efforts:
        results = load_results(run_results_path(dataset, model, effort, condition=condition))
        by_cell: dict[str, list] = {}
        for r in results:
            code = scen.get(r.item_id)
            if code:
                by_cell.setdefault(code, []).append(r)
        for code, group in by_cell.items():
            st = stats_for(group)
            rows.append({"scenario": code, "effort": effort, "n": st.n,
                         "acc_full": st.acc_full, "penalty": st.penalty})
    return pd.DataFrame(rows)


def cells_section(dataset: str, cells: pd.DataFrame) -> str:
    """Composed accuracy per cell across the ladder, which is the factorial figure as numbers."""
    if cells.empty:
        return "_This dataset carries no `scenario` column, so it has no factorial design._"
    efforts = list(dict.fromkeys(cells.effort))
    slots = factorial_slots(dataset, cells.scenario.iloc[0])
    grid = cells.pivot_table(index="scenario", columns="effort", values="acc_full")
    ns = cells.pivot_table(index="scenario", columns="effort", values="n")
    # The design's cell size, taken over the best-covered rung so a partial rung cannot understate
    # it.
    rows = [[code, f"{int(ns.loc[code].max()):,}",
             *[_pct(grid.loc[code, e]) if e in grid.columns else "-" for e in efforts]]
            for code in sorted(grid.index)]
    key = ("scenario code = " + "·".join(slots)
           + " (t = bottom pageview quartile of that axis, d = the remaining three quarters)")
    return _md_table(["scenario", "n", *efforts], rows) + f"\n\n{key}"


def binding_cell(cells: pd.DataFrame) -> int:
    """The design's smallest cell, read off the best-covered rung so a partial sweep cannot
    understate it.
    """
    per_effort = cells.groupby("effort")["n"].min()
    return int(per_effort.max()) if len(per_effort) else 0


def power_section(cells: pd.DataFrame, per_cell_targets: Sequence[int] = (500, 1000, 2000)) -> str:
    """What the realised per-cell count can resolve, which is the question a noisy design raises."""
    lines = []
    if not cells.empty:
        realised = binding_cell(cells)
        se = float(np.sqrt(REFERENCE_P * (1 - REFERENCE_P) / realised))
        lines += [
            f"Realised binding cell: **{realised:,} items**. At p≈{REFERENCE_P}, one cell's "
            f"standard error is **{se:.4f}**, and the smallest accuracy gap two cells can "
            f"resolve at 80% power (α=0.05) is **{mde_two_proportions(realised):.3f}**.",
            "",
        ]
    rows = [[f"{n:,}", f"{np.sqrt(REFERENCE_P * (1 - REFERENCE_P) / n):.4f}",
             f"{mde_two_proportions(n):.3f}"] for n in per_cell_targets]
    lines.append(_md_table(["items/cell", "SE at p≈0.3", "detectable gap"], rows))
    lines.append("")
    lines.append("This is why a design is sized before it is run: at 500/cell only a very large "
                 "cell-to-cell difference is distinguishable from noise.")
    return "\n".join(lines)


# --- the depth ladder --------------------------------------------------------
def depth_section(dataset: str, model: str, efforts: list[str], condition: str) -> str:
    """One row per truncation depth of the deepest available rung, plus the accuracy of every rung
    at that depth, so a decay reads as the cost of adding a hop.
    """
    from comptail.analysis.depth import load_depth_ladder

    ladders = {}
    for effort in efforts:
        try:
            ladders[effort] = load_depth_ladder(dataset, model, effort, condition=condition)
        except FileNotFoundError:
            continue
    if not ladders:
        return f"_No {condition} depth ladder._"

    slots = chain_shape(dataset)[1]
    ref = next(iter(ladders.values()))
    # The item count rides in each rung's own header, or a rung still being written reads as a
    # measurement.
    headers = ["depth", "answers with",
               *[f"acc `{e}` (n={lad.n[0]:,})" for e, lad in ladders.items()],
               "acc(hop)", "expected", "marginal", "headroom"]
    rows = []
    for d in range(1, ref.n_hops + 1):
        exp = ref.expected[d - 1]
        marg = ref.marginal[d - 1]
        head = "-" if not ref.acc_hop else ("yes" if ref.stats(d).has_headroom else "NO")
        rows.append([
            str(d), slots[d] if d < len(slots) else "answer",
            *[_pct(lad.acc[d - 1]) if d <= lad.n_hops else "-" for lad in ladders.values()],
            _pct(ref.acc_hop[d - 1]) if ref.acc_hop else "-",
            "-" if exp is None else f"{exp:.4f}", _signed(marg), head,
        ])
    sources = ", ".join(sorted({s for lad in ladders.values() for s in lad.source}))
    return _md_table(headers, rows) + (
        f"\n\nEvery depth is the SAME question truncated to its leading hops, asked of the same "
        f"items, so a drop between rows is the cost of adding that hop rather than a harder "
        f"question. `expected` and `marginal` are the first rung's "
        f"(`{ref.effort}`) — `expected` = the depth below held as one fact × the hop it adds, "
        f"`marginal` = the accuracy beyond it. A `NO` in headroom means `∏acc` has already "
        f"collapsed there, so that row's penalty cannot move and must not be read. "
        f"Source: {sources}."
    )


# --- the continuous read, which uses every item rather than only the design ---
def regression_section(dataset: str, model: str, effort: str, condition: str) -> str:
    """The multi-axis popularity regression, which spends no items on a quartile cut."""
    path = run_results_path(dataset, model, effort, condition=condition)
    try:
        df = load_merged(dataset, results_path=path)
    except (FileNotFoundError, ValueError) as exc:
        return f"_Regression unavailable: {exc}_"
    fit = popularity_regression(df)
    rows = [[name, f"{fit.term(name)['coef']:+.4f}", f"{fit.term(name)['se']:.4f}",
             f"{fit.term(name)['t']:+.1f}"] for name in fit.names]
    rho = popularity_localization(df)
    spearman = ", ".join(f"`{k}` {v:+.3f}" for k, v in rho.items())
    return (
        f"OLS of `correct_full` on log10 pageviews, rung `{effort}`, n={fit.n:,}, "
        f"R²={fit.r2:.4f}:\n\n"
        + _md_table(["term", "coef", "se", "t"], rows)
        + f"\n\nSpearman ρ per axis: {spearman}."
    )


# --- H3's leakage gate -------------------------------------------------------
def leakage_section(dataset: str, model: str, efforts: list[str]) -> str:
    """The open-book curve recomputed on items whose composed episode never saw the gold."""
    headers = ["effort", "n", "acc(all)", "leaked", "n(clean)", "acc(clean)", "Δ"]
    rows = []
    for effort in efforts:
        path = run_results_path(dataset, model, effort, condition=OPEN_BOOK)
        traces_path = path.parent / f"traces_{dataset}.jsonl"
        if not traces_path.exists():
            continue
        leaked = {
            t.item_id
            for t in load_traces(traces_path)
            for hop in t.hops
            if hop.which == FULL_HOP and any(s.gold_in_snippets for s in hop.searches)
        }
        results = load_results(path)
        clean = [r for r in results if r.item_id not in leaked]
        if not results:
            continue
        acc_all = stats_for(results).acc_full
        acc_clean = stats_for(clean).acc_full if clean else float("nan")
        rows.append([
            effort, f"{len(results):,}", _pct(acc_all),
            _pct(len(leaked & {r.item_id for r in results}) / len(results)),
            f"{len(clean):,}", _pct(acc_clean), _signed(acc_clean - acc_all),
        ])
    if not rows:
        return "_No open-book traces, so no leakage gate._"
    return _md_table(headers, rows) + (
        "\n\nA rescue claim must be gated on this: search routinely returns the gold outright, so "
        "the raw open-book curve cannot be distinguished from reading answers off snippets. The "
        "clean column is not a causal estimate either — it conditions on search having FAILED, "
        "which selects the rarer items, so it bounds the rescue from below rather than measuring "
        "it."
    )


def build_report(dataset: str, model: str, backend: str = "vllm") -> str:
    """Assemble the whole markdown report for one (dataset, model)."""
    n_hops, slots = chain_shape(dataset)
    parts = [
        f"# {dataset} — {model}",
        "",
        f"{n_hops}-hop chain over {'·'.join(slots)}.",
    ]
    cells = pd.DataFrame()
    for condition in (CLOSED_BOOK, OPEN_BOOK):
        efforts = available_efforts(dataset, model, backend, condition=condition)
        if not efforts:
            continue
        parts += [f"\n## Effort ladder — {condition}", "", ladder_section(
            dataset, model, efforts, condition)]
        parts += [f"\n## Depth ladder — {condition}", "", depth_section(
            dataset, model, efforts, condition)]
        if condition == CLOSED_BOOK:
            cells = cell_frame(dataset, model, efforts, condition)
            parts += [f"\n## Factorial cells — {condition}", "", cells_section(dataset, cells)]
            parts += ["\n## Continuous popularity regression", "",
                      regression_section(dataset, model, efforts[-1], condition)]
    parts += ["\n## Power", "", power_section(cells)]
    open_efforts = available_efforts(dataset, model, backend, condition=OPEN_BOOK)
    parts += ["\n## Open-book leakage gate", "", leakage_section(dataset, model, open_efforts)]
    return "\n".join(parts) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", choices=["vllm", "openai"], default="vllm")
    ap.add_argument("--out", type=Path, default=None, help="override the markdown path")
    args = ap.parse_args()

    text = build_report(args.dataset, args.model, args.backend)
    name = f"report_{args.dataset}__{model_tag(args.model)}.md"
    # Model level rather than a condition dir, since the report reads both ladders.
    out = args.out or figure_dir(args.dataset, args.model) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
