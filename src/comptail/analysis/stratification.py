"""Two-level factorial stratification over one popularity axis per chain node, each level a QUARTILE
of the pool, so a multi-axis regression can attribute the accuracy discount to a particular node;
reads only the pageview axes, never the eval outcome.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from comptail.data.naming import DEFAULT_DATASET
from comptail.data.paths import freq_table_path, items_path, variant_freq_base, variant_items_path
from comptail.freq.pvtable import leg_axes, node_axes

# The three popularity axes and the two per-axis levels of the factorial.
AXES = ("pv_head", "pv_bridge", "pv_answer")
LEVELS = ("tail", "dense")

# `tail` is the bottom quarter of an axis and `dense` is the whole remainder, so the levels are
# asymmetric on purpose and no item is dropped — see "Conventions & gotchas".
TAIL_Q = 0.25
# Raising this above TAIL_Q cuts an extreme-quartile design instead, sharpening the contrast at the
# price of discarding everything between the two cuts.
DENSE_Q = TAIL_Q
# The level an item takes when it falls between the two cuts; unreachable while DENSE_Q == TAIL_Q.
MID = "mid"
# Below this many items in the smallest cell a factorial is not worth writing.
MIN_CELL = 50


def axes_for(df: pd.DataFrame) -> tuple[str, ...]:
    """The factorial's axes: one per LEG on a parallel table, else one per measurable node on an
    N-hop one, else head/bridge/answer.

    A parallel pool stratifies by leg rather than by node because 2**nodes is a design no pool can
    fill — see "Conventions & gotchas".
    """
    return tuple(leg_axes(df)) or tuple(node_axes(df)) or AXES


def quantile_bounds(values: np.ndarray, quantiles: tuple[float, float] = (TAIL_Q, DENSE_Q)):
    """The ``(tail, dense)`` cut points for one axis, as a quantile pair over the whole pool."""
    v = values.astype(float)
    return float(np.quantile(v, quantiles[0])), float(np.quantile(v, quantiles[1]))


def split_levels(values: np.ndarray, bounds: tuple[float, float] | None = None) -> np.ndarray:
    """Popularity level per value: ``tail`` at or below the lower cut, ``dense`` at or above the
    upper one, ``mid`` in between — and by default the two cuts coincide, so every item takes a
    level.
    """
    v = values.astype(float)
    lo, hi = quantile_bounds(v) if bounds is None else bounds
    return np.where(v <= lo, "tail", np.where(v >= hi, "dense", MID))


def _scenario_code(levels: dict[str, str], axes: tuple[str, ...]) -> str:
    """``{pv_head:'tail', pv_bridge:'dense', pv_answer:'tail'}`` -> ``'tdt'``, in axis order."""
    return "".join(levels[ax][0] for ax in axes)


def in_design(df: pd.DataFrame) -> pd.Series:
    """Rows the factorial can use, i.e. those in an extreme quartile on EVERY axis."""
    return ~df["scenario"].str.contains(MID[0])


def assign_scenarios(
    df: pd.DataFrame,
    axes: tuple[str, ...] | None = None,
    thresholds: dict[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Tag each row with one ``lvl_{node}`` per axis and a ``scenario`` cell id, whose ``m`` letters
    mark the axes on which the row is in neither quartile.
    """
    axes = axes or axes_for(df)
    thresholds = thresholds or {}
    out = df.copy()
    levels_by_axis: dict[str, np.ndarray] = {}
    for ax in axes:
        lv = split_levels(out[ax].to_numpy(), thresholds.get(ax))
        levels_by_axis[ax] = lv
        out[f"lvl_{ax.removeprefix('pv_')}"] = lv
    out["scenario"] = [
        _scenario_code({ax: levels_by_axis[ax][i] for ax in axes}, axes) for i in range(len(out))
    ]
    return out


def scenario_counts(df: pd.DataFrame, axes: tuple[str, ...] | None = None) -> dict[str, int]:
    """Count of items in each of the ``2**len(axes)`` scenario cells, ``ttt``..``ddd``."""
    counts = df["scenario"].value_counts().to_dict()
    return {code: int(counts.get(code, 0)) for code in all_scenarios(axes or axes_for(df))}


def all_scenarios(axes: tuple[str, ...] = AXES) -> list[str]:
    """The 2**len(axes) scenario codes in a stable order (``ttt`` .. ``ddd``)."""
    codes = [""]
    for _ in axes:
        codes = [c + lv[0] for c in codes for lv in LEVELS]
    return codes


def axis_correlations(
    df: pd.DataFrame, axes: tuple[str, ...] | None = None
) -> pd.DataFrame:
    """Pairwise Pearson correlation of ``log10`` popularity across the axes, where high off-
    diagonals
    warn of under-populated cells.
    """
    axes = axes or axes_for(df)
    logs = {ax: np.log10(np.maximum(df[ax].to_numpy(float), 1.0)) for ax in axes}
    return pd.DataFrame(logs).corr()


def stratified_sample(
    df: pd.DataFrame,
    axes: tuple[str, ...] | None = None,
    thresholds: dict[str, tuple[float, float]] | None = None,
    per_cell: int | None = None,
    target: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Sample ~uniformly across the scenario cells, capped at ``per_cell`` (or ``target`` split over
    the cells), after dropping every row that is mid-range on any axis.
    """
    axes = axes or axes_for(df)
    tagged = assign_scenarios(df, axes=axes, thresholds=thresholds)
    tagged = tagged[in_design(tagged)]
    n_cells = 2 ** len(axes)
    if per_cell is None:
        per_cell = -(-target // n_cells) if target else len(df)
    parts = [
        grp.sample(n=min(per_cell, len(grp)), random_state=seed)
        for _, grp in tagged.groupby("scenario", sort=True)
    ]
    return pd.concat(parts) if parts else tagged.iloc[:0]


# --- CLI -----------------------------------------------------------------------
def _print_cells(label: str, df: pd.DataFrame, axes: tuple[str, ...]) -> None:
    counts = scenario_counts(df, axes)
    bars = "  ".join(f"{code}:{counts[code]}" for code in all_scenarios(axes))
    codes = ",".join(ax.removeprefix("pv_")[0] for ax in axes)
    print(f"  {label:7s} ({codes}  t=tail d=dense): {bars}")


def stratify(
    dataset: str,
    per_cell: int | None,
    target: int,
    seed: int,
    balance: bool = False,
    out_suffix: str = "stratified",
    min_cell: int = MIN_CELL,
    quantiles: tuple[float, float] = (TAIL_Q, DENSE_Q),
) -> None:
    freq = pd.read_parquet(freq_table_path(dataset, "parquet"))
    axes = axes_for(freq)
    n_cells = 2 ** len(axes)
    thresholds = {ax: quantile_bounds(freq[ax].to_numpy(), quantiles) for ax in axes}

    corr = axis_correlations(freq, axes)
    tagged = assign_scenarios(freq, axes=axes, thresholds=thresholds)
    designed = tagged[in_design(tagged)]
    # --balance picks the largest per_cell that still yields a fully orthogonal design.
    if balance:
        per_cell = min(scenario_counts(designed, axes).values())

    print(f"[{dataset}] pool n={len(freq)}; factorial on {' x '.join(axes)} "
          f"(per_cell={per_cell or target // n_cells}"
          f"{' [balanced to smallest cell]' if balance else ''}, seed={seed})")
    tail_dense = (
        f"tail = the bottom {quantiles[0]:.0%} of each axis, dense = the remaining "
        f"{1 - quantiles[0]:.0%}"
        if quantiles[0] == quantiles[1]
        else f"tail = the bottom {quantiles[0]:.0%}, dense = the top {1 - quantiles[1]:.0%}"
    )
    print(f"  {tail_dense}, so {len(designed)}/{len(freq)} rows "
          f"({len(designed) / max(len(freq), 1):.1%}) take a level on every axis")
    print("  log-popularity axis correlations (want low off-diagonal):")
    print("    " + corr.round(2).to_string().replace("\n", "\n    "))
    _print_cells("before", designed, axes)

    smallest = min(scenario_counts(designed, axes).values())
    if smallest < min_cell:
        raise SystemExit(
            f"[{dataset}] REFUSING to write: the smallest design cell holds {smallest} items "
            f"(< --min-cell {min_cell}). The all-tail corner needs an item in the bottom "
            f"{quantiles[0]:.0%} of every axis at once, which this pool is too small or too "
            "correlated to supply — read it with the continuous regression in analysis/stats.py "
            "instead."
        )

    kept = stratified_sample(freq, axes=axes, thresholds=thresholds, per_cell=per_cell,
                             target=target, seed=seed)
    _print_cells("after", kept, axes)

    out_freq = variant_freq_base(dataset, out_suffix, create=True)
    kept.to_parquet(out_freq.with_suffix(".parquet"), index=False)
    kept.to_csv(out_freq.with_suffix(".csv"), index=False)

    keep_ids = set(kept.item_id)
    src = items_path(dataset)
    out = variant_items_path(dataset, out_suffix, create=True)
    n_written = 0
    with src.open() as fin, out.open("w") as fout:
        for line in fin:
            if line.strip() and json.loads(line)["item_id"] in keep_ids:
                fout.write(line)
                n_written += 1

    print(f"[{dataset}] kept {len(kept)}/{len(freq)} -> {out.name} "
          f"(items_written={n_written})")
    if n_written != len(kept):
        print(f"  WARNING: {len(kept) - n_written} kept ids missing from {src.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--per-cell", type=int, default=None,
                    help="cap rows per scenario cell (default: target // 2**n_axes)")
    ap.add_argument("--target", type=int, default=2000, help="total target when --per-cell unset")
    ap.add_argument("--balance", action="store_true",
                    help="set per_cell to the smallest occupied cell -> a fully "
                         "orthogonal design at the max size the pool supports "
                         "(overrides --per-cell / --target)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-suffix", default="stratified",
                    help="name the outputs items_{suffix}.jsonl inside the pool dir, so a "
                         "nested subsample does not overwrite the pool it came from")
    ap.add_argument("--min-cell", type=int, default=MIN_CELL,
                    help="refuse to write a design whose smallest cell is under this")
    ap.add_argument("--tail-q", type=float, default=TAIL_Q,
                    help="quantile below which an axis counts as long-tail")
    ap.add_argument("--dense-q", type=float, default=DENSE_Q,
                    help="quantile above which it counts as dense; equal to --tail-q keeps every "
                         "item, raising it drops everything between the two cuts")
    args = ap.parse_args()
    stratify(args.dataset, args.per_cell, args.target, args.seed, balance=args.balance,
             out_suffix=args.out_suffix, min_cell=args.min_cell,
             quantiles=(args.tail_q, args.dense_q))


if __name__ == "__main__":
    main()
