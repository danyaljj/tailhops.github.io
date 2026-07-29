"""2x2x2 factorial stratification over the three popularity axes, so a multi-axis regression can
attribute the accuracy discount to head, bridge, or answer; reads only the pageview axes, never the
eval outcome.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from comptail.config import DATA_DIR

# The three popularity axes and the two per-axis levels of the factorial.
AXES = ("pv_head", "pv_bridge", "pv_answer")
LEVELS = ("tail", "dense")
# One-letter axis codes, in head/bridge/answer order, for the compact scenario id.
_AXIS_CODE = {"pv_head": "h", "pv_bridge": "b", "pv_answer": "a"}


def split_levels(values: np.ndarray, threshold: float | None = None) -> np.ndarray:
    """Binary popularity level per value: ``dense`` if ``>= threshold`` else ``tail`` (default: the
    median).
    """
    v = values.astype(float)
    if threshold is None:
        threshold = float(np.median(v))
    return np.where(v >= threshold, "dense", "tail")


def _scenario_code(levels: dict[str, str]) -> str:
    """``{pv_head:'tail', pv_bridge:'dense', pv_answer:'tail'}`` -> ``'tdt'``, in head/bridge/answer
    order.
    """
    return "".join(levels[ax][0] for ax in AXES)


def assign_scenarios(
    df: pd.DataFrame,
    axes: tuple[str, ...] = AXES,
    thresholds: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Tag each row with ``lvl_head``/``lvl_bridge``/``lvl_answer`` and a 3-letter ``scenario`` cell
    id.
    """
    thresholds = thresholds or {}
    out = df.copy()
    levels_by_axis: dict[str, np.ndarray] = {}
    for ax in axes:
        lv = split_levels(out[ax].to_numpy(), thresholds.get(ax))
        levels_by_axis[ax] = lv
        out[f"lvl_{ax.removeprefix('pv_')}"] = lv
    out["scenario"] = [
        _scenario_code({ax: levels_by_axis[ax][i] for ax in axes}) for i in range(len(out))
    ]
    return out


def scenario_counts(df: pd.DataFrame) -> dict[str, int]:
    """Count of items in each of the (up to 8) scenario cells, ``ttt``..``ddd``."""
    counts = df["scenario"].value_counts().to_dict()
    return {code: int(counts.get(code, 0)) for code in all_scenarios()}


def all_scenarios(axes: tuple[str, ...] = AXES) -> list[str]:
    """The 2**len(axes) scenario codes in a stable order (``ttt`` .. ``ddd``)."""
    codes = [""]
    for _ in axes:
        codes = [c + lv[0] for c in codes for lv in LEVELS]
    return codes


def axis_correlations(
    df: pd.DataFrame, axes: tuple[str, ...] = AXES
) -> pd.DataFrame:
    """Pairwise Pearson correlation of ``log10`` popularity across the axes, where high off-
    diagonals
    warn of under-populated cells.
    """
    logs = {ax: np.log10(np.maximum(df[ax].to_numpy(float), 1.0)) for ax in axes}
    return pd.DataFrame(logs).corr()


def stratified_sample(
    df: pd.DataFrame,
    axes: tuple[str, ...] = AXES,
    thresholds: dict[str, float] | None = None,
    per_cell: int | None = None,
    target: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Sample ~uniformly across the scenario cells, capped at ``per_cell`` (or ``target`` split over
    the cells).
    """
    tagged = assign_scenarios(df, axes=axes, thresholds=thresholds)
    n_cells = 2 ** len(axes)
    if per_cell is None:
        per_cell = -(-target // n_cells) if target else len(df)
    parts = [
        grp.sample(n=min(per_cell, len(grp)), random_state=seed)
        for _, grp in tagged.groupby("scenario", sort=True)
    ]
    return pd.concat(parts) if parts else tagged.iloc[:0]


# --- CLI -----------------------------------------------------------------------
def _print_cells(label: str, df: pd.DataFrame) -> None:
    counts = scenario_counts(df)
    bars = "  ".join(f"{code}:{counts[code]}" for code in all_scenarios())
    print(f"  {label:7s} (h,b,a  t=tail d=dense): {bars}")


def stratify(
    dataset: str, per_cell: int | None, target: int, seed: int, balance: bool = False
) -> None:
    data = Path(DATA_DIR)
    freq = pd.read_parquet(data / f"freq_table_{dataset}.parquet")

    corr = axis_correlations(freq)
    tagged = assign_scenarios(freq)
    # --balance picks the largest per_cell that still yields a fully orthogonal design.
    if balance:
        per_cell = min(scenario_counts(tagged).values())

    print(f"[{dataset}] pool n={len(freq)}; factorial on pv_head x pv_bridge x pv_answer "
          f"(per_cell={per_cell or target // 8}{' [balanced to smallest cell]' if balance else ''}"
          f", seed={seed})")
    print("  log-popularity axis correlations (want low off-diagonal):")
    print("    " + corr.round(2).to_string().replace("\n", "\n    "))
    _print_cells("before", tagged)

    kept = stratified_sample(freq, per_cell=per_cell, target=target, seed=seed)
    _print_cells("after", kept)

    kept.to_parquet(data / f"freq_table_{dataset}_stratified.parquet", index=False)
    kept.to_csv(data / f"freq_table_{dataset}_stratified.csv", index=False)

    keep_ids = set(kept.item_id)
    src = data / f"items_{dataset}.jsonl"
    out = data / f"items_{dataset}_stratified.jsonl"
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
    ap.add_argument("--dataset", default="wd_birthplace")
    ap.add_argument("--per-cell", type=int, default=None,
                    help="cap rows per scenario cell (default: target // 8)")
    ap.add_argument("--target", type=int, default=2000, help="total target when --per-cell unset")
    ap.add_argument("--balance", action="store_true",
                    help="set per_cell to the smallest occupied cell -> a fully "
                         "orthogonal design at the max size the pool supports "
                         "(overrides --per-cell / --target)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    stratify(args.dataset, args.per_cell, args.target, args.seed, balance=args.balance)


if __name__ == "__main__":
    main()
