"""The join: the ONLY module touching both instruments, merging the frozen `freq` table and `eval`
results on `item_id`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from comptail.analysis.penalty import (
    item_penalty,
    item_penalty_marginal,
    item_penalty_over_legs,
)
from comptail.config import DATA_DIR
from comptail.data import is_graph_dataset
from comptail.data.paths import freq_table_path
from comptail.data.paths import results_path as pool_results
from comptail.freq.pvtable import add_canonical_axes, add_geomean_axis

# Long-tail = rare answer at a common-enough head; dense is the common-answer mirror.
_Q_LOW = 0.25
_Q_HIGH = 0.75


def _chain_marginal(full: bool, prefixes: Sequence[bool], last: bool) -> float:
    """A chain holds only its LONGEST prefix as fact, where a parallel item holds every leg."""
    return item_penalty_marginal(full, prefixes[-1], last)


def load_merged(
    dataset: str,
    data_dir: str | Path = DATA_DIR,
    results_path: str | Path | None = None,
) -> pd.DataFrame:
    """Merge the frozen frequency table and eval results into one row per evaluated item, plus
    the per-item `penalty` and the `is_longtail` / `is_dense` masks.
    """
    data_dir = Path(data_dir)
    if results_path is None:
        results_path = pool_results(dataset, root=data_dir)
    results_path = Path(results_path)
    # An N-hop table gains the canonical axes here, so every figure downstream reads one shape.
    table = pd.read_csv(freq_table_path(dataset, root=data_dir))
    freq = add_geomean_axis(add_canonical_axes(table))
    results = pd.read_json(results_path, lines=True)

    df = freq.merge(results, on="item_id", how="inner", suffixes=("", "_res"))
    if df.empty:
        raise ValueError(
            f"no overlapping item_ids between {freq_table_path(dataset).name} and "
            f"{results_path.name} — did the eval run write results?"
        )

    # The penalty is against the product over every hop, at any chain length.
    df["penalty"] = [
        item_penalty(t, hops)
        for t, hops in zip(df.correct_full, df.correct_hops, strict=True)
    ]
    if "correct_prefixes" in df.columns:
        # Isolates the last composition step, which is the combination itself on a parallel pool
        # and the last hop on a chain.
        marginal = item_penalty_over_legs if is_graph_dataset(dataset) else _chain_marginal
        df["penalty_marginal"] = [
            marginal(t, p, h[-1]) if len(p) else float("nan")
            for t, p, h in zip(df.correct_full, df.correct_prefixes, df.correct_hops, strict=True)
        ]
    df["is_longtail"], df["is_dense"] = _longtail_dense(df)
    return df


def _longtail_dense(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    # Prefer the explicit pv_* columns, falling back to the generic f_* mirror.
    answer = df.pv_answer if "pv_answer" in df.columns else df.f_answer
    head = df.pv_head if "pv_head" in df.columns else df.f_head
    ans_lo = answer.quantile(_Q_LOW)
    ans_hi = answer.quantile(_Q_HIGH)
    head_lo = head.quantile(_Q_LOW)
    is_longtail = (answer <= ans_lo) & (head > head_lo)
    is_dense = (answer >= ans_hi) & (head > head_lo)
    return is_longtail, is_dense
