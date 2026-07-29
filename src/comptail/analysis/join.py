"""The join: the ONLY module touching both instruments, merging the frozen `freq` table and `eval`
results on `item_id`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from comptail.analysis.penalty import item_penalty
from comptail.config import DATA_DIR

# Long-tail = rare answer at a common-enough head; dense is the common-answer mirror.
_Q_LOW = 0.25
_Q_HIGH = 0.75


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
        results_path = data_dir / f"results_{dataset}.jsonl"
    results_path = Path(results_path)
    freq = pd.read_csv(data_dir / f"freq_table_{dataset}.csv")
    results = pd.read_json(results_path, lines=True)

    df = freq.merge(results, on="item_id", how="inner", suffixes=("", "_res"))
    if df.empty:
        raise ValueError(
            f"no overlapping item_ids between freq_table_{dataset}.csv and "
            f"{results_path.name} — did the eval run write results?"
        )

    df["penalty"] = [
        item_penalty(t, a, b)
        for t, a, b in zip(df.correct_2hop, df.correct_a, df.correct_b, strict=True)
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
