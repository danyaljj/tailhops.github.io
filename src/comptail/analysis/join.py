"""The join: frequency features (from `freq`) meet item results (from `eval`).

This is the ONLY module that touches both instruments (the architectural rule);
it imports neither `freq` nor `eval` internals — just reads their frozen on-disk
artifacts (`freq_table_{ds}.csv`, `results_{ds}.jsonl`) and merges them on
`item_id`. Everything downstream (stats, plots) sits on the returned dataframe.

Adds the per-item compositional `penalty` and the long-tail / dense answer masks
(the same percentile convention as `scripts/filter_longtail.py`) so figures can
split on them without re-deriving the thresholds.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from comptail.analysis.penalty import item_penalty
from comptail.config import DATA_DIR

# Long-tail = rare answer at a common-enough head; dense = the common-answer
# mirror. Percentiles are per-dataset over the merged population.
_Q_LOW = 0.25
_Q_HIGH = 0.75


def load_merged(dataset: str, data_dir: str | Path = DATA_DIR) -> pd.DataFrame:
    """Merge the frozen frequency table and eval results for one dataset.

    Returns one row per evaluated item with the frequency columns
    (`f_head, f_bridge, f_answer, min_path_freq, ...`), the correctness booleans
    (`correct_2hop, correct_a, correct_b, conf_2hop`), the per-item `penalty`,
    and boolean masks `is_longtail` / `is_dense`.
    """
    data_dir = Path(data_dir)
    freq = pd.read_csv(data_dir / f"freq_table_{dataset}.csv")
    results = pd.read_json(data_dir / f"results_{dataset}.jsonl", lines=True)

    df = freq.merge(results, on="item_id", how="inner", suffixes=("", "_res"))
    if df.empty:
        raise ValueError(
            f"no overlapping item_ids between freq_table_{dataset}.csv and "
            f"results_{dataset}.jsonl — did the eval run write results?"
        )

    df["penalty"] = [
        item_penalty(t, a, b)
        for t, a, b in zip(df.correct_2hop, df.correct_a, df.correct_b, strict=True)
    ]
    df["is_longtail"], df["is_dense"] = _longtail_dense(df)
    return df


def _longtail_dense(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    ans_lo = df.f_answer.quantile(_Q_LOW)
    ans_hi = df.f_answer.quantile(_Q_HIGH)
    head_lo = df.f_head.quantile(_Q_LOW)
    is_longtail = (df.f_answer <= ans_lo) & (df.f_head > head_lo)
    is_dense = (df.f_answer >= ans_hi) & (df.f_head > head_lo)
    return is_longtail, is_dense
