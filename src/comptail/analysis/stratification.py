"""Factorial scenario stratification over the three popularity axes.

The thesis needs to separate *which* entity's rareness drives an accuracy
discount — head, bridge, or answer. A single 1-D balance on ``pv_answer`` can't:
if the head never varies you can never tell an answer effect from a head effect.
So instead of *balancing*, we build a **2x2x2 factorial**: each of
``pv_head / pv_bridge / pv_answer`` is split into two levels (``tail`` vs
``dense``) and every item lands in one of **8 scenario cells** — from all-tail
``ttt`` to all-dense ``ddd``. Sampling ~uniformly across the occupied cells gives
each entity role coverage at both tail and dense while decorrelating the axes as
far as the natural pool allows, so a multi-axis regression (``analysis/stats.py``)
can attribute the discount.

This is a **post-freq** selection step (mirrors ``filter_longtail.py``): it reads
only the pageview axes, never the eval outcome, so the rareness/outcome
instruments stay separate. Pure and deterministic (fixed ``seed``), unit-testable
without I/O.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# The three popularity axes and the two per-axis levels of the factorial.
AXES = ("pv_head", "pv_bridge", "pv_answer")
LEVELS = ("tail", "dense")
# One-letter axis codes, in head/bridge/answer order, for the compact scenario id.
_AXIS_CODE = {"pv_head": "h", "pv_bridge": "b", "pv_answer": "a"}


def split_levels(values: np.ndarray, threshold: float | None = None) -> np.ndarray:
    """Binary popularity level per value: ``dense`` if ``>= threshold`` else ``tail``.

    The default ``threshold`` is the median of the values, so the split is
    balanced *marginally* on this axis (the joint cells may still be uneven where
    the axes correlate — that's what the scenario counts report). A split is made
    on the raw counts; being monotonic it is identical to splitting ``log`` counts.
    """
    v = values.astype(float)
    if threshold is None:
        threshold = float(np.median(v))
    return np.where(v >= threshold, "dense", "tail")


def _scenario_code(levels: dict[str, str]) -> str:
    """``{pv_head:'tail', pv_bridge:'dense', pv_answer:'tail'}`` -> ``'tdt'``.

    Three letters in head/bridge/answer order, each ``t`` (tail) or ``d`` (dense).
    """
    return "".join(levels[ax][0] for ax in AXES)


def assign_scenarios(
    df: pd.DataFrame,
    axes: tuple[str, ...] = AXES,
    thresholds: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Tag each row with its per-axis level columns and a ``scenario`` cell id.

    Adds ``lvl_head/lvl_bridge/lvl_answer`` (``tail``/``dense``) and ``scenario``
    (a 3-letter code like ``tdt``). ``thresholds`` overrides the per-axis median
    split (e.g. a fixed pageview cut); missing axes fall back to the median.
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
    """Pairwise Pearson correlation of ``log10`` popularity across the axes.

    High off-diagonal values warn that the axes are hard to separate (e.g. famous
    works skew toward famous authors), so a scenario cell may be under-populated.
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
    """Sample ~uniformly across the scenario cells (equal n per occupied cell).

    ``per_cell`` caps each cell; if unset it is derived from ``target`` split over
    the ``2**len(axes)`` cells (default ``target`` gives all rows when neither is
    set). A cell with fewer rows contributes all of them. The returned frame keeps
    the ``lvl_*`` / ``scenario`` columns; row order is by scenario then original.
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
