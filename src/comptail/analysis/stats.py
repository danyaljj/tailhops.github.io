"""Pure-NumPy correlations and multi-axis regressions that answer which entity's rareness drives the
accuracy discount.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

AXES = ("pv_head", "pv_bridge", "pv_answer")


def _log10(x: np.ndarray) -> np.ndarray:
    """``log10`` with a floor of 1 so zero-pageview entities map to 0, not -inf."""
    return np.log10(np.maximum(np.asarray(x, dtype=float), 1.0))


@dataclass(frozen=True)
class OLSResult:
    """Ordinary-least-squares fit with per-term standard errors and t-values."""

    names: list[str]
    coef: np.ndarray
    se: np.ndarray
    tvalue: np.ndarray
    r2: float
    n: int

    def term(self, name: str) -> dict[str, float]:
        """The estimate for one term: ``{coef, se, t}`` (raises if absent)."""
        i = self.names.index(name)
        return {"coef": float(self.coef[i]), "se": float(self.se[i]), "t": float(self.tvalue[i])}

    def as_dict(self) -> dict[str, dict[str, float]]:
        return {name: self.term(name) for name in self.names}


def ols(y: np.ndarray, X: np.ndarray, names: list[str]) -> OLSResult:
    """Closed-form OLS of ``y`` on design ``X`` (intercept column included), with classical standard
    errors.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    # lstsq's minimum-norm solution keeps fitted values valid under perfect collinearity.
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    # pinv(X'X) is the (pseudo-)inverse used for the classical SE formula.
    xtx_inv = np.linalg.pinv(X.T @ X)
    resid = y - X @ coef
    dof = max(n - p, 1)
    sigma2 = float(resid @ resid) / dof
    se = np.sqrt(np.maximum(np.diag(xtx_inv) * sigma2, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        tvalue = np.where(se > 0, coef / se, 0.0)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else 0.0
    return OLSResult(names=list(names), coef=coef, se=se, tvalue=tvalue, r2=r2, n=n)


def popularity_regression(
    df: Any, outcome: str = "correct_2hop", axes: tuple[str, ...] = AXES
) -> OLSResult:
    """OLS of ``outcome ~ 1 + log pv_head + log pv_bridge + log pv_answer``, isolating each axis's
    effect.
    """
    y = df[outcome].to_numpy(dtype=float)
    cols = [np.ones(len(y))] + [_log10(df[ax].to_numpy()) for ax in axes]
    X = np.column_stack(cols)
    names = ["const"] + [f"log_{ax}" for ax in axes]
    return ols(y, X, names)


def popularity_localization(
    df: Any, outcome: str = "correct_2hop", axes: tuple[str, ...] = AXES
) -> dict[str, float]:
    """Spearman rho of ``outcome`` against each popularity axis *alone*, unadjusted — use the
    regression for attribution.
    """
    from scipy.stats import spearmanr  # local import: keep module offline-importable

    y = df[outcome].to_numpy(dtype=float)
    return {ax: float(spearmanr(_log10(df[ax].to_numpy()), y).statistic) for ax in axes}
