"""Correlations and regressions for the hypotheses.

The templated datasets sweep *all three* popularity axes (head, bridge, answer),
so the central question — *which entity's rareness drives the accuracy discount?*
— is answered by a **multi-axis regression**: regress the outcome on
``log pv_head + log pv_bridge + log pv_answer`` together and read the coefficient
on each axis with the other two partialled out. A large, negative ``pv_answer``
coefficient (head/bridge held fixed) is the evidence that a long-tail *answer*, not
a rare bridge or head, causes the drop.

  * :func:`popularity_localization` — Spearman rho of accuracy vs each axis alone
    (descriptive; a rare-answer effect also shows here but is not yet isolated).
  * :func:`popularity_regression` — the OLS that isolates each axis.

Pure NumPy OLS (exact closed-form SEs), so the default suite tests it offline with
no statsmodels/scipy import at module load.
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
    """Closed-form OLS of ``y`` on design ``X`` (intercept column included in ``X``).

    ``names`` labels ``X``'s columns. Standard errors use the classical
    ``sigma^2 (X'X)^-1`` with ``sigma^2`` the unbiased residual variance; a
    singular ``X'X`` (perfect collinearity) falls back to the pseudo-inverse.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    # lstsq gives the minimum-norm solution, so perfect collinearity yields valid
    # fitted values instead of the garbage a near-singular `inv` would return.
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
    """OLS: ``outcome ~ 1 + log pv_head + log pv_bridge + log pv_answer``.

    The coefficient on ``log_pv_answer`` (with head/bridge in the model) is the
    isolated answer-popularity effect — the attribution the thesis needs. Works for
    any 0/1 outcome column (``correct_2hop``) or the continuous ``penalty``.
    """
    y = df[outcome].to_numpy(dtype=float)
    cols = [np.ones(len(y))] + [_log10(df[ax].to_numpy()) for ax in axes]
    X = np.column_stack(cols)
    names = ["const"] + [f"log_{ax}" for ax in axes]
    return ols(y, X, names)


def popularity_localization(
    df: Any, outcome: str = "correct_2hop", axes: tuple[str, ...] = AXES
) -> dict[str, float]:
    """Spearman rho of ``outcome`` against each popularity axis *alone*.

    Descriptive companion to the regression: {"pv_head": rho, ...}. Unlike the
    regression these are *not* mutually adjusted, so a rare-answer effect can leak
    into a correlated bridge/head axis — use the regression for attribution.
    """
    from scipy.stats import spearmanr  # local import: keep module offline-importable

    y = df[outcome].to_numpy(dtype=float)
    return {ax: float(spearmanr(_log10(df[ax].to_numpy()), y).statistic) for ax in axes}
