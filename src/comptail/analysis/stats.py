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


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Point estimate + Wilson 95% CI (lo, hi) for a binomial rate."""
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def log_bins(x: np.ndarray, n: int = 12) -> np.ndarray:
    """`n` log-spaced bin edges spanning the nonzero range of `x`."""
    nz = x[x > 0]
    lo, hi = np.log10(nz.min()), np.log10(nz.max())
    return np.logspace(lo, hi, n + 1)


def decade_bins(x: np.ndarray) -> np.ndarray:
    """Bin edges on the log ticks (..., 10^1, 10^2, ...) spanning the nonzero range of `x`."""
    nz = x[x > 0]
    lo = int(np.floor(np.log10(nz.min())))
    hi = int(np.floor(np.log10(nz.max()))) + 1  # one past the top decade, so its items land in it
    return np.logspace(lo, hi, hi - lo + 1)


def binned_counts(x: np.ndarray, ok: np.ndarray, bins: np.ndarray):
    """Per-bin (geometric center, n, k) over the nonzero entries of `x`, skipping empty bins."""
    mask = x > 0
    x, ok = x[mask], ok[mask].astype(float)
    idx = np.digitize(x, bins) - 1
    centers, counts, hits = [], [], []
    for b in range(len(bins) - 1):
        sel = idx == b
        n = int(sel.sum())
        if n == 0:
            continue
        centers.append(np.sqrt(bins[b] * bins[b + 1]))  # geometric center
        counts.append(n)
        hits.append(int(ok[sel].sum()))
    return np.array(centers), np.array(counts), np.array(hits)


def binned_rate(freq: np.ndarray, correct: np.ndarray, bins: np.ndarray):
    """Per-bin accuracy of `correct` (0/1) against `freq`, as (centers, rate, lo, hi, n) with Wilson
    bounds.
    """
    centers, counts, hits = binned_counts(freq, correct, bins)
    rates = [wilson(int(k), int(n)) for k, n in zip(hits, counts, strict=True)]
    return (centers, np.array([r[0] for r in rates]), np.array([r[1] for r in rates]),
            np.array([r[2] for r in rates]), counts)


def chance_corrected(acc: float, floor: float) -> float:
    """Accuracy rescaled so a pure guesser scores 0 and a perfect answerer still scores 1."""
    if not 0.0 <= floor < 1.0:
        raise ValueError(f"a guessing floor must be in [0, 1), got {floor}")
    return (acc - floor) / (1.0 - floor)


def mde_two_proportions(n: int, p: float = 0.3, power: float = 0.8, alpha: float = 0.05) -> float:
    """The smallest accuracy gap two equal cells of `n` items can resolve, which is what a per-cell
    count buys.
    """
    if n <= 0:
        return float("nan")
    # 1.959964 and 0.8416212 are the two-sided alpha=0.05 and one-sided power=0.8 normal quantiles.
    z_a = 1.959964 if alpha == 0.05 else float(_norm_ppf(1 - alpha / 2))
    z_b = 0.8416212 if power == 0.8 else float(_norm_ppf(power))
    return float((z_a + z_b) * np.sqrt(2 * p * (1 - p) / n))


def _norm_ppf(q: float) -> float:
    """Standard-normal quantile, imported lazily so this module stays offline-importable."""
    from scipy.stats import norm

    return float(norm.ppf(q))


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
    df: Any, outcome: str = "correct_full", axes: tuple[str, ...] = AXES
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
    df: Any, outcome: str = "correct_full", axes: tuple[str, ...] = AXES
) -> dict[str, float]:
    """Spearman rho of ``outcome`` against each popularity axis *alone*, unadjusted — use the
    regression for attribution.
    """
    from scipy.stats import spearmanr  # local import: keep module offline-importable

    y = df[outcome].to_numpy(dtype=float)
    return {ax: float(spearmanr(_log10(df[ax].to_numpy()), y).statistic) for ax in axes}
