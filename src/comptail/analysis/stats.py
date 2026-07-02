"""Correlations and regressions for the hypotheses.

  * H1  — Spearman(accuracy, f(bridge)) vs. f(head)/f(answer); bridge should win.
  * H2a — penalty vs. assoc.
  * H2b — penalty vs. f(bridge) with assoc held fixed (the novel claim), via a
          regression that includes assoc as a covariate.

STATUS: stub. Implement on top of scipy.stats / statsmodels over the merged
frequency+results dataframe.
"""

from __future__ import annotations

from typing import Any


def spearman_bridge_localization(df: Any) -> dict[str, float]:
    """Spearman rho of 2-hop accuracy against f(head), f(bridge), f(answer).

    Returns {"head": rho, "bridge": rho, "answer": rho}. H1 predicts |bridge|
    is the strongest.
    """
    raise NotImplementedError


def penalty_regression(df: Any) -> Any:
    """OLS/logistic: penalty ~ log f(bridge) + assoc (+ controls).

    The coefficient on log f(bridge) *with assoc in the model* is the H2(b)
    test — bridge rarity at fixed attestation. Restrict to the has-headroom
    region first (see `penalty.PenaltyStats.has_headroom`).
    """
    raise NotImplementedError
