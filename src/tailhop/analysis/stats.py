"""The confidence interval every accuracy in the paper is reported with."""

from __future__ import annotations

import math


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """The share `k / n` with its 95% Wilson score interval, as (share, low, high)."""
    if n == 0:
        return math.nan, math.nan, math.nan
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # Rounding can put a bound a hair past the share at 0 or n, so each is clamped to it.
    return p, min(p, max(0.0, center - half)), max(p, min(1.0, center + half))
