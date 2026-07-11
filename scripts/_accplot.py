"""Shared helpers for the accuracy-vs-frequency figures.

Kept next to the plot scripts (imported as `_accplot` when a script is run from
the repo root). Centralizes the binning, Wilson interval, and palette so the four
figures stay visually consistent with the existing `plot_*` scripts.
"""

from __future__ import annotations

import numpy as np

# Deep palette, matching the existing freq figures.
COL_HEAD = "#4C72B0"    # blue
COL_BRIDGE = "#DD8452"  # orange
COL_ANSWER = "#55A868"  # green
COL_LONGTAIL = "#C44E52"  # red — the rare-answer group
COL_DENSE = "#4C72B0"     # blue — the common-answer group
FREQ_COLORS = {"f_head": COL_HEAD, "f_bridge": COL_BRIDGE, "f_answer": COL_ANSWER}


def log_bins(x: np.ndarray, n: int = 12) -> np.ndarray:
    """`n` log-spaced bin edges spanning the nonzero range of `x`."""
    nz = x[x > 0]
    lo, hi = np.log10(nz.min()), np.log10(nz.max())
    return np.logspace(lo, hi, n + 1)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Point estimate + Wilson 95% CI (lo, hi) for a binomial rate."""
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def binned_rate(freq: np.ndarray, correct: np.ndarray, bins: np.ndarray):
    """Per-bin accuracy of `correct` (0/1) against `freq`.

    Returns (centers, rate, lo, hi, n) over bins with at least one item; `lo`/`hi`
    are Wilson bounds. Zero-frequency items are dropped (log axis).
    """
    mask = freq > 0
    freq, correct = freq[mask], correct[mask].astype(float)
    idx = np.digitize(freq, bins) - 1
    centers, rate, lo, hi, counts = [], [], [], [], []
    for b in range(len(bins) - 1):
        sel = idx == b
        n = int(sel.sum())
        if n == 0:
            continue
        p, clo, chi = wilson(int(correct[sel].sum()), n)
        centers.append(np.sqrt(bins[b] * bins[b + 1]))  # geometric center
        rate.append(p)
        lo.append(clo)
        hi.append(chi)
        counts.append(n)
    return (np.array(centers), np.array(rate), np.array(lo), np.array(hi), np.array(counts))


def yerr(rate: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Asymmetric error-bar array for matplotlib from point/lo/hi.

    The Wilson interval is centered on a shifted estimate, so the raw rate p can
    sit a hair outside [lo, hi]; clamp the whisker at 0 so matplotlib accepts it.
    """
    return np.clip(np.vstack([rate - lo, hi - rate]), 0, None)


DATASET_LABEL = {
    "2wiki": "2WikiMultihopQA",
    "musique": "MuSiQue",
    "wd_advisor": "Templated: advisor-of-author",
    "wd_advisor_stratified": "Templated: advisor-of-author (factorial)",
    "wd_birthplace": "Templated: birthplace-of-author",
    "wd_birthplace_stratified": "Templated: birthplace-of-author (factorial)",
}

# Per-dataset single-hop legend labels: (acc_A label, acc_B label). The two hops
# are dataset-specific (advisor vs. birthplace second hop), so the accuracy figure
# must name them from here rather than hardcoding one dataset's wording.
_ADVISOR_HOPS = ("acc_A (work→author)", "acc_B (author→advisor)")
_BIRTHPLACE_HOPS = ("acc_A (work→author)", "acc_B (author→birthplace)")
HOP_LABELS = {
    "wd_advisor": _ADVISOR_HOPS,
    "wd_advisor_stratified": _ADVISOR_HOPS,
    "wd_birthplace": _BIRTHPLACE_HOPS,
    "wd_birthplace_stratified": _BIRTHPLACE_HOPS,
}
DEFAULT_HOPS = ("acc_A (hop A)", "acc_B (hop B)")
