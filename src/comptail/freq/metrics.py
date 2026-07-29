"""Frequency-derived metrics — min_path_freq and PMI-style association, as pure functions over
counts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PathFrequencies:
    """Per-item frequency features for one 2-hop chain."""

    f_head: int
    f_bridge: int
    f_answer: int
    assoc_head_bridge: float
    assoc_bridge_answer: float

    @property
    def min_path_freq(self) -> int:
        """The rarest point in the chain — the tail-depth axis for H1."""
        return min(self.f_head, self.f_bridge, self.f_answer)

    @property
    def min_assoc(self) -> float:
        """The weaker of the two links — the attestation axis for H2(a)."""
        return min(self.assoc_head_bridge, self.assoc_bridge_answer)


def pmi(
    count_x: int,
    count_y: int,
    count_xy: int,
    corpus_size: int,
    *,
    smoothing: float = 1.0,
) -> float:
    """Pointwise mutual information (log2) of two entities co-occurring; note that additive
    smoothing is frequency-regime-sensitive, so zero co-occurrence is NOT negative PMI for rare
    entities (see the tests below).
    """
    if corpus_size <= 0:
        raise ValueError("corpus_size must be positive")
    p_x = (count_x + smoothing) / corpus_size
    p_y = (count_y + smoothing) / corpus_size
    p_xy = (count_xy + smoothing) / corpus_size
    return math.log2(p_xy / (p_x * p_y))


def association(
    count_x: int,
    count_y: int,
    count_xy: int,
    corpus_size: int,
) -> float:
    """`assoc(x, y)` — currently PMI, isolated here so the definition can evolve without touching
    callers.
    """
    return pmi(count_x, count_y, count_xy, corpus_size)


def npmi(count_x: int, count_y: int, count_xy: int, corpus_size: int) -> float:
    """Normalized PMI in [-1, 1]; handy for a bounded association axis."""
    if count_xy <= 0:
        return -1.0
    p_xy = count_xy / corpus_size
    raw = pmi(count_x, count_y, count_xy, corpus_size, smoothing=0.0)
    return raw / (-math.log2(p_xy))
