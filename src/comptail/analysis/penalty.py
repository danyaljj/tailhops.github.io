"""The compositional penalty — ``2-hop accuracy - (acc_A * acc_B)``, the drop beyond what
independently
knowing each sub-fact predicts.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


def item_penalty(correct_2hop: bool, correct_a: bool, correct_b: bool) -> float:
    """Per-item penalty in [-1, 1], where negative means the item beat the independent baseline."""
    return float(correct_2hop) - (float(correct_a) * float(correct_b))


@dataclass(frozen=True)
class PenaltyStats:
    n: int
    acc_2hop: float
    acc_a: float
    acc_b: float

    @property
    def expected_independent(self) -> float:
        return self.acc_a * self.acc_b

    @property
    def penalty(self) -> float:
        return self.acc_2hop - self.expected_independent

    @property
    def has_headroom(self) -> bool:
        """Whether the penalty can even move here, since near-collapsed single-hop accuracy leaves
        no
        room.
        """
        return self.expected_independent > 0.1


def penalty_over_group(
    correct_2hop: Sequence[bool],
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
) -> PenaltyStats:
    """Aggregate penalty over a bin of items (e.g. one f(bridge) bucket)."""
    n = len(correct_2hop)
    if not (n == len(correct_a) == len(correct_b)):
        raise ValueError("all three sequences must be the same length")
    if n == 0:
        raise ValueError("cannot compute penalty over an empty group")
    mean = lambda xs: sum(float(x) for x in xs) / n  # noqa: E731
    return PenaltyStats(
        n=n,
        acc_2hop=mean(correct_2hop),
        acc_a=mean(correct_a),
        acc_b=mean(correct_b),
    )
