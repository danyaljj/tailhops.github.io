"""The compositional penalty — composed accuracy minus the product of the single-hop accuracies,
the drop beyond what independently knowing each sub-fact predicts.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


def item_penalty(correct_full: bool, correct_hops: Sequence[bool]) -> float:
    """Per-item penalty in [-1, 1], where negative means the item beat the independent baseline."""
    expected = 1.0
    for c in correct_hops:
        expected *= float(c)
    return float(correct_full) - expected


def item_penalty_marginal(correct_full: bool, correct_prefix: bool, correct_last: bool) -> float:
    """Per-item penalty against the LAST composition step alone, holding the prefix as one fact."""
    return float(correct_full) - (float(correct_prefix) * float(correct_last))


def item_penalty_over_legs(
    correct_full: bool,
    correct_legs: Sequence[bool],
    correct_combine: bool,
) -> float:
    """Per-item penalty against the COMBINATION alone, holding each leg of a parallel question as
    one fact.
    """
    expected = float(correct_combine)
    for c in correct_legs:
        expected *= float(c)
    return float(correct_full) - expected


@dataclass(frozen=True)
class PenaltyStats:
    """Accuracies aggregated over one bin, where `acc_hops` runs head-to-answer."""

    n: int
    acc_full: float
    acc_hops: tuple[float, ...]
    # Accuracy on each intermediate prefix, empty when the run did not ask them.
    acc_prefixes: tuple[float, ...] = ()
    # Whether the prefixes are a parallel question's LEGS, which the marginal holds all of at once
    # rather than taking the longest of.
    parallel: bool = False

    @property
    def expected_independent(self) -> float:
        out = 1.0
        for a in self.acc_hops:
            out *= a
        return out

    @property
    def penalty(self) -> float:
        return self.acc_full - self.expected_independent

    @property
    def has_headroom(self) -> bool:
        """Whether the penalty can move here, since a collapsed product leaves it no room."""
        return self.expected_independent > 0.1

    @property
    def n_hops(self) -> int:
        return len(self.acc_hops)

    @property
    def expected_marginal(self) -> float | None:
        """Everything upstream held as fact times the step it leaves out — the longest prefix for
        a chain, every leg at once for a parallel question, or None when none was asked.
        """
        if not self.acc_prefixes:
            return None
        if not self.parallel:
            return self.acc_prefixes[-1] * self.acc_hops[-1]
        expected = self.acc_hops[-1]
        for a in self.acc_prefixes:
            expected *= a
        return expected

    @property
    def penalty_marginal(self) -> float | None:
        """The penalty attributable to the LAST composition step, the rest held as one fact."""
        expected = self.expected_marginal
        return None if expected is None else self.acc_full - expected


def penalty_over_group(
    correct_full: Sequence[bool],
    correct_hops: Sequence[Sequence[bool]],
    correct_prefixes: Sequence[Sequence[bool]] | None = None,
    parallel: bool = False,
) -> PenaltyStats:
    """Aggregate the penalty over a bin, with `correct_hops` one per-hop sequence per item."""
    n = len(correct_full)
    if n == 0:
        raise ValueError("cannot compute penalty over an empty group")
    if len(correct_hops) != n:
        raise ValueError("correct_hops must hold one entry per item")
    widths = {len(h) for h in correct_hops}
    if len(widths) != 1:
        raise ValueError(f"every item must have the same hop count, saw {sorted(widths)}")
    n_hops = widths.pop()

    acc_prefixes: tuple[float, ...] = ()
    if correct_prefixes is not None and any(len(p) for p in correct_prefixes):
        if len(correct_prefixes) != n:
            raise ValueError("correct_prefixes must hold one entry per item")
        pwidths = {len(p) for p in correct_prefixes}
        if len(pwidths) != 1:
            raise ValueError(f"every item must have the same prefix count, saw {sorted(pwidths)}")
        acc_prefixes = tuple(
            sum(float(item[k]) for item in correct_prefixes) / n for k in range(pwidths.pop())
        )

    return PenaltyStats(
        n=n,
        acc_full=sum(float(c) for c in correct_full) / n,
        acc_hops=tuple(
            sum(float(item[h]) for item in correct_hops) / n for h in range(n_hops)
        ),
        acc_prefixes=acc_prefixes,
        parallel=parallel,
    )
