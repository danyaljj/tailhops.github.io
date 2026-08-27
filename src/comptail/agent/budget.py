"""The rung's thinking-token budget as a per-item account decremented across turns, so "effort"
means the same spend whether or not the model searched.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EpisodeBudget:
    """One item's thinking-token account, where `total` is the rung's `thinking_token_budget`."""

    total: int | None
    spent: int = 0

    @classmethod
    def for_level(cls, thinking_token_budget: int | None) -> EpisodeBudget:
        """The sanctioned way to build an episode's account from its rung's budget."""
        return cls(total=thinking_token_budget)

    @property
    def thinking_off(self) -> bool:
        """True for the `none` rung, where the account is inert and only the turn cap bounds the
        episode.
        """
        return self.total is None

    @property
    def remaining(self) -> int:
        """Tokens left to spend, meaningless unless the account is finite."""
        assert self.total is not None
        return max(0, self.total - self.spent)

    @property
    def exhausted(self) -> bool:
        return not self.thinking_off and self.remaining <= 0

    def issue(self) -> int | None:
        """The `thinking_token_budget` for the next turn, given what has been spent already."""
        if self.thinking_off:
            return None
        return self.remaining

    def spend(self, n_tokens: int) -> None:
        """Charge a turn's measured thinking tokens, accumulating even where nothing constrains
        the episode so `spent` is always the true account.
        """
        self.spent += max(0, n_tokens)
