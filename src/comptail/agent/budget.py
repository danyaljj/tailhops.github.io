"""The rung's thinking-token budget as a per-item account decremented across turns, so "effort"
means the same spend whether or not the model searched.
"""

from __future__ import annotations

from dataclasses import dataclass

# vLLM's "unlimited" sentinel, used by the `xhigh` rung.
UNLIMITED = -1


@dataclass
class EpisodeBudget:
    """One item's thinking-token account, where `total` is the rung's `thinking_token_budget`."""

    total: int | None
    spent: int = 0

    @classmethod
    def for_level(cls, thinking_token_budget: int | None, max_new_tokens: int) -> EpisodeBudget:
        """The account for one episode, resolving `xhigh`'s `-1` to the `max_new_tokens` ceiling
        that bounds a single-pass run at the same rung (see CLAUDE.md).
        """
        if thinking_token_budget == UNLIMITED:
            return cls(total=max_new_tokens)
        return cls(total=thinking_token_budget)

    @property
    def unlimited(self) -> bool:
        return self.total == UNLIMITED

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
        return not self.thinking_off and not self.unlimited and self.remaining <= 0

    def issue(self) -> int | None:
        """The `thinking_token_budget` for the next turn, given what has been spent already."""
        if self.thinking_off:
            return None
        if self.unlimited:
            return UNLIMITED
        return self.remaining

    def spend(self, n_tokens: int) -> None:
        """Charge a turn's measured thinking tokens, accumulating even where nothing constrains
        the episode so `spent` is always the true account.
        """
        self.spent += max(0, n_tokens)
