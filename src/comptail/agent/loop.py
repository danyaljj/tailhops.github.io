"""Batched multi-round driver: many search episodes advance in lockstep so each round is a single
vLLM call.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from comptail.agent.budget import EpisodeBudget
from comptail.agent.protocol import (
    FORCED_ANSWER_NOTE,
    MALFORMED_CALL_NOTE,
    format_results,
    has_tool_call,
    parse_tool_call,
    results_text,
)
from comptail.agent.provider import SearchProvider, SearchResult
from comptail.config import SEARCH_MAX_TURNS, SEARCH_TOP_K
from comptail.eval.runner import SearchCall
from comptail.eval.scoring import is_correct

logger = logging.getLogger(__name__)


@dataclass
class Episode:
    """One hop's conversation, carried across rounds until it produces an answer."""

    question: str
    golds: tuple[str, ...]
    budget: EpisodeBudget
    messages: list[dict[str, str]]
    # Own turn cap so a 7-hop question gets more search rounds than a 1-hop control in the same run.
    max_turns: int = SEARCH_MAX_TURNS
    searches: list[SearchCall] = field(default_factory=list)
    turns: int = 0                 # generation rounds consumed
    n_thinking_tokens: int = 0     # total trace spend, the effort actually used
    n_gen_tokens: int = 0          # total generated across every turn, thinking included
    finished: bool = False
    answer_text: str = ""          # the last generation, i.e. what gets scored
    transcript: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        """The whole episode rendered for inspection, not for scoring."""
        return "\n\n".join(self.transcript)


def new_episode(
    question: str,
    golds: Sequence[str],
    *,
    system: str,
    instruction: str,
    thinking_token_budget: int | None,
    max_turns: int = SEARCH_MAX_TURNS,
) -> Episode:
    """Seed one episode with the same system/instruction the no-search ladder uses."""
    return Episode(
        question=question,
        golds=tuple(golds),
        budget=EpisodeBudget.for_level(thinking_token_budget),
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"{question}{instruction}"},
        ],
        max_turns=max_turns,
    )


def _search_all(
    provider: SearchProvider, queries: list[str], top_k: int, concurrency: int
) -> dict[str, list[SearchResult]]:
    """Run a round's queries concurrently, deduplicated so repeats cost one call."""
    unique = sorted(set(queries))
    if not unique:
        return {}

    def _one(q: str) -> tuple[str, list[SearchResult]]:
        try:
            return q, provider.search(q, top_k=top_k)
        except Exception as exc:  # noqa: BLE001 — one bad query must not kill the sweep
            logger.warning("search failed for %r, continuing with no results: %s", q, exc)
            return q, []

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        return dict(pool.map(_one, unique))


def _record(
    episode: Episode, query: str, results: list[SearchResult], *, ok: bool = True
) -> None:
    """Append one `SearchCall` to the episode, flagging whether the gold was readable off it."""
    episode.searches.append(
        SearchCall(
            turn=episode.turns,
            query=query,
            results=tuple(r.__dict__ for r in results),
            # The identical matcher that scores the answer, so the flag means the same thing.
            gold_in_snippets=is_correct(results_text(results), episode.golds),
            ok=ok,
        )
    )


def run_episodes(
    episodes: list[Episode],
    backend,
    provider: SearchProvider,
    *,
    max_new_tokens: int,
    max_turns: int | None = None,
    top_k: int = SEARCH_TOP_K,
    concurrency: int = 8,
    on_round: Callable[[int, list[Episode]], None] | None = None,
    # Overridable because the note dictates an answer format, and it fires rung-dependently.
    forced_answer_note: str = FORCED_ANSWER_NOTE,
) -> list[Episode]:
    """Advance every episode to a final answer, one batched generation call per round, calling
    `on_round` after each so a caller can persist whatever finished. Each episode's own
    `max_turns` bounds its last (forced-answer) round unless `max_turns` overrides every episode
    uniformly.
    """
    if max_turns is not None:
        for episode in episodes:
            episode.max_turns = max_turns
    total_rounds = max((e.max_turns for e in episodes), default=0)
    # The last round of each episode is reserved for a forced answer, so a search always has a
    # turn to be read in.
    for turn in range(total_rounds):
        active = [e for e in episodes if not e.finished]
        if not active:
            break
        t0 = time.monotonic()
        forced_flags = [turn == e.max_turns - 1 for e in active]
        gens = backend.chat_many(
            [e.messages for e in active],
            max_new_tokens=max_new_tokens,
            thinking_budgets=[
                (None if e.budget.thinking_off else 0) if forced else e.budget.issue()
                for e, forced in zip(active, forced_flags, strict=True)
            ],
        )
        pending: list[tuple[Episode, str]] = []
        for episode, gen, forced in zip(active, gens, forced_flags, strict=True):
            n_thinking = gen.n_thinking
            episode.budget.spend(n_thinking)
            episode.n_thinking_tokens += n_thinking
            episode.n_gen_tokens += gen.n_generated
            episode.turns += 1
            episode.answer_text = gen.text
            episode.transcript.append(gen.text)
            query = parse_tool_call(gen.text)
            if query is None:
                # A malformed call still gets one correction turn, unless this was the last one.
                if has_tool_call(gen.text) and not forced:
                    _record(episode, "", [], ok=False)
                    episode.messages.append({"role": "assistant", "content": gen.text})
                    episode.messages.append({"role": "user", "content": MALFORMED_CALL_NOTE})
                    episode.transcript.append(MALFORMED_CALL_NOTE)
                else:
                    episode.finished = True
                continue
            if forced:
                # No round left to read results in, so take this turn's text as the answer.
                episode.finished = True
                continue
            pending.append((episode, query))

        t_gen = time.monotonic()
        results_by_query = _search_all(
            provider, [q for _, q in pending], top_k, concurrency
        )
        # The search phase has no progress bar of its own, so report it per round.
        logger.info(
            "round %d: %d active, %d searched (%d unique) — gen %.0fs, search %.0fs",
            turn, len(active), len(pending), len(results_by_query),
            t_gen - t0, time.monotonic() - t_gen,
        )
        for episode, query in pending:
            results = results_by_query.get(query, [])
            _record(episode, query, results)
            note = format_results(results)
            # Out of thinking budget, so the next turn must answer rather than search again.
            if episode.budget.exhausted:
                note = f"{note}\n\n{forced_answer_note}"
            episode.messages.append({"role": "assistant", "content": episode.answer_text})
            episode.messages.append({"role": "user", "content": note})
            episode.transcript.append(note)

        if on_round is not None:
            on_round(turn, episodes)

    for episode in episodes:
        episode.finished = True
    if on_round is not None:
        # Final call so the caller can persist episodes the turn cap just closed out.
        on_round(total_rounds, episodes)
    return episodes
