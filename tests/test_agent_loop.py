"""The episode loop: searches fire, the budget is an item total, and every episode terminates."""

from __future__ import annotations

from comptail.agent.loop import new_episode, run_episodes
from comptail.agent.protocol import FORCED_ANSWER_NOTE, MALFORMED_CALL_NOTE, TOOL_NAME
from comptail.agent.provider import FakeSearchProvider, SearchResult
from comptail.eval.model import Generation

_LONDON = [SearchResult(title="Ada Lovelace", snippet="born in London", link="http://x")]


def _call(query: str) -> str:
    return f'<tool_call>{{"name": "{TOOL_NAME}", "arguments": {{"query": "{query}"}}}}</tool_call>'


def _gen(text: str, n_thinking: int = 0, n_answer: int = 0) -> Generation:
    """A generation whose trace closes after exactly `n_thinking` token positions."""
    tokens = ["x"] * max(0, n_thinking - 1) + ["</think>"] if n_thinking else []
    return Generation(text=text, tokens=tokens + ["y"] * n_answer)


class ScriptedBackend:
    """Replays one generation per round, recording the budgets it was issued."""

    def __init__(self, script: list[Generation]) -> None:
        self.script = script
        self.budgets_seen: list[list[int | None]] = []
        self.round = 0

    def chat_many(self, conversations, *, max_new_tokens=64, thinking_budgets=None):
        self.budgets_seen.append(list(thinking_budgets or []))
        gen = self.script[min(self.round, len(self.script) - 1)]
        self.round += 1
        return [gen for _ in conversations]


def _episode(budget: int | None = 256, max_new_tokens: int = 512):
    return new_episode(
        "Where was the advisor of X born?",
        ("London",),
        system="sys",
        instruction=" Think about it.",
        thinking_token_budget=budget,
        max_new_tokens=max_new_tokens,
    )


def _run(script, budget=256, max_turns=4, provider=None):
    backend = ScriptedBackend(script)
    provider = provider or FakeSearchProvider({"ada lovelace": _LONDON})
    episode = _episode(budget)
    run_episodes([episode], backend, provider, max_new_tokens=512, max_turns=max_turns)
    return episode, backend, provider


def test_a_search_fires_and_its_results_reach_the_next_turn():
    episode, _, provider = _run(
        [_gen(_call("ada lovelace"), 40), _gen("<think>ok</think>\nAnswer: London", 10)]
    )
    assert provider.queries == ["ada lovelace"]
    assert len(episode.searches) == 1
    assert episode.searches[0].query == "ada lovelace"
    assert episode.searches[0].ok
    assert episode.answer_text.endswith("Answer: London")
    # The results were injected as a turn the model then read.
    assert any("born in London" in m["content"] for m in episode.messages)


def test_the_budget_is_an_item_total_decremented_across_turns():
    episode, backend, _ = _run(
        [_gen(_call("ada lovelace"), 40), _gen("Answer: London", 10)], budget=256
    )
    assert backend.budgets_seen[0] == [256]
    # The second turn is issued only what the first left behind.
    assert backend.budgets_seen[1] == [216]
    assert episode.n_thinking_tokens == 50
    assert episode.budget.spent == 50


def test_exhausting_the_budget_forces_an_answer_turn():
    episode, backend, _ = _run(
        [_gen(_call("ada lovelace"), 100), _gen("Answer: London", 5)], budget=100
    )
    assert episode.budget.exhausted
    assert any(FORCED_ANSWER_NOTE in m["content"] for m in episode.messages)
    # Nothing left to spend, so the next turn is issued a zero budget.
    assert backend.budgets_seen[1] == [0]


def test_the_forced_answer_note_defaults_to_the_shared_constant_but_is_overridable():
    # BrowseComp swaps it, so the default has to stay exactly what the wd_birthplace sweeps saw.
    episode = _episode(100)
    run_episodes(
        [episode],
        ScriptedBackend([_gen(_call("ada lovelace"), 100), _gen("Answer: London", 5)]),
        FakeSearchProvider({"ada lovelace": _LONDON}),
        max_new_tokens=512,
        max_turns=4,
        forced_answer_note="ANSWER IN THE OTHER FORMAT",
    )
    assert any("ANSWER IN THE OTHER FORMAT" in m["content"] for m in episode.messages)
    assert not any(FORCED_ANSWER_NOTE in m["content"] for m in episode.messages)


def test_a_model_that_only_ever_searches_still_terminates():
    provider = FakeSearchProvider(default=_LONDON)
    episode, backend, _ = _run(
        [_gen(_call("again"), 10)], budget=100_000, max_turns=3, provider=provider
    )
    assert episode.finished
    assert episode.turns == 3
    # The reserved final round searches no further, so only the earlier rounds did.
    assert len(episode.searches) == 2


def test_a_malformed_call_gets_one_correction_turn_rather_than_crashing():
    episode, _, provider = _run(
        [
            _gen('<tool_call>{"name": "search", "arguments": {</tool_call>', 10),
            _gen("Answer: London", 5),
        ]
    )
    assert provider.queries == []
    assert len(episode.searches) == 1
    assert not episode.searches[0].ok
    assert any(MALFORMED_CALL_NOTE in m["content"] for m in episode.messages)
    assert episode.answer_text == "Answer: London"


def test_an_immediate_answer_consumes_a_single_round():
    episode, backend, provider = _run([_gen("Answer: London", 20)])
    assert episode.turns == 1
    assert provider.queries == []
    assert len(backend.budgets_seen) == 1


def test_the_thinking_off_rung_issues_no_budget_and_is_bounded_by_the_turn_cap():
    episode, backend, _ = _run([_gen("Answer: London")], budget=None)
    assert backend.budgets_seen[0] == [None]
    assert episode.budget.thinking_off
    assert not episode.budget.exhausted


def test_the_unlimited_rung_is_capped_per_episode_not_per_turn():
    # `-1` would otherwise hand every turn an unlimited trace, so an episode that searched four
    # times would outspend the single-pass run wearing the same rung label.
    episode, backend, _ = _run(
        [_gen(_call("ada lovelace"), 5000), _gen("Answer: London", 5000)], budget=-1
    )
    assert episode.budget.total == 512      # the rung's max_new_tokens, as in the single-pass run
    assert backend.budgets_seen[0] == [512]
    # The first turn overspent the whole account, so the second is issued nothing.
    assert backend.budgets_seen[1] == [0]
    assert episode.budget.exhausted
    assert episode.n_thinking_tokens == 10_000


def test_spend_is_recorded_even_on_the_inert_thinking_off_account():
    episode, _, _ = _run([_gen("Answer: London", 7)], budget=None)
    assert episode.budget.spent == 7
    assert episode.n_thinking_tokens == 7


def test_the_token_account_separates_thinking_from_total_output():
    episode, _, _ = _run(
        [_gen(_call("ada lovelace"), 40, n_answer=6), _gen("Answer: London", 10, n_answer=4)]
    )
    assert episode.n_thinking_tokens == 50
    # Thinking plus everything written outside the trace, summed over both turns.
    assert episode.n_gen_tokens == 60
    assert episode.turns == 2


def test_a_failing_provider_does_not_kill_the_episode():
    class Boom:
        def search(self, query, *, top_k=5):
            raise RuntimeError("gateway down")

    episode, _, _ = _run(
        [_gen(_call("ada lovelace"), 10), _gen("Answer: London", 5)], provider=Boom()
    )
    assert episode.searches[0].results == ()
    assert episode.answer_text == "Answer: London"
