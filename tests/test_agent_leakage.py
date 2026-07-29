"""The leakage flag: whether the gold answer was readable straight off the retrieved snippets."""

from __future__ import annotations

from comptail.agent.loop import new_episode, run_episodes
from comptail.agent.protocol import TOOL_NAME
from comptail.agent.provider import FakeSearchProvider, SearchResult
from comptail.eval.io import trace_from_dict, trace_to_dict
from comptail.eval.model import Generation
from comptail.eval.runner import HopTrace, ItemTrace, SearchCall


def _call(query: str) -> str:
    return f'<tool_call>{{"name": "{TOOL_NAME}", "arguments": {{"query": "{query}"}}}}</tool_call>'


class _TwoTurn:
    """Emits a tool call, then an answer."""

    def __init__(self):
        self.round = 0

    def chat_many(self, conversations, *, max_new_tokens=64, thinking_budgets=None):
        text = _call("q") if self.round == 0 else "Answer: London"
        self.round += 1
        return [Generation(text=text, tokens=["</think>"]) for _ in conversations]


def _run_with(results):
    episode = new_episode(
        "Where was the advisor of X born?",
        ("London",),
        system="sys",
        instruction=" Think about it.",
        thinking_token_budget=256,
        max_new_tokens=512,
    )
    provider = FakeSearchProvider({"q": results})
    run_episodes([episode], _TwoTurn(), provider, max_new_tokens=512, max_turns=4)
    return episode


def test_flag_is_set_when_a_snippet_contains_the_gold():
    episode = _run_with([SearchResult(title="Ada", snippet="She was born in London.", link="")])
    assert episode.searches[0].gold_in_snippets


def test_flag_is_set_under_the_same_normalization_that_scores_answers():
    # Punctuation and casing are stripped by `scoring.normalize_answer`, so this still matches.
    episode = _run_with([SearchResult(title="LONDON!", snippet="", link="")])
    assert episode.searches[0].gold_in_snippets


def test_flag_is_clear_when_the_gold_is_absent():
    episode = _run_with([SearchResult(title="Ada", snippet="a mathematician", link="")])
    assert not episode.searches[0].gold_in_snippets


def test_a_link_alone_does_not_count_as_leakage():
    # Only title and snippet are searched, since a URL slug is not what the model reads off.
    episode = _run_with([SearchResult(title="Ada", snippet="born there", link="http://x/London")])
    assert not episode.searches[0].gold_in_snippets


def test_searches_survive_a_trace_round_trip():
    trace = ItemTrace(
        item_id="i1",
        dataset="wd_birthplace",
        model="m",
        effort="low",
        hops=[
            HopTrace(
                which="2hop", question="q", gold="London", text="t", extracted="London",
                correct=True, n_gen_tokens=50, n_thinking_tokens=30, trace_closed=True, n_turns=2,
                searches=[
                    SearchCall(
                        turn=1, query="ada", results=({"title": "a", "snippet": "b", "link": ""},),
                        gold_in_snippets=True, ok=True,
                    )
                ],
            )
        ],
    )
    back = trace_from_dict(trace_to_dict(trace))
    assert back.hops[0].searches == trace.hops[0].searches


def test_a_single_pass_trace_has_no_searches_key_and_still_loads():
    trace = ItemTrace(
        item_id="i1", dataset="d", model="m", effort=None,
        hops=[
            HopTrace(
                which="a", question="q", gold="g", text="t", extracted="e",
                correct=False, n_gen_tokens=3, n_thinking_tokens=0, trace_closed=False,
            )
        ],
    )
    payload = trace_to_dict(trace)
    assert "searches" not in payload["hops"][0]
    assert trace_from_dict(payload).hops[0].searches == []
