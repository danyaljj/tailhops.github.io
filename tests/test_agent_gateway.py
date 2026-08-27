"""The gateway backend under the open-book system: the ladder mapping, the per-turn cap, and one
episode driven end to end against a fake `openai` module.
"""

from __future__ import annotations

import json
import sys

import pytest

from comptail.agent.gateway import (
    ANSWER_TOKENS,
    GATEWAY_EFFORT_LADDER,
    GatewaySearchBackend,
    load_gateway_backend,
)
from comptail.agent.protocol import TOOL_NAME
from comptail.agent.provider import FakeSearchProvider, SearchResult
from comptail.agent.runner import run_search_eval
from comptail.data.schema import Entity, TwoHopItem
from comptail.eval.runner import EFFORT_LEVELS, OPENAI_REASONING_EFFORTS

# The Responses-API stand-in already exists for the closed-book backend, so reuse it.
from tests.test_openai_backend import _fake_openai_module

_HIT = [SearchResult(title="Ada", snippet="born in London", link="http://x")]


@pytest.fixture
def fake_openai(monkeypatch):
    mod = _fake_openai_module()
    monkeypatch.setitem(sys.modules, "openai", mod)
    return mod


def _backend(**kwargs) -> GatewaySearchBackend:
    defaults = dict(
        model="gpt-5-nano-2025-08-07",
        base_url="https://gw.example/v1",
        api_key="secret",
        reasoning_effort="low",
        max_completion_tokens=512,
    )
    defaults.update(kwargs)
    return GatewaySearchBackend(**defaults)


def _call(query: str) -> str:
    return f'<tool_call>{{"name": "{TOOL_NAME}", "arguments": {{"query": "{query}"}}}}</tool_call>'


def _conv(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": question},
    ]


def test_every_rung_maps_to_a_real_server_side_budget():
    # The ladder is the join key between the two conditions, so no rung may be missing.
    assert list(GATEWAY_EFFORT_LADDER) == list(EFFORT_LEVELS)
    assert set(GATEWAY_EFFORT_LADDER.values()) <= set(OPENAI_REASONING_EFFORTS)


def test_a_round_maps_each_conversation_to_a_stateless_responses_call(fake_openai):
    backend = _backend()
    backend.chat_many([_conv("Where was Ada born?")], max_new_tokens=512, thinking_budgets=[256])

    call = fake_openai.CALLS[-1]
    assert call["model"] == "gpt-5-nano-2025-08-07"
    # The whole transcript is re-sent as role/content items; the loop owns the conversation state.
    assert call["input"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Where was Ada born?"},
    ]
    assert call["reasoning"] == {"effort": "low", "summary": "detailed"}
    assert "previous_response_id" not in call


def test_the_turn_cap_tracks_what_the_episode_account_has_left():
    backend = _backend(max_completion_tokens=4352)
    # Whatever is left to think with, plus room to write the answer.
    assert backend.turn_cap(4096, 4352) == 4096 + ANSWER_TOKENS
    assert backend.turn_cap(1000, 4352) == 1000 + ANSWER_TOKENS
    # A spent account still gets enough to answer, since the forced turn has to be scorable.
    assert backend.turn_cap(0, 4352) == ANSWER_TOKENS
    # The rung's own ceiling wins over a larger remaining budget.
    assert backend.turn_cap(4096, 512) == 512


def test_the_unbudgeted_rung_falls_back_to_the_rung_ceiling():
    backend = _backend(max_completion_tokens=8256)
    # None is the thinking-off rung; it doesn't bound a single turn.
    assert backend.turn_cap(None, 8256) == 8256
    # `none`'s 64-token ceiling would be spent on reasoning before any visible text appeared.
    assert backend.turn_cap(None, 64) == ANSWER_TOKENS


def test_a_multi_line_turn_is_not_truncated_to_its_first_line(fake_openai):
    # The parent backend keeps only the first line, which would cut a tool call off its reasoning.
    fake_openai.RESPONSE_CONTENT = f"I should look this up.\n{_call('ada lovelace')}"
    gen = _backend().chat_many([_conv("q")], max_new_tokens=512, thinking_budgets=[256])[0]
    assert gen.text.endswith("</tool_call>")


def test_a_round_preserves_input_order(fake_openai):
    fake_openai.RESPONSE_CONTENT = lambda msgs: msgs[-1]["content"]
    backend = _backend(concurrency=4)
    convs = [_conv(f"q{i}") for i in range(10)]
    gens = backend.chat_many(convs, max_new_tokens=512, thinking_budgets=[256] * 10)
    assert [g.text for g in gens] == [f"q{i}" for i in range(10)]


def test_one_failing_request_costs_its_episode_not_the_round(fake_openai):
    def _content(msgs):
        if msgs[-1]["content"] == "q3":
            raise RuntimeError("Error 1101: Worker threw exception")
        return msgs[-1]["content"]

    fake_openai.RESPONSE_CONTENT = _content
    gens = _backend(concurrency=4).chat_many(
        [_conv(f"q{i}") for i in range(6)], max_new_tokens=512, thinking_budgets=[256] * 6
    )
    texts = [g.text for g in gens]
    assert texts[3] == ""
    assert texts[:3] + texts[4:] == ["q0", "q1", "q2", "q4", "q5"]


def test_a_mismatched_budget_list_is_rejected(fake_openai):
    with pytest.raises(ValueError, match="budgets"):
        _backend().chat_many([_conv("q")], max_new_tokens=512, thinking_budgets=[256, 256])


def test_the_loader_maps_the_rung_and_its_output_ceiling(fake_openai):
    backend = load_gateway_backend(
        "high", model="m", base_url="https://gw.example/v1", api_key="secret"
    )
    assert backend.reasoning_effort == "high"
    # The rung's single-pass ceiling, so an episode cannot outspend its own label.
    assert backend.max_completion_tokens == EFFORT_LEVELS["high"].max_new_tokens
    # The loop reads whole turns, so first-line truncation must be off however it was built.
    assert backend.first_line_only is False


def test_an_unknown_rung_is_rejected(fake_openai):
    with pytest.raises(ValueError, match="unknown effort"):
        load_gateway_backend("enormous", base_url="https://gw.example/v1", api_key="k")


def test_the_gateway_backend_runs_a_whole_episode_through_run_search_eval(fake_openai, tmp_path):
    # Search first, then answer off the snippet — the same loop the vLLM condition runs.
    def _content(msgs):
        return "Answer: London" if "<tool_response>" in msgs[-1]["content"] else _call("ada")

    fake_openai.RESPONSE_CONTENT = _content
    item = TwoHopItem(
        item_id="i0",
        dataset="work_author_birthplace",
        question="Where was the author of Book0 born?",
        head=Entity(name="Book0"),
        bridge=Entity(name="Ada"),
        answer=Entity(name="London"),
        sub_q_a="Who wrote Book0?",
        sub_q_b="Where was Ada born?",
    )
    out = tmp_path / "results.jsonl"
    traces = tmp_path / "traces.jsonl"

    results = run_search_eval(
        [item],
        _backend(),
        FakeSearchProvider(default=_HIT),
        effort="low",
        model="gpt-5-nano-2025-08-07",
        out_path=out,
        traces_path=traces,
    )

    assert len(results) == 1
    assert results[0].correct_full
    trace = json.loads(traces.read_text().splitlines()[0])
    hop = trace["hops"][0]
    assert hop["n_turns"] == 2
    # The leakage flag every rescue claim is gated on is recorded here too.
    assert hop["searches"][0]["gold_in_snippets"] is True
