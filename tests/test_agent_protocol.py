"""The text tool protocol: what counts as a call, and what the model is shown back."""

from __future__ import annotations

from comptail.agent.protocol import (
    SEARCH_SYSTEM,
    TOOL_NAME,
    format_results,
    has_tool_call,
    parse_tool_call,
    results_text,
)
from comptail.agent.provider import SearchResult


def _call(query: str) -> str:
    return f'<tool_call>{{"name": "{TOOL_NAME}", "arguments": {{"query": "{query}"}}}}</tool_call>'


def test_parses_a_well_formed_call():
    assert parse_tool_call(_call("Ada Lovelace birthplace")) == "Ada Lovelace birthplace"


def test_parses_a_call_emitted_inside_a_thinking_trace():
    text = f"<think>I should look this up. {_call('who advised Ada Lovelace')}"
    assert parse_tool_call(text) == "who advised Ada Lovelace"


def test_last_call_wins_when_several_are_emitted():
    assert parse_tool_call(_call("first") + "\nhmm\n" + _call("second")) == "second"


def test_malformed_json_is_not_a_usable_call_but_is_still_a_call():
    text = '<tool_call>{"name": "search", "arguments": {</tool_call>'
    assert parse_tool_call(text) is None
    assert has_tool_call(text)


def test_a_missing_closing_tag_is_still_parsed():
    text = '<tool_call>{"name": "search", "arguments": {"query": "Ada Lovelace birthplace"}}'
    assert parse_tool_call(text) == "Ada Lovelace birthplace"


def test_a_plain_answer_is_neither():
    text = "<think>Ada was born in London.</think>\nAnswer: London"
    assert parse_tool_call(text) is None
    assert not has_tool_call(text)


def test_a_call_naming_another_tool_is_ignored():
    other = '<tool_call>{"name": "calc", "arguments": {"query": "2"}}</tool_call>'
    assert parse_tool_call(other) is None


def test_an_empty_query_is_not_a_usable_call():
    assert parse_tool_call(_call("   ")) is None


def test_results_render_numbered_and_carry_their_text():
    results = [
        SearchResult(title="Ada Lovelace", snippet="born in London", link="http://x"),
        SearchResult(title="Byron", snippet="poet", link=""),
    ]
    rendered = format_results(results)
    assert rendered.startswith("<tool_response>")
    assert "1. Ada Lovelace — born in London (http://x)" in rendered
    # No link means no trailing parenthetical.
    assert "2. Byron — poet\n" in rendered
    assert "born in London" in results_text(results)


def test_no_results_still_renders_a_response():
    assert "No results." in format_results([])


def test_the_search_system_prompt_extends_the_plain_reasoning_one():
    from comptail.eval.prompts import REASONING_SYSTEM

    assert SEARCH_SYSTEM.startswith(REASONING_SYSTEM)
    assert TOOL_NAME in SEARCH_SYSTEM
