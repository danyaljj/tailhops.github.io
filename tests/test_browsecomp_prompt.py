"""The BrowseComp ladder swaps only the instruction, never the enforced effort lever."""

from __future__ import annotations

from comptail.browsecomp.prompt import (
    BROWSECOMP_EFFORT_LEVELS,
    BROWSECOMP_FORCED_ANSWER_NOTE,
    NONE_MAX_NEW_TOKENS,
    QUERY_SUFFIX,
    build_query,
)
from comptail.eval.runner import EFFORT_LEVELS


def test_every_rung_asks_for_the_identical_official_format():
    instructions = {lvl.instruction for lvl in BROWSECOMP_EFFORT_LEVELS.values()}
    assert instructions == {QUERY_SUFFIX}


def test_the_query_reproduces_the_official_template_verbatim():
    assert build_query("Who won?") == (
        "Who won?\n\nYour response should be in the following format:\n"
        "Explanation: {your explanation for your final answer}\n"
        "Exact Answer: {your succinct, final answer}\n"
        "Confidence: {your confidence score between 0% and 100% for your answer}"
    )


def test_the_thinking_budgets_are_unchanged_from_the_shared_effort_ladder():
    assert list(BROWSECOMP_EFFORT_LEVELS) == list(EFFORT_LEVELS)
    for name, level in BROWSECOMP_EFFORT_LEVELS.items():
        assert level.thinking_token_budget == EFFORT_LEVELS[name].thinking_token_budget
        assert level.enable_thinking == EFFORT_LEVELS[name].enable_thinking


def test_only_the_none_rung_deviates_in_max_new_tokens():
    for name, level in BROWSECOMP_EFFORT_LEVELS.items():
        expected = NONE_MAX_NEW_TOKENS if name == "none" else EFFORT_LEVELS[name].max_new_tokens
        assert level.max_new_tokens == expected
    assert NONE_MAX_NEW_TOKENS > EFFORT_LEVELS["none"].max_new_tokens


def test_the_forced_answer_note_asks_for_the_browsecomp_format():
    assert "Exact Answer" in BROWSECOMP_FORCED_ANSWER_NOTE
    assert "'Answer: <answer>'" not in BROWSECOMP_FORCED_ANSWER_NOTE
