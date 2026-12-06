"""ATEM parsing, the prompt clock and the smoke gate of the Muse-Glimmer sweep."""

import pytest

from comptail.eval.glimmer_sweep import (
    EFFORTS,
    EOM,
    EOT,
    MESSAGE,
    START,
    parse_atem,
    parse_prefilled,
    render_prompt,
)
from comptail.eval.vllm_sweep import check_smoke

ASSISTANT, SELF, USER = 1, 2, 3
WORDS = {ASSISTANT: "assistant", SELF: "to=self", USER: "to=user", 10: "think", 11: "Paris"}


def decode(ids):
    return " ".join(WORDS[i] for i in ids)


def test_reasoning_then_final_counts_tokens_up_to_the_user_message():
    tokens = [SELF, MESSAGE, 10, 10, EOM, START, ASSISTANT, USER, MESSAGE, 11, EOT]
    assert parse_atem(tokens, decode) == ("think think", "Paris", 5, True)


def test_direct_user_message_spends_no_reasoning():
    assert parse_atem([USER, MESSAGE, 11, EOT], decode) == ("", "Paris", 0, True)


@pytest.mark.parametrize("tokens", [
    [SELF, MESSAGE, 10, 10],
    [SELF, MESSAGE, 10, EOM, START, ASSISTANT, SELF, MESSAGE, 10, EOM],
    [SELF],
])
def test_no_user_message_is_not_an_answer(tokens):
    _, final, spent, closed = parse_atem(tokens, decode)
    assert (final, spent, closed) == ("", len(tokens), False)


def test_answer_cut_off_by_the_length_cap_is_not_closed():
    assert parse_atem([USER, MESSAGE, 11], decode)[3] is False


class Tokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, reasoning_strength,
                            current_date):
        return (f"Current date: {current_date}.\n\nReasoning strength: {reasoning_strength}.\n\n"
                f"{messages[0]['content']}")


def test_render_pins_the_clock_and_states_the_effort():
    text = render_prompt(Tokenizer(), "Q", "xhigh")
    assert "Current date: 2026-11-03." in text and "Reasoning strength: xhigh." in text


def test_smoke_gate_fails_a_rung_that_never_answers():
    good = {"answer_complete": True, "reasoning_tokens": 5, "correct_full": True}
    bad = {"answer_complete": False, "reasoning_tokens": 5, "correct_full": False}
    rows = [{**good, "effort": e, "answer": "x", "finish_reason": "stop"}
            for e in ("low", "medium", "high")]
    rows.append({**bad, "effort": "xhigh", "answer": "", "finish_reason": "length"})
    with pytest.raises(AssertionError, match="xhigh"):
        check_smoke(rows, EFFORTS)


def test_none_rung_prefills_an_empty_reasoning_message():
    text = render_prompt(Tokenizer(), "Q", "none")
    assert "Reasoning strength: low." in text
    assert text.endswith(" to=self<|message|><|eom|><|start|>assistant to=user<|message|>")


def test_prefilled_generation_is_all_answer_and_spends_nothing():
    assert parse_prefilled([11, EOT], decode) == ("", "Paris", 0, True)
    assert parse_prefilled([11], decode) == ("", "Paris", 0, False)


def test_smoke_gate_requires_the_none_rung_to_spend_nothing():
    row = {"effort": "none", "answer": "x", "finish_reason": "stop", "answer_complete": True,
           "correct_full": True, "output_tokens": 3}
    check_smoke([{**row, "reasoning_tokens": 0}], ("none",))
    with pytest.raises(AssertionError, match="none"):
        check_smoke([{**row, "reasoning_tokens": 4}], ("none",))
