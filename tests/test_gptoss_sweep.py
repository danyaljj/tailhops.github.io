"""Harmony parsing, the prompt clock and the smoke gate of the gpt-oss sweep."""

import pytest

from comptail.eval.gptoss_sweep import (
    CALL,
    CHANNEL,
    EFFORTS,
    END,
    MESSAGE,
    RETURN,
    parse_harmony,
    parse_prefilled,
    render_prompt,
)
from comptail.eval.vllm_sweep import check_smoke

ANALYSIS, FINAL, COMMENTARY, START = 1, 2, 3, 4
WORDS = {ANALYSIS: "analysis", FINAL: "final", COMMENTARY: "commentary", 10: "think", 11: "Paris"}


def decode(ids):
    return " ".join(WORDS[i] for i in ids)


def test_reasoning_then_final_counts_tokens_up_to_the_final_channel():
    tokens = [CHANNEL, ANALYSIS, MESSAGE, 10, 10, END, START, CHANNEL, FINAL, MESSAGE, 11, RETURN]
    assert parse_harmony(tokens, decode) == ("think think", "Paris", 7, True)


def test_direct_final_message_spends_no_reasoning():
    assert parse_harmony([CHANNEL, FINAL, MESSAGE, 11, RETURN], decode) == ("", "Paris", 0, True)


@pytest.mark.parametrize("tokens", [
    [CHANNEL, ANALYSIS, MESSAGE, 10, 10],
    [CHANNEL, ANALYSIS, MESSAGE, 10, END, START, CHANNEL, COMMENTARY, MESSAGE, 10, CALL],
    [CHANNEL, ANALYSIS],
])
def test_no_final_channel_is_not_an_answer(tokens):
    _, final, spent, returned = parse_harmony(tokens, decode)
    assert (final, spent, returned) == ("", len(tokens), False)


def test_final_cut_off_by_the_length_cap_is_not_returned():
    assert parse_harmony([CHANNEL, FINAL, MESSAGE, 11], decode)[3] is False


def test_final_header_with_a_constraint_still_reads_as_final():
    words = {**WORDS, 5: "final <|constrain|>json"}
    tokens = [CHANNEL, 5, MESSAGE, 11, RETURN]
    assert parse_harmony(tokens, lambda ids: " ".join(words[i] for i in ids))[3] is True


class Tokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, reasoning_effort):
        return (f"Current date: 1999-01-01\n\nReasoning: {reasoning_effort}\n\n"
                f"{messages[0]['content']}")


def test_render_pins_the_clock_and_states_the_effort():
    text = render_prompt(Tokenizer(), "Q", "high")
    assert "1999" not in text and "Reasoning: high\n" in text


def _row(effort, complete=True, spent=5):
    return {"effort": effort, "answer_complete": complete, "reasoning_tokens": spent,
            "correct_full": False, "answer": "x", "finish_reason": "stop"}


def test_smoke_gate_passes_and_refuses_an_unparsed_rung():
    good = [_row(e) for e in ("low", "medium", "high")]
    check_smoke(good, EFFORTS)
    with pytest.raises(AssertionError):
        check_smoke([*good[:2], _row("high", complete=False)], EFFORTS)


def test_none_rung_prefills_an_empty_analysis_message():
    text = render_prompt(Tokenizer(), "Q", "none")
    assert "Reasoning: low\n" in text
    assert text.endswith("<|channel|>analysis<|message|><|end|>"
                         "<|start|>assistant<|channel|>final<|message|>")


def test_prefilled_generation_is_all_answer_and_spends_nothing():
    assert parse_prefilled([11, RETURN], decode) == ("", "Paris", 0, True)
    assert parse_prefilled([11], decode) == ("", "Paris", 0, False)


def test_smoke_gate_requires_the_none_rung_to_spend_nothing():
    row = {"effort": "none", "answer": "x", "finish_reason": "stop", "answer_complete": True,
           "correct_full": True, "output_tokens": 3}
    check_smoke([{**row, "reasoning_tokens": 0}], ("none",))
    with pytest.raises(AssertionError, match="none"):
        check_smoke([{**row, "reasoning_tokens": 4}], ("none",))
