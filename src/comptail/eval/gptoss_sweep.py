"""Run gpt-oss-20b closed-book over the evaluation set, reading its answers off Harmony tokens."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from comptail.eval.sampling import sampling_config
from comptail.eval.vllm_sweep import NONE, NONE_DIAL, PROMPT_DATE, ChatFormat, Decode, main

MODEL = "openai/gpt-oss-20b"
REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
EFFORTS = ("low", "medium", "high")
# Harmony's special tokens; a message is <|channel|>name<|message|>body, then end or return.
CHANNEL, MESSAGE, END, RETURN, CALL = 200005, 200008, 200007, 200002, 200012
STOP_IDS = [RETURN, CALL, 199999]
# For the thinking-off level: an empty reasoning message, then the start of the final answer.
NO_THINK_PREFILL = ("<|channel|>analysis<|message|><|end|>"
                    "<|start|>assistant<|channel|>final<|message|>")


def parse_harmony(tokens: Sequence[int], decode: Decode) -> tuple[str, str, int, bool]:
    """Split the output into (reasoning, final answer, reasoning tokens, answer was returned)."""
    tokens = list(tokens)
    reasoning: list[str] = []
    pos = 0
    while pos < len(tokens):
        if tokens[pos] != CHANNEL or MESSAGE not in tokens[pos:]:
            pos += 1
            continue
        start = tokens.index(MESSAGE, pos) + 1
        stop = next((i for i in range(start, len(tokens)) if tokens[i] in (END, RETURN, CALL)),
                    len(tokens))
        body = decode(tokens[start:stop])
        if decode(tokens[pos + 1:start - 1]).strip().split(" ")[0] == "final":
            return "\n".join(reasoning), body, pos, stop < len(tokens) and tokens[stop] == RETURN
        reasoning.append(body)
        pos = stop + 1
    return "\n".join(reasoning), "", len(tokens), False


def parse_prefilled(tokens: Sequence[int], decode: Decode) -> tuple[str, str, int, bool]:
    """Read an output that began inside the prefilled final answer, so it holds no reasoning."""
    tokens = list(tokens)
    stop = next((i for i, t in enumerate(tokens) if t in (END, RETURN, CALL)), len(tokens))
    return "", decode(tokens[:stop]), 0, stop < len(tokens) and tokens[stop] == RETURN


def render_prompt(tokenizer: Any, user: str, effort: str) -> str:
    """Render one chat prompt with the template's date pinned."""
    dial = NONE_DIAL if effort == NONE else effort
    text = tokenizer.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                         add_generation_prompt=True, reasoning_effort=dial)
    text, dated = re.subn(r"Current date: \d{4}-\d{2}-\d{2}", f"Current date: {PROMPT_DATE}", text)
    assert dated == 1 and f"Reasoning: {dial}\n" in text, "Unexpected chat template"
    return text + NO_THINK_PREFILL if effort == NONE else text


FORMAT = ChatFormat(
    model=MODEL, revision=REVISION, efforts=EFFORTS,
    sampling=sampling_config(MODEL, thinking=True),
    stop_ids=STOP_IDS, prefill=NO_THINK_PREFILL, render_prompt=render_prompt,
    parse=parse_harmony, parse_prefilled=parse_prefilled,
    answered=lambda tokens, final, returned: returned,
)

if __name__ == "__main__":
    main(FORMAT, __doc__)
