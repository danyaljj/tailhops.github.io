"""Run Muse-Glimmer-30B closed-book over the evaluation set, reading its answers off ATEM tokens."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from comptail.eval.vllm_sweep import NONE, NONE_DIAL, PROMPT_DATE, ChatFormat, Decode, main

MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "cec94fcfd6512f2cfe708138c32533b346ea4f69"
EFFORTS = ("low", "medium", "high", "xhigh")
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0,
            "presence_penalty": 0.0, "seed": 0}
# ATEM's special tokens; a message is <|start|>assistant to=recipient<|message|>body<|eom|>.
SPECIAL = {"<|end_of_text|>": 200001, "<|eom|>": 200007, "<|eot|>": 200008,
           "<|start|>": 200022, "<|message|>": 200023}
START, MESSAGE, EOM, EOT = (SPECIAL[k] for k in ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>"))
STOP_IDS = [EOT, SPECIAL["<|end_of_text|>"]]
# For the thinking-off level: an empty message to itself, then the start of the reply to the user.
NO_THINK_PREFILL = " to=self<|message|><|eom|><|start|>assistant to=user<|message|>"


def parse_atem(tokens: Sequence[int], decode: Decode) -> tuple[str, str, int, bool]:
    """Split the output into (reasoning, final answer, reasoning tokens, answer was closed)."""
    tokens = list(tokens)
    reasoning: list[str] = []
    pos = 0
    while pos < len(tokens):
        seg = pos
        if tokens[pos] == START:
            pos += 1
        if MESSAGE not in tokens[pos:]:
            break
        head_end = tokens.index(MESSAGE, pos)
        header = decode(tokens[pos:head_end]).replace("assistant", "").strip()
        start = head_end + 1
        stop = next((i for i in range(start, len(tokens)) if tokens[i] in (EOM, EOT, START)),
                    len(tokens))
        body = decode(tokens[start:stop])
        if header in ("to=user", ""):
            closed = stop < len(tokens) and tokens[stop] == EOT
            return "\n".join(reasoning), body, seg, closed
        reasoning.append(body)
        pos = stop + 1 if tokens[stop:stop + 1] != [START] else stop
    return "\n".join(reasoning), "", len(tokens), False


def parse_prefilled(tokens: Sequence[int], decode: Decode) -> tuple[str, str, int, bool]:
    """Read an output that began inside the prefilled reply, so it holds no reasoning."""
    tokens = list(tokens)
    stop = next((i for i, t in enumerate(tokens) if t in (EOM, EOT, START)), len(tokens))
    return "", decode(tokens[:stop]), 0, stop < len(tokens) and tokens[stop] == EOT


def render_prompt(tokenizer: Any, user: str, effort: str) -> str:
    """Render one chat prompt with the template's date pinned."""
    dial = NONE_DIAL if effort == NONE else effort
    text = tokenizer.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                         add_generation_prompt=True, reasoning_strength=dial,
                                         current_date=PROMPT_DATE)
    assert f"Current date: {PROMPT_DATE}." in text, "Unexpected chat template"
    assert f"Reasoning strength: {dial}." in text, "Unexpected chat template"
    return text + NO_THINK_PREFILL if effort == NONE else text


def answered(tokens: list[int], final: str, closed: bool) -> bool:
    """Whether a normally stopped output holds an answer.

    vLLM can drop the stop token it matched, so a non-empty reply that did not end on a message
    break counts as closed.
    """
    return closed or (bool(final) and tokens[-1:] != [EOM])


FORMAT = ChatFormat(
    model=MODEL, revision=REVISION, efforts=EFFORTS, sampling=SAMPLING, stop_ids=STOP_IDS,
    prefill=NO_THINK_PREFILL, render_prompt=render_prompt, parse=parse_atem,
    parse_prefilled=parse_prefilled, answered=answered,
    llm_options={"dtype": "bfloat16", "limit_mm_per_prompt": {"image": 0, "video": 0}},
    special_ids=SPECIAL,
)

if __name__ == "__main__":
    main(FORMAT, __doc__)
