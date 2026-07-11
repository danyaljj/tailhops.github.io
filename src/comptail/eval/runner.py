"""Run the 2-hop question and its two single-hop controls for each item.

For every `TwoHopItem` this produces three booleans:
  * `correct_2hop`  — full chain, single pass (implicit composition, the core condition)
  * `correct_a`     — head -> bridge asked alone
  * `correct_b`     — bridge -> answer asked alone

acc_A and acc_B are what let the compositional penalty separate *composition
failure* from *plain missing knowledge*. Prompt conditions (direct / CoT /
retrieval) are selectable for H3.

STATUS: orchestration stubbed on top of the working `scoring` module and the
`ModelBackend` interface. Fill in prompt construction + the eval loop.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from comptail.data.schema import TwoHopItem
from comptail.eval.model import Generation, ModelBackend
from comptail.eval.scoring import extract_final_answer, is_correct

logger = logging.getLogger(__name__)


class Condition(str, Enum):
    DIRECT = "direct"     # single-pass, no scaffolding — the core condition
    COT = "cot"           # chain-of-thought (H3)
    RETRIEVAL = "retrieval"  # retrieval-augmented (H3)


# Reasoning-effort ladder for chat/thinking models (e.g. Qwen3): each level maps
# to (enable_thinking, max_new_tokens). The token cap is the effort lever — it
# bounds the `<think>` budget plus the final answer. `none` disables the trace and
# behaves like DIRECT; the rest scale the thinking budget up. Ordered low->high.
EFFORT_LEVELS: dict[str, tuple[bool, int]] = {
    "none": (False, 64),
    "low": (True, 640),
    "medium": (True, 1152),
    "high": (True, 4160),
    "xhigh": (True, 8256),
}

# System prompt + per-mode user-message suffixes for the chat/reasoning path.
REASONING_SYSTEM = (
    "You are a helpful assistant. Answer each question with a short, factual answer."
)
_THINK_INSTRUCTION = (
    " Think step by step, then end your reply with the final answer on its own "
    "line in the form 'Answer: <answer>'."
)
_TERSE_INSTRUCTION = " Reply with only the short final answer, nothing else."


@dataclass
class ItemResult:
    item_id: str
    dataset: str
    condition: str
    correct_2hop: bool
    correct_a: bool
    correct_b: bool
    # optional confidence signals from token logprobs for the calibration diagnostic
    conf_2hop: float | None = None
    # provenance for multi-model / multi-effort sweeps (empty/None for legacy runs)
    model: str = ""
    effort: str | None = None


@dataclass
class HopTrace:
    """The full model output for one hop, kept for inspection (not scoring).

    `text` is the raw generation *including* the `<think>...</think>` block, so we
    can read what the model actually reasoned. `n_gen_tokens` is how many tokens it
    produced and `trace_closed` whether it emitted `</think>` before the budget ran
    out — together these say whether more reasoning effort was actually *spent*,
    which is the first thing to check when accuracy is flat across the ladder.
    """

    which: str            # "2hop" | "a" | "b"
    question: str
    gold: str             # primary gold surface form (bridge for hop A, else answer)
    text: str             # raw generation, incl. the <think> trace
    extracted: str        # extract_final_answer(text) — what was scored
    correct: bool
    n_gen_tokens: int     # generated length (proxy for effort actually used)
    trace_closed: bool    # </think> seen -> finished thinking before the cap


@dataclass
class ItemTrace:
    item_id: str
    dataset: str
    model: str
    effort: str | None
    hops: list[HopTrace]


# Few-shot exemplars for the DIRECT condition. Base OLMo is not instruction-tuned,
# so the Q/A pattern itself (not an instruction) does the framing. Kept entity-
# disjoint from the 2Wiki/MuSiQue eval sets to avoid answer leakage, and the
# single-hop shots mirror the terse noun-phrase style of `sub_q_a`/`sub_q_b`
# ("director of X?") so the model is primed for that phrasing.
_SHOTS_2HOP: tuple[tuple[str, str], ...] = (
    ("Who directed the film in which Leonardo DiCaprio played Jack Dawson?", "James Cameron"),
    ("What is the capital of the country where the Eiffel Tower is located?", "Paris"),
    ("Who wrote the novel that the film Blade Runner is based on?", "Philip K. Dick"),
    ("In which city was the composer of the Ninth Symphony born?", "Bonn"),
)
_SHOTS_SINGLE: tuple[tuple[str, str], ...] = (
    ("director of Jurassic Park?", "Steven Spielberg"),
    ("capital of Italy?", "Rome"),
    ("author of Hamlet?", "William Shakespeare"),
    ("country of Mount Kilimanjaro?", "Tanzania"),
)

_HEADER = "Answer each question with a short, factual answer.\n\n"


def _question_for(item: TwoHopItem, which: str) -> str:
    if which == "2hop":
        return item.question
    if which == "a":
        if item.sub_q_a is None:
            raise ValueError(f"item {item.item_id} has no sub_q_a")
        return item.sub_q_a
    if which == "b":
        if item.sub_q_b is None:
            raise ValueError(f"item {item.item_id} has no sub_q_b")
        return item.sub_q_b
    raise ValueError(f"which must be one of '2hop'/'a'/'b', got {which!r}")


def build_prompt(item: TwoHopItem, which: str, condition: Condition) -> str:
    """Construct the prompt for hop `which` in ("2hop", "a", "b").

    DIRECT: a fixed few-shot preamble (composite shots for the 2-hop question,
    single-hop shots for the a/b controls) followed by the target question ending
    in "Answer:", which the base model completes on one line. CoT / retrieval
    (H3) are not implemented.
    """
    if condition is not Condition.DIRECT:
        raise NotImplementedError(f"{condition.value} prompts not yet implemented (H3)")
    shots = _SHOTS_2HOP if which == "2hop" else _SHOTS_SINGLE
    question = _question_for(item, which)
    lines = [_HEADER]
    for q, a in shots:
        lines.append(f"Question: {q}\nAnswer: {a}\n\n")
    lines.append(f"Question: {question}\nAnswer:")
    return "".join(lines)


def build_chat_prompt(item: TwoHopItem, which: str, effort: str) -> str:
    """User-message text for the chat/reasoning path (the backend supplies the
    system prompt and chat template). `effort` selects a step-by-step instruction
    (thinking levels) or a terse-answer instruction (`none`)."""
    question = _question_for(item, which)
    think, _ = EFFORT_LEVELS[effort]
    instruction = _THINK_INSTRUCTION if think else _TERSE_INSTRUCTION
    return f"{question}{instruction}"


def _mean_logprob(gen: Generation) -> float | None:
    lps = gen.token_logprobs
    return sum(lps) / len(lps) if lps else None


def evaluate_item(
    item: TwoHopItem,
    backend: ModelBackend,
    condition: Condition = Condition.DIRECT,
) -> ItemResult:
    """Evaluate one item across the 2-hop question and both single-hop controls."""
    gen_2hop = backend.generate(build_prompt(item, "2hop", condition))
    gen_a = backend.generate(build_prompt(item, "a", condition))
    gen_b = backend.generate(build_prompt(item, "b", condition))
    return _score_item(item, condition, gen_2hop, gen_a, gen_b)


def _score_item(
    item: TwoHopItem,
    condition: Condition,
    gen_2hop: Generation,
    gen_a: Generation,
    gen_b: Generation,
    *,
    reasoning: bool = False,
    model: str = "",
    effort: str | None = None,
) -> ItemResult:
    """Assemble one `ItemResult` from the three generations. Shared by the
    single-item path and the batched `run_eval` so scoring stays identical.

    In `reasoning` mode the generation carries a `<think>` trace + `Answer:`
    marker, so the final answer is extracted before matching."""
    pick = extract_final_answer if reasoning else (lambda t: t)
    return ItemResult(
        item_id=item.item_id,
        dataset=item.dataset,
        condition=condition.value,
        # 2-hop and hop B are scored against the answer; hop A against the bridge.
        correct_2hop=is_correct(pick(gen_2hop.text), item.answer.surface_forms()),
        correct_a=is_correct(pick(gen_a.text), item.bridge.surface_forms()),
        correct_b=is_correct(pick(gen_b.text), item.answer.surface_forms()),
        conf_2hop=_mean_logprob(gen_2hop),
        model=model,
        effort=effort,
    )


def _item_trace(
    item: TwoHopItem,
    gen_2hop: Generation,
    gen_a: Generation,
    gen_b: Generation,
    *,
    reasoning: bool,
    model: str,
    effort: str | None,
) -> ItemTrace:
    """Bundle the three raw generations for one item into an `ItemTrace`."""
    pick = extract_final_answer if reasoning else (lambda t: t)
    specs = (
        ("2hop", gen_2hop, item.answer.surface_forms()),
        ("a", gen_a, item.bridge.surface_forms()),
        ("b", gen_b, item.answer.surface_forms()),
    )
    hops = [
        HopTrace(
            which=which,
            question=_question_for(item, which),
            gold=golds[0] if golds else "",
            text=gen.text,
            extracted=pick(gen.text),
            correct=is_correct(pick(gen.text), golds),
            n_gen_tokens=len(gen.tokens),
            trace_closed="</think>" in gen.text,
        )
        for which, gen, golds in specs
    ]
    return ItemTrace(
        item_id=item.item_id, dataset=item.dataset, model=model, effort=effort, hops=hops
    )


def run_eval(
    items: Sequence[TwoHopItem],
    backend: ModelBackend,
    condition: Condition = Condition.DIRECT,
    *,
    effort: str | None = None,
    model: str = "",
    max_new_tokens: int = 32,
    out_path: str | Path | None = None,
    traces_path: str | Path | None = None,
) -> list[ItemResult]:
    """Evaluate a whole dataset in one batched pass.

    Items without both single-hop controls are skipped (the penalty needs acc_A
    and acc_B). All 3 prompts per surviving item are flattened into a single
    `generate_many` call so vLLM batches the entire run, then re-grouped and
    scored. Writes JSONL to `out_path` if given.

    Reasoning mode (`effort` set): builds chat prompts, takes the token budget from
    `EFFORT_LEVELS`, records `model`/`effort` provenance, and extracts the final
    answer from the `<think>` trace before scoring. `effort="none"` is DIRECT with
    no trace; any other level is a chain-of-thought (COT) condition.

    `traces_path`: if given, also freeze the raw generations (full `<think>` traces
    + generated-token counts) there — the substrate for inspecting *why* accuracy
    moves (or doesn't) as reasoning effort changes. Independent of `out_path`.
    """
    reasoning = effort is not None
    if reasoning:
        if effort not in EFFORT_LEVELS:
            raise ValueError(f"unknown effort {effort!r}; choose from {list(EFFORT_LEVELS)}")
        _, max_new_tokens = EFFORT_LEVELS[effort]
        condition = Condition.DIRECT if effort == "none" else Condition.COT

    usable = [it for it in items if it.has_subquestions()]
    dropped = len(items) - len(usable)
    if dropped:
        logger.warning("skipping %d/%d items lacking sub-questions", dropped, len(items))

    prompts: list[str] = []
    for it in usable:
        for which in ("2hop", "a", "b"):
            prompts.append(
                build_chat_prompt(it, which, effort)  # type: ignore[arg-type]
                if reasoning
                else build_prompt(it, which, condition)
            )

    gens = backend.generate_many(prompts, max_new_tokens=max_new_tokens)

    results = [
        _score_item(
            it,
            condition,
            gens[3 * i],
            gens[3 * i + 1],
            gens[3 * i + 2],
            reasoning=reasoning,
            model=model,
            effort=effort,
        )
        for i, it in enumerate(usable)
    ]

    if out_path is not None:
        from comptail.eval.io import dump_results

        dump_results(results, out_path)

    if traces_path is not None:
        from comptail.eval.io import dump_traces

        traces = [
            _item_trace(
                it, gens[3 * i], gens[3 * i + 1], gens[3 * i + 2],
                reasoning=reasoning, model=model, effort=effort,
            )
            for i, it in enumerate(usable)
        ]
        dump_traces(traces, traces_path)
    return results
