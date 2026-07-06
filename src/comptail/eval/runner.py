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
from comptail.eval.scoring import is_correct

logger = logging.getLogger(__name__)


class Condition(str, Enum):
    DIRECT = "direct"     # single-pass, no scaffolding — the core condition
    COT = "cot"           # chain-of-thought (H3)
    RETRIEVAL = "retrieval"  # retrieval-augmented (H3)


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
) -> ItemResult:
    """Assemble one `ItemResult` from the three generations. Shared by the
    single-item path and the batched `run_eval` so scoring stays identical."""
    return ItemResult(
        item_id=item.item_id,
        dataset=item.dataset,
        condition=condition.value,
        # 2-hop and hop B are scored against the answer; hop A against the bridge.
        correct_2hop=is_correct(gen_2hop.text, item.answer.surface_forms()),
        correct_a=is_correct(gen_a.text, item.bridge.surface_forms()),
        correct_b=is_correct(gen_b.text, item.answer.surface_forms()),
        conf_2hop=_mean_logprob(gen_2hop),
    )


def run_eval(
    items: Sequence[TwoHopItem],
    backend: ModelBackend,
    condition: Condition = Condition.DIRECT,
    *,
    max_new_tokens: int = 32,
    out_path: str | Path | None = None,
) -> list[ItemResult]:
    """Evaluate a whole dataset in one batched pass.

    Items without both single-hop controls are skipped (the penalty needs acc_A
    and acc_B). All 3 prompts per surviving item are flattened into a single
    `generate_many` call so vLLM batches the entire run, then re-grouped and
    scored. Writes JSONL to `out_path` if given.
    """
    usable = [it for it in items if it.has_subquestions()]
    dropped = len(items) - len(usable)
    if dropped:
        logger.warning("skipping %d/%d items lacking sub-questions", dropped, len(items))

    prompts: list[str] = []
    for it in usable:
        prompts.append(build_prompt(it, "2hop", condition))
        prompts.append(build_prompt(it, "a", condition))
        prompts.append(build_prompt(it, "b", condition))

    gens = backend.generate_many(prompts, max_new_tokens=max_new_tokens)

    results = [
        _score_item(it, condition, gens[3 * i], gens[3 * i + 1], gens[3 * i + 2])
        for i, it in enumerate(usable)
    ]

    if out_path is not None:
        from comptail.eval.io import dump_results

        dump_results(results, out_path)
    return results
