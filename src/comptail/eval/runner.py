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

from dataclasses import dataclass
from enum import Enum

from comptail.data.schema import TwoHopItem
from comptail.eval.model import ModelBackend
from comptail.eval.scoring import is_correct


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


def build_prompt(item: TwoHopItem, which: str, condition: Condition) -> str:
    """Construct the prompt for hop `which` in ("2hop", "a", "b").

    TODO: base-model-appropriate few-shot framing (no instruct template), plus
    CoT / retrieval variants for H3.
    """
    raise NotImplementedError("prompt construction not yet implemented")


def evaluate_item(
    item: TwoHopItem,
    backend: ModelBackend,
    condition: Condition = Condition.DIRECT,
) -> ItemResult:
    """Evaluate one item across the 2-hop question and both single-hop controls."""
    gen_2hop = backend.generate(build_prompt(item, "2hop", condition))
    gen_a = backend.generate(build_prompt(item, "a", condition))
    gen_b = backend.generate(build_prompt(item, "b", condition))
    return ItemResult(
        item_id=item.item_id,
        dataset=item.dataset,
        condition=condition.value,
        correct_2hop=is_correct(gen_2hop.text, item.answer.surface_forms()),
        correct_a=is_correct(gen_a.text, item.bridge.surface_forms()),
        correct_b=is_correct(gen_b.text, item.answer.surface_forms()),
    )
