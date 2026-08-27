"""Offline unit tests for DIRECT prompt construction (no model)."""

import pytest

from comptail.data.schema import Entity, TwoHopItem
from comptail.eval.runner import Condition, build_prompt

ITEM = TwoHopItem(
    item_id="t-1",
    dataset="work_author_birthplace",
    question="Who is the mother of the director of film Foo?",
    head=Entity("Foo"),
    bridge=Entity("Jane Director"),
    answer=Entity("Mary Mother"),
    sub_q_a="director of Foo?",
    sub_q_b="mother of Jane Director?",
)


def test_2hop_prompt_ends_with_target_question_and_answer_cue():
    p = build_prompt(ITEM, "full", Condition.DIRECT)
    assert p.rstrip().endswith("Question: " + ITEM.question + "\nAnswer:")
    # few-shot exemplars present
    assert p.count("Answer:") >= 5


def test_hop_a_uses_sub_q_a():
    p = build_prompt(ITEM, "a", Condition.DIRECT)
    assert ITEM.sub_q_a in p
    assert ITEM.sub_q_b not in p


def test_hop_b_uses_sub_q_b():
    p = build_prompt(ITEM, "b", Condition.DIRECT)
    assert ITEM.sub_q_b in p


def test_deterministic():
    assert build_prompt(ITEM, "full", Condition.DIRECT) == build_prompt(
        ITEM, "full", Condition.DIRECT
    )


def test_unknown_which_raises():
    with pytest.raises(ValueError):
        build_prompt(ITEM, "c", Condition.DIRECT)


def test_cot_condition_not_implemented():
    with pytest.raises(NotImplementedError):
        build_prompt(ITEM, "full", Condition.COT)
