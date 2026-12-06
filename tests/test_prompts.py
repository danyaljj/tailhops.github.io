"""Which question each label asks, and the prompt that asks it."""

import pytest

from comptail.data.schema import Entity, TwoHopItem
from comptail.eval.prompts import build_prompt, golds_for, labels

ITEM = TwoHopItem(
    item_id="t-1", dataset="work_author_birthplace",
    question="Who is the mother of the director of film Foo?",
    head=Entity("Foo"), bridge=Entity("Jane Director"), answer=Entity("Mary Mother"),
    sub_q_a="director of Foo?", sub_q_b="mother of Jane Director?",
)


def test_the_prompt_ends_on_the_question_after_four_examples():
    prompt = build_prompt(ITEM, "full")
    assert prompt.endswith("Question: " + ITEM.question + "\nAnswer:")
    assert prompt.count("Answer:") == 5


def test_each_hop_asks_its_own_question_and_is_scored_against_its_own_node():
    assert ITEM.sub_q_a in build_prompt(ITEM, "a") and ITEM.sub_q_b not in build_prompt(ITEM, "a")
    assert golds_for(ITEM, "a") == ITEM.bridge.surface_forms()
    assert golds_for(ITEM, "full") == golds_for(ITEM, "b") == ITEM.answer.surface_forms()
    assert [name for name, _ in labels(ITEM)] == ["full", "a", "b"]


def test_an_unknown_label_is_an_error():
    with pytest.raises(ValueError):
        build_prompt(ITEM, "c")
