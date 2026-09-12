"""Offline tests for the stage-1 hop screen: dedup, sharding, resumption and the known vector."""

import csv
import json

from comptail.data.schema import Entity, MultiHopItem, TwoHopItem
from comptail.data.split import item_to_dict, multihop_to_dict
from comptail.eval.hopscreen import (
    done_path,
    encode_known,
    hop_questions,
    known_vector,
    load_answers,
    load_questions,
    part_path,
    plan,
    screen_prompt,
    screen_shard,
    shard_of,
    write_known,
)
from comptail.eval.model import Generation
from comptail.eval.runner import build_chat_prompt


def _chain(qid: str, bridge: str = "Brandeis University") -> MultiHopItem:
    nodes = (Entity("Bud Collins", qid), Entity(bridge, "Q2", aliases=(bridge.split()[0],)),
             Entity("Israel Goldstein", "Q3"), Entity("Jerusalem", "Q4"))
    return MultiHopItem(
        item_id=f"alpha_beta_gamma_delta-{qid}", dataset="alpha_beta_gamma_delta",
        question="q?", nodes=nodes,
        sub_questions=("Who employed Bud Collins?", f"Who founded {bridge}?",
                       "Where did Israel Goldstein die?"),
        prefix_questions=("p2?",),
    )


class _Fake:
    """A backend that answers with the question's last word, counting what it was asked."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    def generate_many(self, prompts, *, max_new_tokens=64):
        self.asked += prompts
        return [Generation(text=f"Answer: {p.split('?')[0].split()[-1]}") for p in prompts]


def test_screen_prompt_is_the_sweeps_none_rung_prompt():
    item = _chain("Q1")
    assert screen_prompt(item.sub_questions[1]) == build_chat_prompt(item, "b", "none")


def test_hop_questions_read_both_item_layouts():
    two = TwoHopItem("s-Q1", "s", "q", Entity("a"), Entity("b"), Entity("c"),
                     sub_q_a="A?", sub_q_b="B?")
    assert hop_questions(two) == ["A?", "B?"]
    assert hop_questions(_chain("Q1")) == list(_chain("Q1").sub_questions)


def test_shards_partition_the_list_whatever_is_on_disk():
    qs = [f"q{i}" for i in range(23)]
    parts = [shard_of(qs, s, 4) for s in range(4)]
    assert sorted(q for p in parts for q in p) == sorted(qs)
    assert sum(len(p) for p in parts) == len(qs)


def test_screen_shard_resumes_without_reasking_and_marks_done(tmp_path):
    qs = [f"Where is q{i}?" for i in range(10)]
    first = _Fake()
    # Simulate a walltime kill: one answered row and a torn line.
    path = part_path(tmp_path, 1, 2)
    path.write_text(json.dumps({"q": qs[1], "text": "x", "extracted": "x"}) + "\n{\"q\": \"Wh")
    assert screen_shard(qs, first, tmp_path, 1, 2, chunk=2) == 4
    assert len(first.asked) == 4 and all(p.endswith(first.asked[0][-20:]) for p in first.asked)
    assert done_path(tmp_path, 1, 2).exists()
    again = _Fake()
    assert screen_shard(qs, again, tmp_path, 1, 2) == 0 and not again.asked
    assert set(load_answers(tmp_path)) == set(qs[1::2])


def test_known_vector_scores_aliases_and_marks_unscreened():
    item = _chain("Q1")
    answers = {item.sub_questions[0]: "Brandeis", item.sub_questions[1]: "Rabbi Wise"}
    vec = known_vector(item, answers)
    assert vec == (True, False, None)
    assert encode_known(vec) == "+-?"


def test_plan_dedups_across_items_and_write_known_maps_back(tmp_path):
    pool = tmp_path / "3-hop" / "alpha_beta_gamma_delta"
    pool.mkdir(parents=True)
    items = [_chain("Q1"), _chain("Q9"), _chain("Q5", bridge="Tufts")]
    with (pool / "items.jsonl").open("w") as fh:
        for it in items:
            fh.write(json.dumps(multihop_to_dict(it)) + "\n")
    two = tmp_path / "2-hop" / "one_two_three"
    two.mkdir(parents=True)
    t = TwoHopItem("one_two_three-Q7", "one_two_three", "q", Entity("a"), Entity("Paris"),
                   Entity("France"), sub_q_a="Where?", sub_q_b="Which country?")
    (two / "items.jsonl").write_text(json.dumps(item_to_dict(t)) + "\n")

    meta = plan(root=tmp_path)
    # Three chains share two of their three hops; "Tufts" adds one question; the 2-hop adds two.
    assert (meta["items"], meta["sub_questions"], meta["unique"]) == (4, 11, 6)
    qs = load_questions(root=tmp_path)
    assert qs == sorted(qs)

    answers = {q: "Brandeis University Jerusalem Paris" for q in qs}
    assert write_known("Qwen/Qwen3.5-9B", answers, root=tmp_path) == 4
    known = tmp_path / "hopscreen" / "qwen-qwen3.5-9b" / "known" / "3-hop"
    rows = list(csv.DictReader((known / "alpha_beta_gamma_delta.csv").open()))
    assert [r["known"] for r in rows] == ["+-+", "+-+", "--+"]
    assert [r["all_known"] for r in rows] == ["0", "0", "0"]
