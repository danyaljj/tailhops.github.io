"""Offline tests for the composed-question-only eval path (no single-hop or prefix controls)."""

from comptail.data.schema import Entity, MultiHopItem
from comptail.eval.fullonly import (
    FullOnlyResult,
    dump_full_results,
    load_full_results,
    run_full_only,
    score_full,
)
from comptail.eval.model import Generation
from comptail.eval.runner import Condition


def _item(n_hops: int = 3) -> MultiHopItem:
    nodes = tuple(Entity(name=f"n{k}", qid=f"Q{k}") for k in range(n_hops + 1))
    return MultiHopItem(
        item_id="s-Q1", dataset="s", question="composed?", nodes=nodes,
        sub_questions=tuple(f"hop {k}?" for k in range(n_hops)),
        prefix_questions=tuple(f"prefix {k}?" for k in range(2, n_hops)),
    )


class _FakeBackend:
    """Returns the gold answer of node0 (wrong) for every prompt, and counts generations issued."""

    def __init__(self, text: str):
        self.text = text
        self.n_calls = 0

    def generate_many(self, prompts, *, max_new_tokens=32):
        self.n_calls = len(prompts)
        return [Generation(text=self.text) for _ in prompts]


def test_score_full_checks_only_the_answer_node():
    item = _item(3)
    gen = Generation(text="n3")
    r = score_full(item, gen, reasoning=False, model="m", effort=None)
    assert r.correct_full and r.n_hops == 3
    wrong = score_full(item, Generation(text="n1"), reasoning=False, model="m", effort=None)
    assert not wrong.correct_full


def test_run_full_only_issues_exactly_one_generation_per_item():
    items = [_item(2), _item(3), _item(8)]
    backend = _FakeBackend("n2")
    results = run_full_only(items, backend, Condition.DIRECT, model="m")
    assert backend.n_calls == len(items)
    assert len(results) == len(items)


def test_dump_and_load_full_results_roundtrip(tmp_path):
    results = [
        FullOnlyResult(item_id="a", dataset="s", n_hops=3, correct_full=True, model="m"),
        FullOnlyResult(item_id="b", dataset="s", n_hops=3, correct_full=False, model="m"),
    ]
    path = dump_full_results(results, tmp_path / "results_full_s.jsonl")
    back = load_full_results(path)
    assert [r.item_id for r in back] == ["a", "b"]
    assert back[0].correct_full and not back[1].correct_full
