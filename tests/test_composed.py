"""The gateway's composed-only sweep spends one request per sampled item."""

import json

from comptail.data.schema import Entity, TwoHopItem
from comptail.eval import composed
from comptail.eval.model import Generation


def test_composed_run_sends_only_full_question(monkeypatch, tmp_path):
    item = TwoHopItem(
        item_id="one", dataset="work_author_birthplace",
        question="Where was the author of Foo born?",
        head=Entity("Foo"), bridge=Entity("Jane Author"), answer=Entity("Springfield"),
        sub_q_a="Who wrote Foo?", sub_q_b="Where was Jane Author born?",
    )
    monkeypatch.setattr(composed, "load_split_items", lambda _: [item])

    class Backend:
        def generate_iter(self, prompts):
            assert len(prompts) == 1
            assert item.question in prompts[0]
            assert item.sub_q_a not in prompts[0]
            yield 0, Generation(text="Springfield")

    composed.run_split(item.dataset, Backend(), "@cf/qwen/qwen3.8-27b", "none", tmp_path)
    result_path = next(tmp_path.rglob("results_*.jsonl"))
    row = json.loads(result_path.read_text().strip())
    assert row["correct_full"] is True
    assert row["question_scope"] == "composed_only"
    assert json.loads((result_path.parent / "run_meta.json").read_text())["n_items"] == 1
