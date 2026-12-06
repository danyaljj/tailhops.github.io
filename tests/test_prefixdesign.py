from comptail.analysis.prefixcensus import question_hash
from comptail.analysis.prefixdesign import truncate


def test_prefix_truncates_answer_and_controls():
    raw = {"item_id": "source-Q1", "dataset": "source", "question": "full",
           "nodes": [{"name": str(i)} for i in range(5)],
           "sub_questions": ["a", "b", "c", "d"],
           "prefix_questions": ["two", "three"], "head_qualifier": "1990"}
    out = truncate(raw, 2, False, f"{question_hash('two'):016x}", "head_bridge_answer")
    assert out["question"] == "two"
    assert out["answer"] == {"name": "2"}
    assert (out["sub_q_a"], out["sub_q_b"]) == ("a", "b")
    assert "nodes" not in out
    assert len(raw["nodes"]) == 5


def test_native_twohop_preserves_schema():
    raw = {"item_id": "old", "question": "native", "head": {"name": "h"},
           "bridge": {"name": "b"}, "answer": {"name": "a"}}
    out = truncate(raw, 2, True, f"{question_hash('native'):016x}", "h_b_a")
    assert out["answer"] == raw["answer"]
    assert "nodes" not in out


def test_deeper_prefix_preserves_qualifier_and_earlier_prefixes():
    raw = {"item_id": "old", "question": "full", "nodes": list(range(6)),
           "sub_questions": list("abcde"), "prefix_questions": ["two", "three", "four"],
           "head_qualifier": "1990"}
    out = truncate(raw, 3, False, f"{question_hash('three'):016x}", "h_a_b_c")
    assert out["nodes"] == [0, 1, 2, 3]
    assert out["sub_questions"] == list("abc")
    assert out["prefix_questions"] == ["two"]
    assert out["head_qualifier"] == "1990"


def test_allocate_spreads_evenly_and_passes_the_surplus_on():
    from comptail.analysis.prefixdesign import allocate

    assert allocate({"a": 1, "b": 10, "c": 10}, 9) == {"a": 1, "b": 4, "c": 4}
    assert allocate({"a": 2, "b": 3}, 99) == {"a": 2, "b": 3}


def test_a_cell_is_drawn_evenly_across_chains_and_reproducibly():
    import pandas as pd

    from comptail.analysis.prefixdesign import draw_bucket

    cell = pd.DataFrame({"item_id": ["a", "b", "c", "d"], "split": ["s", "s", "t", "t"]})
    first = draw_bucket(cell, 2, 0, 2, "d1")
    pd.testing.assert_frame_equal(first, draw_bucket(cell, 2, 0, 2, "d1"))
    assert first.groupby("split").size().to_dict() == {"s": 1, "t": 1}
    assert first.pi_item.eq(0.5).all()
    # Each item of a two-item chain should be drawn about half the time.
    wins = sum("a" in set(draw_bucket(cell, 2, seed, 2, "d1").item_id) for seed in range(600))
    assert 250 < wins < 350
    assert draw_bucket(cell, 99, 0, 2, "d1").pi_item.eq(1).all()
