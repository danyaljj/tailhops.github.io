"""Offline tests that a 3-hop `MultiHopItem` flows through eval, results IO, penalty and pvtable."""

import json

import pytest

from comptail.analysis.penalty import (
    PenaltyStats,
    item_penalty,
    penalty_over_group,
)
from comptail.data.schema import Entity, MultiHopItem
from comptail.eval.io import dump_results, load_results, result_to_dict
from comptail.eval.model import Generation
from comptail.eval.runner import (
    Condition,
    golds_for,
    hops_for,
    item_trace,
    question_for,
    run_eval,
    score_item,
)
from comptail.freq.pvtable import build_multihop_row, multihop_fieldnames


def _item(i: int = 1) -> MultiHopItem:
    return MultiHopItem(
        item_id=f"invention_inventor_school_year-Q{i}",
        dataset="invention_inventor_school_year",
        question="In what year was the university founded where the inventor of zipper studied?",
        nodes=(
            Entity(name="zipper", qid="Q1", wiki_title="Zipper"),
            Entity(name="Whitcomb L. Judson", qid="Q2", wiki_title="Whitcomb L. Judson"),
            Entity(name="Knox College", qid="Q3", wiki_title="Knox College (Illinois)"),
            Entity(name="1837"),
        ),
        sub_questions=(
            "Who invented zipper?",
            "Where did Whitcomb L. Judson study?",
            "In what year was Knox College founded?",
        ),
        reasoning_type="3hop_template",
    )


class _FakeBackend:
    """Answers every hop of the invention chain correctly, so run_eval can be exercised offline."""

    def __init__(self, answers=None):
        self._answers = answers or [
            "1837", "Whitcomb L. Judson", "Knox College", "1837",
        ]

    def generate_many(self, prompts, *, max_new_tokens=64):
        n = len(self._answers)
        return [
            Generation(text=f"Answer: {self._answers[k % n]}", token_logprobs=[-0.1])
            for k, _ in enumerate(prompts)
        ]

    def generate(self, prompt, *, max_new_tokens=64):
        return self.generate_many([prompt])[0]


def test_hop_labels_extend_past_two_hops():
    assert hops_for(_item()) == ("full", "a", "b", "c")


def test_each_hop_asks_its_own_sub_question():
    item = _item()
    assert question_for(item, "full") == item.question
    assert question_for(item, "a") == "Who invented zipper?"
    assert question_for(item, "c") == "In what year was Knox College founded?"


def test_an_out_of_range_hop_label_is_rejected():
    with pytest.raises(ValueError, match="which must be one of"):
        question_for(_item(), "d")


def test_hop_gold_is_the_next_node_along_the_chain():
    item = _item()
    assert golds_for(item, "a") == ("Whitcomb L. Judson",)
    assert golds_for(item, "b") == ("Knox College",)
    assert golds_for(item, "c") == ("1837",)
    # The composed question is scored against the answer, like every 2-hop run.
    assert golds_for(item, "full") == ("1837",)


def test_score_item_records_one_flag_per_hop():
    gens = [Generation(text=t) for t in
            ("1837", "Whitcomb L. Judson", "Knox College", "1837")]
    r = score_item(_item(), Condition.DIRECT, *gens)
    assert r.correct_hops == (True, True, True)
    assert r.correct_full is True
    assert r.n_hops == 3


def test_a_wrong_middle_hop_shows_up_in_correct_hops():
    gens = [Generation(text=t) for t in ("1837", "Whitcomb L. Judson", "Wrong College", "1837")]
    r = score_item(_item(), Condition.DIRECT, *gens)
    assert r.correct_hops == (True, False, True)


def test_three_hop_results_roundtrip_through_jsonl(tmp_path):
    gens = [Generation(text=t) for t in ("1837", "Whitcomb L. Judson", "Wrong", "1837")]
    r = score_item(_item(), Condition.DIRECT, *gens)
    path = dump_results([r], tmp_path / "results.jsonl")
    assert load_results(path) == [r]
    assert json.loads(path.read_text().strip())["correct_hops"] == [True, False, True]


def test_every_result_carries_its_hop_account_whatever_the_length():
    from comptail.eval.runner import ItemResult

    d = result_to_dict(ItemResult("a-1", "work_author_birthplace", "direct", True, (True, False)))
    assert d["correct_hops"] == [True, False]
    assert d["correct_prefixes"] == []
    assert "correct_a" not in d and "correct_2hop" not in d


def test_run_eval_drives_four_generations_per_three_hop_item(tmp_path):
    out = tmp_path / "results.jsonl"
    results = run_eval([_item(1), _item(2)], _FakeBackend(), out_path=out)
    assert len(results) == 2
    assert all(r.correct_hops == (True, True, True) for r in results)
    assert len(out.read_text().strip().splitlines()) == 2


def test_traces_carry_one_hop_entry_per_label():
    gens = [Generation(text=t) for t in ("1837", "Whitcomb L. Judson", "Knox College", "1837")]
    trace = item_trace(_item(), *gens, reasoning=False, model="m", effort=None)
    assert [h.which for h in trace.hops] == ["full", "a", "b", "c"]
    assert [h.gold for h in trace.hops] == [
        "1837", "Whitcomb L. Judson", "Knox College", "1837"
    ]


# --- penalty -----------------------------------------------------------------
def test_full_penalty_is_measured_against_the_product_over_every_hop():
    assert item_penalty(True, (True, True, True)) == pytest.approx(0.0)
    assert item_penalty(False, (True, True, True)) == pytest.approx(-1.0)
    # Any failed hop zeroes the independent baseline, so a correct chain scores +1.
    assert item_penalty(True, (True, False, True)) == pytest.approx(1.0)


def test_chain_penalty_over_a_group():
    stats = penalty_over_group(
        correct_full=[True, False, False, False],
        correct_hops=[
            (True, True, True), (True, True, False), (True, False, True), (True, True, True),
        ],
    )
    assert isinstance(stats, PenaltyStats)
    assert stats.n == 4
    assert stats.n_hops == 3
    assert stats.acc_full == pytest.approx(0.25)
    assert stats.acc_hops == pytest.approx((1.0, 0.75, 0.75))
    assert stats.expected_independent == pytest.approx(0.5625)
    assert stats.penalty == pytest.approx(0.25 - 0.5625)


def test_a_ragged_group_is_rejected():
    with pytest.raises(ValueError, match="same hop count"):
        penalty_over_group([True, True], [(True, True), (True, True, True)])


def test_headroom_gates_a_collapsed_product():
    assert not penalty_over_group([False], [(True, False, True)]).has_headroom
    assert penalty_over_group([True], [(True, True, True)]).has_headroom


# --- pageview table ----------------------------------------------------------
class _FakeViews:
    def __init__(self, by_title):
        self._by_title = by_title

    def views_for_entity(self, entity):
        return self._by_title[entity.name]


def test_the_pageview_row_skips_the_literal_terminal():
    client = _FakeViews({"zipper": 814, "Whitcomb L. Judson": 9000, "Knox College": 40000})
    row = build_multihop_row(_item(), client)
    assert row["node0"] == "zipper"
    assert row["pv_node0"] == 814
    assert row["f_node2"] == 40000
    # The year is carried for readability but has no pv_/f_ column of its own.
    assert row["answer"] == "1837"
    assert "pv_node3" not in row
    assert row["min_path_freq"] == 814
    # The bridge minimum excludes the head, since the thesis is about the intermediates.
    assert row["min_bridge_freq"] == 9000


def test_multihop_fieldnames_cover_every_measurable_node():
    cols = multihop_fieldnames(3)
    assert [c for c in cols if c.startswith("node")] == ["node0", "node1", "node2"]
    assert "min_bridge_freq" in cols and "min_path_freq" in cols
    assert "pv_node3" not in cols


# --- the marginal penalty: prefix questions ----------------------------------
def _item_with_prefix() -> MultiHopItem:
    base = _item()
    return MultiHopItem(
        item_id=base.item_id,
        dataset=base.dataset,
        question=base.question,
        nodes=base.nodes,
        sub_questions=base.sub_questions,
        prefix_questions=("Where did the inventor of zipper study?",),
        reasoning_type=base.reasoning_type,
    )


def test_a_prefix_question_adds_its_own_label():
    assert hops_for(_item_with_prefix()) == ("full", "a", "b", "c", "p2")
    # Without one the item asks nothing extra, so a 2-hop run is unchanged.
    assert hops_for(_item()) == ("full", "a", "b", "c")


def test_the_prefix_is_scored_against_the_node_it_stops_at():
    item = _item_with_prefix()
    assert question_for(item, "p2") == "Where did the inventor of zipper study?"
    assert golds_for(item, "p2") == ("Knox College",)


def test_an_unknown_prefix_label_is_rejected():
    with pytest.raises(ValueError, match="which must be one of"):
        question_for(_item_with_prefix(), "p3")


def test_score_item_separates_prefixes_from_hops():
    gens = [Generation(text=t) for t in
            ("1837", "Whitcomb L. Judson", "Knox College", "1837", "Knox College")]
    r = score_item(_item_with_prefix(), Condition.DIRECT, *gens)
    assert r.correct_hops == (True, True, True)
    assert r.correct_prefixes == (True,)


def test_prefixes_roundtrip_and_stay_absent_for_two_hop_files(tmp_path):
    gens = [Generation(text=t) for t in
            ("1837", "Whitcomb L. Judson", "Knox College", "1837", "Wrong")]
    r = score_item(_item_with_prefix(), Condition.DIRECT, *gens)
    path = dump_results([r], tmp_path / "r.jsonl")
    assert load_results(path) == [r]
    assert json.loads(path.read_text().strip())["correct_prefixes"] == [False]

    from comptail.eval.runner import ItemResult
    # A 2-hop item has no composition step to isolate, so its prefix account is empty, not absent.
    assert result_to_dict(
        ItemResult("a-1", "work_author_birthplace", "direct", True, (True, False))
    )["correct_prefixes"] == []


def test_marginal_penalty_isolates_the_last_composition_step():
    from comptail.analysis.penalty import item_penalty_marginal

    # The prefix and the last hop are both known, but composing them fails.
    assert item_penalty_marginal(False, True, True) == pytest.approx(-1.0)
    assert item_penalty_marginal(True, True, True) == pytest.approx(0.0)


def test_chain_stats_expose_both_penalties():
    stats = penalty_over_group(
        correct_full=[True, False, False, False],
        correct_hops=[(True, True, True)] * 4,
        correct_prefixes=[(True,), (True,), (True,), (False,)],
    )
    assert stats.acc_prefixes == pytest.approx((0.75,))
    # full penalty against the product of all three hops
    assert stats.penalty == pytest.approx(0.25 - 1.0)
    # marginal penalty against prefix x last hop only
    assert stats.expected_marginal == pytest.approx(0.75)
    assert stats.penalty_marginal == pytest.approx(0.25 - 0.75)


def test_marginal_penalty_is_none_when_no_prefix_was_asked():
    stats = penalty_over_group([True], [(True, True, True)])
    assert stats.acc_prefixes == ()
    assert stats.penalty_marginal is None


# --- the canonical axis adapter ----------------------------------------------
def test_a_chain_freq_table_gains_the_axes_every_figure_reads():
    import pandas as pd

    from comptail.freq.pvtable import add_canonical_axes, node_axes

    df = pd.DataFrame({
        "item_id": ["x-1"],
        "pv_node0": [814], "pv_node1": [9000], "pv_node2": [40000],
        "min_bridge_freq": [9000], "min_path_freq": [814],
    })
    assert node_axes(df) == ["pv_node0", "pv_node1", "pv_node2"]
    out = add_canonical_axes(df)
    assert out.pv_head.iloc[0] == 814
    # `bridge` is the minimum over the intermediates, the axis H2 stratifies on.
    assert out.pv_bridge.iloc[0] == 9000
    # `answer` is the last MEASURABLE node, since the year terminal has no pageview.
    assert out.pv_answer.iloc[0] == 40000
    assert out.f_bridge.iloc[0] == out.pv_bridge.iloc[0]


def test_a_two_hop_table_passes_through_untouched():
    import pandas as pd

    from comptail.freq.pvtable import add_canonical_axes

    df = pd.DataFrame({"item_id": ["x"], "pv_head": [1], "pv_bridge": [2], "pv_answer": [3]})
    assert add_canonical_axes(df) is df


def test_stratification_derives_its_axes_from_a_chain_table():
    import numpy as np
    import pandas as pd

    from comptail.analysis.stratification import (
        assign_scenarios,
        axes_for,
        in_design,
        scenario_counts,
    )

    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "item_id": [f"x-{i}" for i in range(80)],
        "pv_node0": rng.integers(1, 1000, 80),
        "pv_node1": rng.integers(1, 1000, 80),
        "pv_node2": rng.integers(1, 1000, 80),
    })
    assert axes_for(df) == ("pv_node0", "pv_node1", "pv_node2")
    tagged = assign_scenarios(df)
    assert set(tagged.scenario.str.len()) == {3}
    # Tail is the bottom quartile and dense the remainder, so every row still lands in a cell.
    assert in_design(tagged).all()
    assert sum(scenario_counts(tagged).values()) == 80


# --- the N-hop validator -----------------------------------------------------
def test_the_validator_accepts_a_well_formed_chain_item():
    from comptail.data.chains import INVENTION_SCHOOL_SPEC, row_to_item
    from comptail.data.dataset import multihop_to_dict
    from comptail.data.validate import check_multihop_item

    row = {
        k: {"type": "literal", "value": v} for k, v in {
            "n0": "http://www.wikidata.org/entity/Q1", "n0Label": "zipper", "n0Title": "Zipper",
            "n1": "http://www.wikidata.org/entity/Q2", "n1Label": "Judson", "n1Title": "Judson",
            "n2": "http://www.wikidata.org/entity/Q3", "n2Label": "Knox", "n2Title": "Knox",
            "n3": "1837-01-01",
        }.items()
    }
    raw = multihop_to_dict(row_to_item(row, INVENTION_SCHOOL_SPEC))
    assert check_multihop_item(raw, "invention_inventor_school_year") == []


def test_the_validator_flags_a_bridge_leaked_into_the_question():
    from comptail.data.dataset import multihop_to_dict
    from comptail.data.validate import check_multihop_item

    raw = multihop_to_dict(_item_with_prefix())
    raw["question"] = "In what year was Knox College founded, per the inventor of zipper?"
    names = [n for n, _ in check_multihop_item(raw, "invention_inventor_school_year")]
    assert "bridge_leaked_into_question" in names


def test_the_validator_allows_a_literal_terminal_without_a_qid():
    from comptail.data.dataset import multihop_to_dict
    from comptail.data.validate import check_multihop_item

    names = [n for n, _ in check_multihop_item(multihop_to_dict(_item()), "")]
    # The year node legitimately has neither a QID nor a wiki_title.
    assert "missing_qid" not in names
    assert "missing_wiki_title" not in names


def test_the_validator_flags_a_missing_intermediate_qid():
    from comptail.data.dataset import multihop_to_dict
    from comptail.data.validate import check_multihop_item

    raw = multihop_to_dict(_item())
    raw["nodes"][1]["qid"] = None
    names = [n for n, _ in check_multihop_item(raw, "")]
    assert "missing_qid" in names


def test_the_geometric_mean_axis_reads_either_table_shape():
    import pandas as pd

    from comptail.freq.pvtable import add_geomean_axis, geomean_freq, path_axes

    chain = pd.DataFrame({"pv_node0": [10.0], "pv_node1": [100.0], "pv_node2": [1000.0]})
    assert path_axes(chain) == ["pv_node0", "pv_node1", "pv_node2"]
    assert geomean_freq(chain).iloc[0] == pytest.approx(100.0)

    # A 2-hop table has no node columns, and its f_* mirror is the last fallback.
    two_hop = pd.DataFrame({"pv_head": [1.0], "pv_bridge": [10.0], "pv_answer": [100.0]})
    assert geomean_freq(two_hop).iloc[0] == pytest.approx(10.0)
    mirror = two_hop.rename(columns=lambda c: c.replace("pv_", "f_"))
    assert path_axes(mirror) == ["f_head", "f_bridge", "f_answer"]

    assert add_geomean_axis(chain)["pv_geomean"].iloc[0] == pytest.approx(100.0)


def test_a_zero_pageview_node_is_floored_rather_than_zeroing_the_path():
    import pandas as pd

    from comptail.freq.pvtable import geomean_freq

    # ~5% of work_author_school_year's works have no pageview at all, and a bare product would
    # send the
    # whole item to zero, where the log-scaled popularity axis then drops it.
    df = pd.DataFrame({"pv_node0": [0.0], "pv_node1": [100.0], "pv_node2": [10_000.0]})
    assert geomean_freq(df).iloc[0] == pytest.approx(100.0)
