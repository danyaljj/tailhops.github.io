"""Offline unit tests for the parallel-composition spec and its tuple -> item mapping (no
network).
"""

import pandas as pd
import pytest

from comptail.analysis import plots
from comptail.analysis.stratification import axes_for
from comptail.data.dataset import dump_graph_items, graph_from_dict, graph_to_dict, load_graph_items
from comptail.data.graphs import (
    GRAPH_SPECS,
    Combinator,
    GraphSpec,
    Leg,
    build_graph_items,
    draw_tuples,
    edge_labels,
    graph_hop_specs,
    graph_questions,
    is_leg_label,
    partition_option_collisions,
    partition_shared_nodes,
    tuple_to_item,
    winning_leg,
)
from comptail.data.schema import Entity, MultiHopItem, TwoHopItem
from comptail.data.validate import check_graph_item
from comptail.eval import runner
from comptail.eval.model import Generation

POOL = "work_author_school_year"


def _source(work, author, school, year, n=1):
    """One `work -> author -> school -> year` item, the leg every test here composes."""
    return MultiHopItem(
        item_id=f"{POOL}-Q{n}0",
        dataset=POOL,
        question=f"In what year was the school founded where the author of {work} studied?",
        nodes=(
            Entity(name=work, qid=f"Q{n}0", wiki_title=work),
            Entity(name=author, qid=f"Q{n}1", wiki_title=author),
            Entity(name=school, qid=f"Q{n}2", wiki_title=school),
            Entity(name=str(year)),
        ),
        sub_questions=(
            f"Who was the author of {work}?",
            f"Where did {author} study?",
            f"In what year was {school} founded?",
        ),
        prefix_questions=(f"Where did the author of {work} study?",),
        reasoning_type="3hop_template",
        aliases_expanded=True,
    )


SPEC = GraphSpec(
    legs=(Leg(pool=POOL), Leg(pool=POOL)),
    combinator=Combinator.COMPARE,
    order="min",
    question_tmpl="Of {head1} and {head2}, which author studied at the older school?",
    combine_q_tmpl=(
        "{head1}'s school opened in {value1} and {head2}'s in {value2}. Which is older?"
    ),
)

A = _source("Dubliners", "James Joyce", "University College Dublin", 1854, n=1)
B = _source("Middlemarch", "George Eliot", "Bedford College", 1849, n=2)


@pytest.fixture(autouse=True)
def _register(monkeypatch):
    """This module's spec stands in for the registered one, whose templates are the real pool's."""
    monkeypatch.setitem(GRAPH_SPECS, SPEC.key, SPEC)


def _item(order=(0, 1), sources=None):
    return tuple_to_item(sources or [A, B], SPEC, order)


# --- the spec's own guards ---------------------------------------------------
def test_a_parallel_question_needs_at_least_two_legs():
    with pytest.raises(ValueError, match="at least two legs"):
        GraphSpec(
            legs=(Leg(pool=POOL),),
            combinator=Combinator.COMPARE,
            question_tmpl="{head1}?",
            combine_q_tmpl="{value1}?",
        )


def test_the_composed_question_may_not_name_a_leg_value():
    with pytest.raises(ValueError, match="may name only"):
        GraphSpec(
            legs=(Leg(pool=POOL), Leg(pool=POOL)),
            combinator=Combinator.COMPARE,
            question_tmpl="Of {head1} and {head2}, which beats {value1}?",
            combine_q_tmpl="{value1} vs {value2}?",
        )


def test_the_combinator_control_must_state_a_leg_value():
    """Without a value it repeats the composed question instead of isolating the combination."""
    with pytest.raises(ValueError, match="repeats the composed question"):
        GraphSpec(
            legs=(Leg(pool=POOL), Leg(pool=POOL)),
            combinator=Combinator.COMPARE,
            question_tmpl="Of {head1} and {head2}, which?",
            combine_q_tmpl="Of {head1} and {head2}, which?",
        )


def test_only_a_join_may_carry_a_free_leg():
    with pytest.raises(ValueError, match="only a join"):
        GraphSpec(
            legs=(Leg(pool=POOL), Leg(pool=POOL, bound=False)),
            combinator=Combinator.COMPARE,
            question_tmpl="{head1}?",
            combine_q_tmpl="{value1} {value2}?",
        )


def test_the_slug_states_the_combinator_its_width_and_its_pool():
    assert SPEC.key == "cmp2_work_author_school_year"


# --- the edge account --------------------------------------------------------
def test_every_leg_edge_plus_the_combination_is_a_hop():
    item = _item()
    # Two legs of three hops each, then the combination itself.
    assert edge_labels(item) == ("a", "b", "c", "d", "e", "f", "g")
    assert item.n_hops == 7


def test_each_edge_scores_against_its_own_target_node():
    item = _item()
    golds = {label: item.nodes[idx].name for label, idx in graph_hop_specs(item)}
    assert golds["a"] == "James Joyce"
    assert golds["c"] == "1854"
    assert golds["d"] == "George Eliot"
    assert golds["f"] == "1849"
    # 1849 is the earlier founding, so the `min` comparison answers with leg 2's head.
    assert golds["g"] == golds["full"] == "Middlemarch"


def test_a_leg_control_is_the_source_pools_composed_question_verbatim():
    """The width-vs-depth contrast is only exact if the leg is asked in the pool's own words."""
    item = _item()
    questions = graph_questions(item)
    assert questions["p1"] == A.question
    assert questions["p2"] == B.question
    golds = {label: item.nodes[idx].name for label, idx in graph_hop_specs(item)}
    assert golds["p1"] == "1854"


def test_the_leg_sub_questions_are_inherited_unchanged():
    item = _item()
    assert item.sub_questions[:3] == A.sub_questions
    assert item.sub_questions[3:6] == B.sub_questions


# --- the combinator ----------------------------------------------------------
def test_the_earlier_year_wins_a_min_comparison():
    assert winning_leg(SPEC, [Entity(name="1854"), Entity(name="1849")]) == 1


def test_a_tie_has_no_unique_answer_and_is_dropped():
    assert winning_leg(SPEC, [Entity(name="1900"), Entity(name="1900")]) is None
    assert tuple_to_item([A, _source("X", "Y", "Z", 1854, n=3)], SPEC, (0, 1)) is None


def test_an_unparseable_terminal_is_dropped_rather_than_ordered_by_string():
    assert winning_leg(SPEC, [Entity(name="1854"), Entity(name="unknown")]) is None


def test_the_answer_duplicates_the_winning_head_and_is_not_measured():
    item = _item()
    assert item.answer.qid == B.nodes[0].qid
    # Six entity nodes across two legs; the appended answer repeats one of them.
    assert item.measurable == (0, 1, 2, 4, 5, 6)
    assert len(item.nodes) == 9


# --- the screens -------------------------------------------------------------
def test_two_options_the_matcher_cannot_separate_are_dropped():
    same = _source("Dubliners II", "Ann Other", "Some School", 1900, n=4)
    item = tuple_to_item([A, same], SPEC, (0, 1))
    kept, colliding = partition_option_collisions([item])
    assert not kept and len(colliding) == 1


def test_legs_running_through_one_entity_are_dropped():
    shared = _source("Ulysses", "James Joyce", "Another School", 1900, n=1)
    item = tuple_to_item([A, shared], SPEC, (0, 1))
    kept, overlapping = partition_shared_nodes([item])
    assert not kept and len(overlapping) == 1


# --- sampling ----------------------------------------------------------------
def test_a_homogeneous_draw_never_reuses_a_source_item():
    pool = [_source(f"W{i}", f"A{i}", f"S{i}", 1800 + i, n=i) for i in range(10)]
    drawn = draw_tuples([pool, pool], seed=0)
    used = [src.item_id for group, _ in drawn for src in group]
    assert len(used) == len(set(used)) == 10


def test_the_same_seed_draws_the_same_pool():
    pool = [_source(f"W{i}", f"A{i}", f"S{i}", 1800 + i, n=i) for i in range(12)]
    one = build_graph_items(SPEC, [pool, pool], seed=7)
    two = build_graph_items(SPEC, [pool, pool], seed=7)
    other = build_graph_items(SPEC, [pool, pool], seed=8)
    assert [i.item_id for i in one] == [i.item_id for i in two]
    assert [i.item_id for i in one] != [i.item_id for i in other]


def test_the_permutation_is_recorded_so_the_answer_position_is_auditable():
    item = _item(order=(1, 0))
    assert item.option_order == (1, 0)


# --- persistence -------------------------------------------------------------
def test_a_graph_item_round_trips_through_jsonl(tmp_path):
    item = _item()
    assert graph_from_dict(graph_to_dict(item)) == item
    path = tmp_path / "items.jsonl"
    dump_graph_items([item], path)
    assert load_graph_items(path) == [item]


# --- the validator -----------------------------------------------------------
def test_a_well_formed_item_reports_nothing():
    assert check_graph_item(graph_to_dict(_item()), SPEC.key) == []


def test_the_re_render_check_actually_fires_on_a_tampered_question():
    """A round trip that cannot fail is a check doing nothing, so prove this one can."""
    raw = graph_to_dict(_item())
    raw["question"] = "Of Dubliners and Middlemarch, which is longer?"
    assert ("template_mismatch", "question") in check_graph_item(raw, SPEC.key)


def test_the_re_render_check_fires_on_a_tampered_combinator_control():
    raw = graph_to_dict(_item())
    raw["sub_questions"] = [*raw["sub_questions"][:-1], "Which is older?"]
    assert ("template_mismatch", "sub_questions[combine]") in check_graph_item(raw, SPEC.key)


def test_the_validator_catches_a_question_naming_its_own_intermediate():
    raw = graph_to_dict(_item())
    raw["question"] = raw["question"] + " (hint: James Joyce)"
    found = check_graph_item(raw, SPEC.key)
    assert ("bridge_leaked_into_question", "James Joyce") in found


def test_the_item_id_names_every_leg_head():
    raw = graph_to_dict(_item())
    assert raw["item_id"] == "cmp2_work_author_school_year-Q10+Q20"
    raw["item_id"] = "cmp2_work_author_school_year-Q10"
    assert any(name == "item_id_mismatch" for name, _ in check_graph_item(raw, SPEC.key))


# --- how the runner and the analysis stack see a parallel item ----------------
def test_the_runner_delegates_to_the_items_own_edge_table():
    item = _item()
    assert runner.hop_specs(item) == graph_hop_specs(item)
    assert runner.question_for(item, "g") == item.sub_questions[-1]
    assert runner.question_for(item, "p2") == B.question
    assert runner.n_hops_of(item) == 7


def test_an_unknown_label_still_names_the_ones_a_parallel_item_has():
    with pytest.raises(ValueError, match="which must be one of"):
        runner.question_for(_item(), "zz")


def test_the_chain_label_algebra_is_untouched():
    """Every pool already on disk depends on these exact tuples, so pin them."""
    two_hop = TwoHopItem(
        item_id="x", dataset="d", question="q?",
        head=Entity(name="H", qid="Q1"), bridge=Entity(name="B", qid="Q2"),
        answer=Entity(name="A", qid="Q3"), sub_q_a="a?", sub_q_b="b?",
    )
    assert runner.hop_specs(two_hop) == (("full", 2), ("a", 1), ("b", 2))
    assert runner.hop_specs(A) == (("full", 3), ("a", 1), ("b", 2), ("c", 3), ("p2", 2))


def test_the_sixteenth_edge_is_an_edge_and_not_a_leg_control():
    """Edge 16's letter is `p`, so a bare `startswith("p")` would file it as a leg control."""
    assert is_leg_label("p1") and is_leg_label("p12")
    assert not is_leg_label("p") and not is_leg_label("a")


def test_edges_land_in_correct_hops_and_legs_in_correct_prefixes():
    item = _item()
    gens = [
        Generation(text=item.nodes[idx].name) for _, idx in graph_hop_specs(item)
    ]
    result = runner.score_item(item, runner.Condition.DIRECT, gens[0], *gens[1:])
    # Seven edges, two legs — the combination is an edge, not a prefix.
    assert len(result.correct_hops) == 7
    assert len(result.correct_prefixes) == 2
    assert result.correct_full is True


def test_the_composed_question_and_the_combination_both_take_the_multi_fact_shots():
    item = _item()
    assert runner.asks_composed(item, "full")
    assert runner.asks_composed(item, "g")
    assert runner.asks_composed(item, "p1")
    assert not runner.asks_composed(item, "a")
    # A chain's prefixes keep the single-fact shots, so its prompts stay byte-identical.
    assert not runner.asks_composed(A, "p2")


def test_the_design_stratifies_by_leg_not_by_node():
    """2**nodes is a design no pool can fill, so a parallel table splits on its legs."""
    df = pd.DataFrame({
        "pv_node0": [1, 2], "pv_node1": [3, 4], "pv_node2": [5, 6],
        "pv_node3": [7, 8], "pv_node4": [9, 10], "pv_node5": [11, 12],
        "pv_leg0": [2.0, 3.0], "pv_leg1": [4.0, 5.0],
    })
    assert axes_for(df) == ("pv_leg0", "pv_leg1")


def test_a_parallel_pools_figure_slots_are_its_legs():
    assert plots.chain_shape(SPEC.key) == (7, ("leg1", "leg2"))
    # The nested dense->tail ladder follows the slot count rather than the 2-hop three.
    assert plots.compare_scenarios(SPEC.key) == ("dd", "dt", "tt")
    # Both three-slot pools keep the ladder the ramps were validated against, unchanged.
    assert plots.compare_scenarios("work_author_birthplace") == plots.COMPARE_SCENARIOS
    assert plots.compare_scenarios("work_author_school_year") == plots.COMPARE_SCENARIOS


def test_the_hop_legend_names_the_leg_each_edge_belongs_to():
    labels = plots.hop_labels(SPEC.key)
    assert len(labels) == 7
    assert labels[0].startswith("acc_A (L1 work→author)")
    assert labels[3].startswith("acc_D (L2 work→author)")
    assert labels[-1] == "acc_G (compare)"
