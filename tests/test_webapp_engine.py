"""The webapp recomputes the relgraph estimate rather than reading the skeleton file, so these
pin its numbers to `build_skeletons`' own.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from comptail.data import metapath
from comptail.data.relgraph import Property, build_skeletons

# `webapp/` is a directory beside the package rather than part of it, so the module is loaded by
# path instead of imported.
_SPEC = importlib.util.spec_from_file_location(
    "webapp_engine", Path(__file__).resolve().parents[1] / "webapp" / "engine.py")
assert _SPEC and _SPEC.loader
engine = importlib.util.module_from_spec(_SPEC)
# `@dataclass` resolves annotations through `sys.modules`, so the module must be registered first.
sys.modules[_SPEC.name] = engine
_SPEC.loader.exec_module(engine)


def _prop(pid: str, **kw: object) -> Property:
    """A healthy property that clears every gate, so a test can fail one at a time."""
    base = dict(label=pid.lower(), datatype="WikibaseItem", n_rows=100_000, n_subjects=80_000,
                n_objects=50_000, n_single=72_000, n_sitelinked_subj=40_000,
                n_sitelinked_obj=30_000)
    return Property(pid=pid, **{**base, **kw})  # type: ignore[arg-type]


@pytest.fixture
def graph() -> object:
    """A three-property graph whose classes chain A -> B -> C, built without touching disk."""
    props = {
        "P1": _prop("P1"),
        "P2": _prop("P2", n_rows=60_000, n_subjects=50_000, n_objects=30_000, n_single=45_000),
        "P3": _prop("P3", datatype="Time", n_objects=20_000),
    }
    subj_sigs = {"P1": {"Q1": 800}, "P2": {"Q2": 500}, "P3": {"Q2": 200, "Q3": 400}}
    obj_sigs = {"P1": {"Q2": 700, "Q9": 100}, "P2": {"Q3": 480}, "P3": {}}
    class_sizes = {"Q1": 1_000_000, "Q2": 900_000, "Q3": 700_000, "Q9": 10_000}
    g = engine.Graph.build(props, subj_sigs, obj_sigs, class_sizes, set())
    g.subj_sigs, g.obj_sigs, g.class_sizes = subj_sigs, obj_sigs, class_sizes
    return g, (props, subj_sigs, obj_sigs, class_sizes)


def _from_file(inputs: tuple, relations: str, extend_top: int = 0) -> object:
    """The same skeleton as `relgraph` would write into the csv, found by its relation string."""
    props, subj_sigs, obj_sigs, class_sizes = inputs
    for skel in build_skeletons(props, obj_sigs, subj_sigs, class_sizes, set(),
                                min_rows=0, extend_top=extend_top):
        if skel.relations == relations:
            return skel
    raise AssertionError(f"{relations} not enumerated")


@pytest.mark.parametrize("relations,extend", [("P1>P2", 0), ("P1>P3", 0), ("P1>P2>P3", 10)])
def test_the_live_estimate_matches_the_enumerated_skeleton(graph, relations, extend):
    g, inputs = graph
    live = engine.estimate_chain(g, relations.split(">"))
    filed = _from_file(inputs, relations, extend)
    # The generalized form multiplies the same terms in a different order, so the two agree to
    # floating-point associativity rather than bit for bit.
    for name in ("est_rows", "est_pool"):
        assert getattr(live, name) == pytest.approx(getattr(filed, name), rel=1e-12)
    assert replace(live, est_rows=0.0, est_pool=0.0) == replace(filed, est_rows=0.0, est_pool=0.0)


def test_a_repeated_relation_is_rejected_wherever_it_sits(graph):
    g, _ = graph
    assert engine.estimate_chain(g, ["P1", "P2", "P1"]).reject == "same_property"


def test_a_literal_cannot_sit_mid_chain(graph):
    g, _ = graph
    assert engine.estimate_chain(g, ["P1", "P3", "P2"]).reject == "nonentity_middle"


def test_ranking_stops_at_a_literal_terminal(graph):
    g, _ = graph
    assert engine.rank_next(g, ["P1", "P3"]) == []


def test_ranking_offers_every_usable_hop_and_orders_by_projected_pool(graph):
    g, _ = graph
    rows = engine.rank_next(g, ["P1"], rejected=True)
    assert {r["pid"] for r in rows} == {"P1", "P2", "P3"}
    assert [r["est_pool"] for r in rows] == sorted((r["est_pool"] for r in rows), reverse=True)


def test_the_added_hop_carries_its_own_junction_reach(graph):
    g, _ = graph
    forward = {r["pid"]: r["reach"] for r in engine.rank_next(g, ["P1"], rejected=True)}
    backward = {r["pid"]: r["reach"] for r in engine.rank_prev(g, ["P2"], rejected=True)}
    # `P1 > P2` is one junction, so composing it either way reports the same number.
    assert forward["P2"] == pytest.approx(backward["P1"])


def test_a_measurement_round_trips_through_its_cache(tmp_path):
    path = tmp_path / "measured.csv"
    rows = {
        ("P1", "P2"): engine.Measurement(
            relations="P1>P2", heads=100, pool=90, rows=120, bridges=40, answers=12,
            top5_bridge_share=0.03, colliding_head_frac=0.01, top1_answer_share=0.04,
            answer_entropy=8.5, seconds=9.5, measured_at="2026-08-10T12:00:00"),
        ("P1", "P3"): engine.Measurement(relations="P1>P3", error="RuntimeError: 429"),
    }
    engine.save_measurements(rows, path)
    back = engine.load_measurements(path)
    assert back[("P1", "P2")] == rows[("P1", "P2")]
    # An errored measurement keeps its reason and reads its unmeasured numbers back as NaN.
    assert back[("P1", "P3")].error == "RuntimeError: 429"
    assert math.isnan(back[("P1", "P3")].top5_bridge_share)


def test_an_unmeasured_or_failed_chain_reports_no_real_pool(graph, tmp_path):
    g, _ = graph
    assert engine._measured_pool(g, ["P1", "P2"]) is None
    g.measured[("P1", "P2")] = engine.Measurement(relations="P1>P2", pool=7, error="boom")
    assert engine._measured_pool(g, ["P1", "P2"]) is None
    g.measured[("P1", "P2")] = engine.Measurement(relations="P1>P2", pool=7)
    assert engine._measured_pool(g, ["P1", "P2"]) == 7


def test_the_measurement_flags_only_the_gates_it_can_decide():
    clean = engine.Measurement(relations="P1>P2", top5_bridge_share=0.02,
                               colliding_head_frac=0.01)
    assert clean.flags == []
    bad = engine.Measurement(relations="P1>P2", top5_bridge_share=0.4, colliding_head_frac=0.2)
    assert bad.flags == ["bridge_concentration", "head_collisions"]
    # An unmeasured share is NaN, which must fail the gate rather than pass it.
    assert "bridge_concentration" in engine.Measurement(relations="P1>P2").flags


def _measure(relations: str, pool: int, **kw: object) -> object:
    """A clean measurement of one chain, so a leaderboard test can fail one field at a time."""
    base = dict(heads=pool * 2, rows=pool * 3, bridges=pool // 2, answers=pool // 10,
                top5_bridge_share=0.02, colliding_head_frac=0.01, measured_at="2026-08-10T12:00:00")
    return engine.Measurement(relations=relations, pool=pool, **{**base, **kw})  # type: ignore[arg-type]


@pytest.fixture
def measured(graph) -> object:
    """The same graph with a handful of chains measured at two lengths, one of them a failure."""
    g, _ = graph
    for m in [_measure("P1>P2", 900), _measure("P1>P3", 500), _measure("P2>P3", 100),
              _measure("P1>P2>P3", 300), _measure("P2>P1>P3", 700, top5_bridge_share=0.9),
              engine.Measurement(relations="P1>P1>P3", error="RuntimeError: 429")]:
        g.measured[tuple(m.relations.split(">"))] = m
    return g


def test_the_boards_run_longest_chain_first_and_rank_each_length_by_its_real_pool(measured):
    board = engine.leaderboard(measured)
    assert [grp["n_hops"] for grp in board["groups"]] == [3, 2]
    assert [r["relations"] for r in board["groups"][0]["rows"]] == ["P2>P1>P3", "P1>P2>P3"]
    assert [r["relations"] for r in board["groups"][1]["rows"]] == ["P1>P2", "P1>P3", "P2>P3"]


def test_the_leaderboard_hides_unaskable_chains_by_default_and_says_how_many(measured):
    measured.measured[("P50", "P910")] = _measure("P50>P910", 5_000)
    hidden = engine.leaderboard(measured)
    shown = engine.leaderboard(measured, askable=False)
    assert hidden["unaskable_hidden"] == 1 and shown["unaskable_hidden"] == 0
    assert "P50>P910" not in [r["relations"] for grp in hidden["groups"] for r in grp["rows"]]
    assert "P50>P910" in [r["relations"] for grp in shown["groups"] for r in grp["rows"]]


def test_an_endpoint_failure_is_counted_at_its_length_rather_than_ranked(measured):
    groups = {grp["n_hops"]: grp for grp in engine.leaderboard(measured)["groups"]}
    assert groups[3]["errors"] == 1 and groups[3]["measured"] == 2
    assert "P1>P1>P3" not in [r["relations"] for r in groups[3]["rows"]]


def test_the_frontier_reads_shortest_first_and_takes_the_best_of_every_length(measured):
    # It is a decay with depth, so it runs the other way round from the boards.
    frontier = engine.leaderboard(measured, sort="recent")["frontier"]
    assert [(f["n_hops"], f["best"]) for f in frontier] == [(2, 900), (3, 700)]
    # Its own ordering, not the sorted board's truncated head.
    assert frontier[1]["relations"] == "P2>P1>P3"


def test_a_row_carries_what_the_hop_before_it_cost(measured):
    rows = {r["relations"]: r for grp in engine.leaderboard(measured)["groups"]
            for r in grp["rows"]}
    assert rows["P1>P2>P3"]["parent_pool"] == 900
    assert rows["P1>P2>P3"]["retention"] == pytest.approx(300 / 900)
    # A 2-hop chain has no measured prefix to be read against.
    assert rows["P1>P2"]["parent_pool"] is None and rows["P1>P2"]["retention"] is None


def test_the_clean_filter_drops_a_chain_a_few_bridges_dominate(measured):
    board = engine.leaderboard(measured, clean=True)
    assert [r["relations"] for r in board["groups"][0]["rows"]] == ["P1>P2>P3"]
    # The count follows the filter, so the board's own header cannot overstate what it shows.
    assert board["groups"][0]["measured"] == 1


def test_the_filters_bound_the_boards_by_length_pool_and_relation(measured):
    assert [grp["n_hops"] for grp in engine.leaderboard(measured, hops=2)["groups"]] == [2]
    by_pool = engine.leaderboard(measured, min_pool=600)
    assert sorted(r["pool"] for grp in by_pool["groups"] for r in grp["rows"]) == [700, 900]
    # A query matches any hop of the chain, by pid or by label.
    named = engine.leaderboard(measured, query="p2")
    assert all("P2" in r["pids"] for grp in named["groups"] for r in grp["rows"])
    assert engine.leaderboard(measured, query="nothing")["groups"] == []


def test_a_board_shows_its_head_while_still_counting_the_whole_length(measured):
    grp = engine.leaderboard(measured, limit=1, hops=2)["groups"][0]
    assert len(grp["rows"]) == 1 and grp["measured"] == 3
    assert grp["best"] == 900 and grp["median"] == 500


# --- branching: the legs have to constrain each other ------------------------
def _labels(tmp_path):
    """Class labels that never reach the network, so the generator runs offline."""
    return engine.ClassLabels(path=tmp_path / "labels.csv", online=False)


def test_branching_marks_the_hops_a_combinator_can_use_right_now(graph):
    """A comparison against a Time-terminal leg is completed only by another literal terminal."""
    g, _ = graph
    branch = engine.branch_from([["P1", "P3"], ["P1"]], 1, "compare")
    rows = {r["pid"]: r for r in engine.rank_next(g, ["P1"], branch=branch, rejected=True)}
    assert rows["P3"]["parallel_reject"] == "" and not rows["P3"]["parallel_pending"]
    assert rows["P1"]["parallel_reject"] == rows["P2"]["parallel_reject"] == (
        "uncomparable_terminal")
    # One leg restricts nothing, so the linear composer offers what it always did.
    assert all(r["parallel_reject"] == "" and not r["parallel_pending"]
               for r in engine.rank_next(g, ["P1"], rejected=True))


def test_a_hop_that_cannot_finish_the_question_but_could_lead_to_one_is_still_offered(graph):
    """The gates judge a TERMINAL, so a half-built leg failing one is unfinished, not a dead end."""
    g, _ = graph
    branch = engine.branch_from([["P1", "P3"], ["P1"]], 1, "compare")
    rows = {r["pid"]: r for r in engine.rank_next(g, ["P1"], branch=branch)}
    # P2 leaves an entity terminal a comparison cannot order, but another hop can still fix that.
    assert rows["P2"]["parallel_reject"] == "uncomparable_terminal"
    assert rows["P2"]["parallel_pending"] is True
    # And the hop that finishes the question sorts above the ones that only grow towards it.
    order = [r["pid"] for r in engine.rank_next(g, ["P1"], branch=branch)]
    assert order[0] == "P3"


def test_a_dead_end_is_still_dropped(graph):
    """A literal terminal ends a chain, so a gate it fails can never be fixed by another hop."""
    g, _ = graph
    # Under `intersect` the legs must meet at an entity, and P3 is a Time.
    branch = engine.branch_from([["P1"], ["P1"]], 1, "intersect")
    rows = {r["pid"]: r for r in engine.rank_next(g, ["P1"], branch=branch, rejected=True)}
    assert rows["P3"]["parallel_reject"] == "nonentity_rendezvous"
    assert rows["P3"]["parallel_pending"] is False
    assert "P3" not in {r["pid"] for r in engine.rank_next(g, ["P1"], branch=branch)}


@pytest.fixture
def multi() -> object:
    """A graph carrying a MULTI-VALUED entity property, which no linear chain may contain."""
    props = {
        "P1": _prop("P1"),
        "P2": _prop("P2"),
        "P4": _prop("P4", n_single=8_000),
        "P3": _prop("P3", datatype="Time", n_objects=20_000),
    }
    subj = {"P1": {"Q1": 800}, "P2": {"Q2": 500}, "P4": {"Q2": 500}, "P3": {"Q2": 200}}
    obj = {"P1": {"Q2": 700}, "P2": {"Q2": 480}, "P4": {"Q3": 480}, "P3": {}}
    sizes = {"Q1": 1_000_000, "Q2": 900_000, "Q3": 700_000}
    g = engine.Graph.build(props, subj, obj, sizes, set())
    g.subj_sigs, g.obj_sigs, g.class_sizes = subj, obj, sizes
    return g


def test_an_intersections_rendezvous_hop_is_offered_despite_the_linear_gate(multi):
    """`reject_hop` drops every multi-valued property, which is exactly what an intersection needs
    — without the waiver no hop can ever finish an intersect leg.
    """
    branch = engine.branch_from([["P4"], ["P1"]], 1, "intersect")
    rows = {r["pid"]: r for r in engine.rank_next(multi, ["P1"], branch=branch)}
    assert rows["P4"]["reject"] == "multi_valued" and rows["P4"]["waived"] is True
    # And it is a completion, not another pending step.
    assert rows["P4"]["parallel_reject"] == "" and not rows["P4"]["parallel_pending"]
    # The waiver is the combinator's, so a comparison still drops the same hop.
    compare = engine.branch_from([["P1", "P3"], ["P1"]], 1, "compare")
    assert "P4" not in {r["pid"] for r in engine.rank_next(multi, ["P1"], branch=compare)}


def test_the_waiver_covers_the_legs_last_hop_only(multi):
    """Mid-chain a multi-valued hop breaks the unambiguous-gold rule, whatever the combinator."""
    branch = engine.branch_from([["P4"], ["P1", "P4"]], 1, "intersect")
    assert branch.waives(multi, ["P1", "P4"], "multi_valued") is True
    # The same property one hop from the end is a defect again.
    assert branch.waives(multi, ["P1", "P4", "P2"], "multi_valued") is False
    assert engine.rank_next(multi, ["P1", "P4"], branch=branch) == []


def test_a_leg_still_being_built_is_pending_rather_than_rejected(graph, tmp_path):
    g, _ = graph
    detail = engine.parallel_detail(g, [["P1", "P3"], ["P1"]], "compare", _labels(tmp_path))
    assert detail["reject"] == "uncomparable_terminal" and detail["pending"] is True
    assert [leg["extendable"] for leg in detail["legs"]] == [False, True]
    # A leg that has run out of chain is a real refusal, not an unfinished question.
    done = engine.parallel_detail(g, [["P1", "P3"], ["P1", "P3"]], "intersect", _labels(tmp_path))
    assert done["reject"] == "nonentity_rendezvous" and done["pending"] is False
    assert engine.leg_extendable(g, ["P1", "P3"]) is False


def test_a_leg_row_says_which_leg_the_combinator_cannot_use(graph, tmp_path):
    g, _ = graph
    detail = engine.parallel_detail(g, [["P1", "P3"], ["P1", "P2"]], "compare", _labels(tmp_path))
    assert [leg["reject"] for leg in detail["legs"]] == ["", "uncomparable_terminal"]
    assert detail["reject"] == "uncomparable_terminal"
    # The terminal each leg ends on is what the reason is about, so it travels with the row.
    assert [leg["terminal"]["datatype"] for leg in detail["legs"]] == ["Time", "WikibaseItem"]
    # An unmeasured leg is a structural pass and a pool gap, which are two different columns.
    assert detail["legs"][0]["pool_reject"] == "not_measured"


def test_a_join_marks_the_leg_whose_head_is_the_answer(graph, tmp_path):
    g, _ = graph
    legs = engine.parallel_detail(g, [["P1"], ["P2"]], "join", _labels(tmp_path))["legs"]
    assert [leg["free"] for leg in legs] == [False, True]


def test_a_branch_generates_the_question_it_would_ask(graph, tmp_path):
    """The composed question, every edge control and every leg control, rather than four TODOs."""
    g, _ = graph
    detail = engine.parallel_detail(g, [["P1", "P3"], ["P1", "P3"]], "compare", _labels(tmp_path))
    tmpl = detail["template"]
    assert tmpl["valid"] and "{head1}" in tmpl["question"] and "{head2}" in tmpl["question"]
    assert [q["label"] for q in tmpl["questions"]] == ["full", "a", "b", "c", "d", "e", "p1", "p2"]
    assert "GraphSpec(" in tmpl["source"] and "TODO" not in tmpl["source"]


def test_property_flags_name_every_gate_the_property_alone_fails():
    assert engine.property_flags(_prop("P4", n_rows=10)) == ["thin_property"]
    assert engine.property_flags(_prop("P5", n_single=100)) == ["multi_valued"]
    assert engine.property_flags(_prop("P6", n_objects=5)) == ["low_diversity"]
    assert engine.property_flags(_prop("P7", n_subjects=0, n_objects=0)) == ["not_measured"]


def test_an_unaskable_property_is_flagged_in_the_composer():
    # The composer offers single properties, which no chain-level reject reason ever sees.
    assert "unaskable" in engine.property_flags(_prop("P910"))
    assert "unaskable" not in engine.property_flags(_prop("P50"))


def test_the_properties_panel_hides_unaskable_relations_and_counts_what_it_hid(graph):
    g, _ = graph
    g.props["P910"] = _prop("P910", label="topic's main category")
    askable = engine.search_properties(g, "")
    shown = engine.search_properties(g, "", askable=False)
    assert sorted(r["pid"] for r in askable["rows"]) == ["P1", "P2", "P3"]
    assert askable["unaskable_hidden"] == 1
    assert "P910" in [r["pid"] for r in shown["rows"]] and shown["unaskable_hidden"] == 0


def test_an_unaskable_hop_is_never_offered_by_a_ranked_scan_even_under_show_rejected(graph):
    g, _ = graph
    g.props["P910"] = _prop("P910", label="topic's main category")
    offered = {r["pid"] for r in engine.rank_next(g, ["P1"], rejected=True)}
    assert "P910" not in offered and "P2" in offered
    assert "P910" not in {r["pid"] for r in engine.rank_prev(g, ["P2"], rejected=True)}


# --- building a pool from the composer ------------------------------------------
def test_a_registered_chain_builds_its_reviewed_spec_rather_than_a_generated_one(graph, tmp_path):
    g, _ = graph
    spec = engine.build_spec_for(g, ["P50", "P69", "P571"], _labels(tmp_path))
    assert spec.key == "work_author_school_year"
    assert engine.is_registered(spec)


def test_a_chain_that_is_several_pools_refuses_to_guess_which_one_to_build(graph, tmp_path):
    g, _ = graph
    with pytest.raises(ValueError, match="2 pools"):
        engine.build_spec_for(g, ["P61", "P69", "P571"], _labels(tmp_path))
    named = engine.build_spec_for(g, ["P61", "P69", "P571"], _labels(tmp_path),
                                  "asteroid_discoverer_school_year")
    assert named.key == "asteroid_discoverer_school_year"


def test_an_unregistered_chain_falls_back_to_the_provisional_spec(graph, tmp_path):
    g, _ = graph
    spec = engine.build_spec_for(g, ["P1", "P2"], _labels(tmp_path))
    assert not engine.is_registered(spec)


def test_a_generated_spec_is_blocked_until_the_caller_says_it_reviewed_the_wording(graph,
                                                                                    tmp_path):
    g, _ = graph
    spec = engine.build_spec_for(g, ["P1", "P2"], _labels(tmp_path))
    blockers = {b["reason"]: b["waiver"] for b in engine.build_blockers(g, ["P1", "P2"], spec)}
    assert blockers["provisional"] == "confirm"


def test_a_single_hop_is_blocked_with_no_waiver_at_all(graph, tmp_path):
    g, _ = graph
    spec = engine.build_spec_for(g, ["P1"], _labels(tmp_path))
    blockers = {b["reason"]: b["waiver"] for b in engine.build_blockers(g, ["P1"], spec)}
    assert blockers["single_hop"] == ""


def test_a_chain_the_prior_refuses_is_waivable_because_the_prior_is_not_a_count(graph, tmp_path):
    g, _ = graph
    repeated = engine.build_spec_for(g, ["P1", "P1"], _labels(tmp_path))
    blocker = next(b for b in engine.build_blockers(g, ["P1", "P1"], repeated)
                   if b["reason"] == "rejected")
    assert blocker["waiver"] == "unviable"
    assert "same_property" in blocker["detail"]


def test_a_chain_that_cannot_be_enumerated_at_all_stays_unwaivable(graph, tmp_path):
    g, _ = graph
    # A literal mid-chain has no outgoing edge, so the enumeration is empty by construction rather
    # than merely unpromising.
    assert engine.estimate_chain(g, ["P3", "P1"]).reject == "nonentity_middle"
    spec = engine.build_spec_for(g, ["P3", "P1"], _labels(tmp_path))
    blocker = next(b for b in engine.build_blockers(g, ["P3", "P1"], spec)
                   if b["reason"] == "rejected")
    assert blocker["waiver"] == ""


def test_a_slug_another_chain_already_owns_can_never_be_built_over(graph, tmp_path,
                                                                   monkeypatch):
    g, _ = graph
    spec = engine.build_spec_for(g, ["P1", "P2"], _labels(tmp_path))
    monkeypatch.setattr(engine, "registered_relations", lambda key: ("P9", "P8"))
    reasons = {b["reason"]: b["waiver"] for b in engine.build_blockers(g, ["P1", "P2"], spec)}
    assert reasons["slug_taken"] == ""


def test_a_build_files_itself_by_hop_count_and_refuses_to_overwrite_unasked(graph, tmp_path,
                                                                            monkeypatch):
    g, _ = graph
    from comptail.data import chains

    spec = engine.CHAIN_SPECS["work_author_school_year"]
    monkeypatch.setattr(chains, "fetch_rows", lambda *a, **k: [])
    monkeypatch.setattr(engine, "dump_multihop_items",
                        lambda items, path: Path(path).write_text("{}\n"))
    built = engine.build_split(spec, root=tmp_path)
    # An empty pool is reported rather than written, so a failed build cannot shadow a real one.
    assert built["items"] == 0 and built["wrote"] is False
    out = tmp_path / "3-hop" / "work_author_school_year" / "items.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("{}\n")
    with pytest.raises(FileExistsError):
        engine.build_split(spec, root=tmp_path)
    assert engine.pool_state(spec.key, root=tmp_path)["items"] == 1


# --- the mined walks ----------------------------------------------------------
def _mined(relations: str, head_class: str = "Q5", *, support: int = 400, heads: int = 200,
           answers: int = 120, terminal_dt: str = "") -> object:
    """One walked path whose counts clear the mining gates unless a test bends one."""
    return metapath.Metapath(relations=relations, head_class=head_class, support=support,
                             heads=heads, answers=answers, terminal_dt=terminal_dt,
                             sampled_heads=1_000, measured_at="2026-08-22T10:00:00")


def _walks(tmp_path, rows) -> object:
    """A walk index over one part file, which is the artifact the mining actually writes."""
    metapath.append_metapaths(list(rows), tmp_path / "metapath_edges.part-0.csv")
    return engine.load_walks(tmp_path)


def test_the_walk_graph_is_the_prefix_tree_the_mining_observed(graph, tmp_path):
    """Every drawn edge is a path a head really had, so the tree can hold no hop nobody walked."""
    g, _ = graph
    w = _walks(tmp_path, [_mined("P1"), _mined("P1>P2"), _mined("P1>P3"), _mined("P1>P2>P3")])
    out = engine.walks(w, g, root=["P1"], depth=2)
    assert [n["id"] for n in out["nodes"]] == ["P1>P2", "P1>P3", "P1>P2>P3"]
    assert {(e["source"], e["target"]) for e in out["links"]} == {
        ("P1", "P1>P2"), ("P1", "P1>P3"), ("P1>P2", "P1>P2>P3")}
    assert out["root"]["labels"] == ["p1"] and out["root"]["children"] == 2
    # The forest view is the same tree read from above, so a root is a node with no parent.
    assert [n["id"] for n in engine.walks(w, g, depth=1)["nodes"]] == ["P1"]


def test_a_node_the_gates_drop_is_drawn_only_because_a_kept_path_runs_through_it(graph, tmp_path):
    """78 kept paths have a parent the gates drop, and a tree that hid it would strand them."""
    g, _ = graph
    w = _walks(tmp_path, [_mined("P1"), _mined("P1>P2", support=4_000, heads=200),
                          _mined("P1>P2>P3")])
    out = engine.walks(w, g, root=["P1"], depth=2)
    assert [(n["id"], n["kept"]) for n in out["nodes"]] == [("P1>P2", False), ("P1>P2>P3", True)]
    # Nothing kept below it and the gate stands, so a one-level view drops it outright.
    assert engine.walks(w, g, root=["P1"], depth=1)["nodes"] == []
    assert [n["id"] for n in engine.walks(w, g, root=["P1"], depth=1, gated=False)["nodes"]] \
        == ["P1>P2"]


def test_the_beam_trims_the_ranked_tail_and_counts_what_it_trimmed(graph, tmp_path):
    """A node branches 57 ways at the mean, so what is not drawn has to be said rather than lost."""
    g, _ = graph
    w = _walks(tmp_path, [_mined("P1"), _mined("P1>P2", answers=900), _mined("P1>P3")])
    out = engine.walks(w, g, root=["P1"], depth=1, beam=1)
    assert [n["id"] for n in out["nodes"]] == ["P1>P2"]
    assert out["truncated"] == 1
    assert out["levels"][0]["offered"] == 2 and out["levels"][0]["drawn"] == 1
    # The root still says how many continuations exist, so the beam never reads as a leaf.
    assert out["root"]["children"] == 2


def test_folding_the_head_classes_sums_heads_but_takes_the_largest_answer_count(graph, tmp_path):
    """Two strata's answer sets are not disjoint, so summing them would invent distinct answers."""
    g, _ = graph
    w = _walks(tmp_path, [_mined("P1"), _mined("P1", "Q11424"),
                          _mined("P1>P2", "Q5", heads=200, answers=120),
                          _mined("P1>P2", "Q11424", support=150, heads=50, answers=90)])
    folded = engine.walks(w, g, root=["P1"], depth=1)["nodes"][0]
    assert (folded["heads"], folded["answers"], folded["strata"]) == (250, 120, 2)
    one = engine.walks(w, g, root=["P1"], depth=1, head_class="Q11424")["nodes"][0]
    assert (one["heads"], one["answers"]) == (50, 90)


def test_a_root_nothing_was_mined_under_is_an_error_rather_than_an_empty_tree(graph, tmp_path):
    g, _ = graph
    w = _walks(tmp_path, [_mined("P1"), _mined("P1>P2")])
    assert "no mined walk" in engine.walks(w, g, root=["P3"])["error"]
    # A class that never observed the root is the same gap, said the same way.
    assert "no mined walk" in engine.walks(w, g, root=["P1"], head_class="Q11424")["error"]


def test_the_walk_reads_backwards_off_the_same_paths_it_reads_forwards(graph, tmp_path):
    """A lead-in is a mined path one hop longer whose TAIL is the root, so the tree can offer no way
    in that nobody walked.
    """
    g, _ = graph
    w = _walks(tmp_path, [_mined("P1"), _mined("P2"), _mined("P2>P1"), _mined("P3>P2>P1"),
                          _mined("P1>P2")])
    out = engine.walks(w, g, root=["P1"], depth=1, back=2)
    assert [n["id"] for n in out["before"]] == ["P2>P1", "P3>P2>P1"]
    assert [(e["source"], e["target"]) for e in out["before_links"]] == [
        ("P2>P1", "P1"), ("P3>P2>P1", "P2>P1")]
    # A lead-in reads by the hop it PREPENDS, or a whole column would be labelled with the root.
    assert [n["hop"] for n in out["before"]] == ["p2", "p3"]
    assert out["root"]["leads_in"] == 1 and out["root"]["drawn_before"] == 1
    # The forward tree is untouched by any of it.
    assert [n["id"] for n in out["nodes"]] == ["P1>P2"]
    assert engine.walks(w, g, root=["P1"], depth=1, back=0)["before"] == []


def test_the_forest_has_no_lead_in_since_every_first_hop_is_already_drawn(graph, tmp_path):
    """`leads` keys a 1-hop path under the empty tail, which read as a root's own lead-in would draw
    the whole forest twice.
    """
    g, _ = graph
    w = _walks(tmp_path, [_mined("P1"), _mined("P2"), _mined("P2>P1")])
    assert engine.walks(w, g, depth=1, back=2)["before"] == []


def test_a_node_names_the_head_classes_it_starts_at(graph, tmp_path):
    """Which entity a hop leaves is what a forwards-only tree makes you guess at."""
    g, _ = graph
    w = _walks(tmp_path, [_mined("P1", "Q571", heads=120), _mined("P1", "Q5", heads=200)])
    node = engine.walks(w, g, depth=1, back=0)["nodes"][0]
    assert [o["qid"] for o in node["origins"]] == ["Q5", "Q571"]
    one = engine.walks(w, g, depth=1, back=0, head_class="Q571")["nodes"][0]
    assert [(o["qid"], o["heads"]) for o in one["origins"]] == [("Q571", 120)]


def test_the_lead_in_is_beamed_and_gated_like_the_continuations(graph, tmp_path):
    """It shares the beam, the gates and the node cap, or the two halves of one tree would disagree
    about which paths are worth drawing.
    """
    g, _ = graph
    w = _walks(tmp_path, [_mined("P1"), _mined("P2>P1", answers=900), _mined("P3>P1"),
                          _mined("P4>P1", support=4_000, heads=200)])
    out = engine.walks(w, g, root=["P1"], depth=1, back=1, beam=1)
    assert [n["id"] for n in out["before"]] == ["P2>P1"] and out["truncated"] == 1
    # The fanout gate drops the third the same way it drops a continuation.
    assert [n["id"] for n in engine.walks(w, g, root=["P1"], depth=1, back=1)["before"]] \
        == ["P2>P1", "P3>P1"]
    assert len(engine.walks(w, g, root=["P1"], depth=1, back=1, gated=False)["before"]) == 3


def test_the_board_ranks_every_mined_path_and_not_the_drawn_ones(graph, tmp_path):
    """The tree draws what the beam had room for; the board is the whole mined set under the root,
    which is the only way to see past the beam.
    """
    g, _ = graph
    w = _walks(tmp_path, [_mined("P1"), _mined("P1>P2"), _mined("P1>P3"), _mined("P1>P2>P3"),
                          _mined("P2"), _mined("P2>P1")])
    drawn = engine.walks(w, g, root=["P1"], depth=2, beam=1)
    assert [n["id"] for n in drawn["nodes"]] == ["P1>P2", "P1>P2>P3"]
    board = engine.walk_board(w, g, root=["P1"])
    # Everything BELOW the root, the root itself being what the tree already draws.
    assert [r["id"] for r in board["rows"]] == ["P1>P2>P3", "P1>P2", "P1>P3"]
    assert board["total"] == 3
    assert board["lengths"] == [{"n_hops": 2, "paths": 2}, {"n_hops": 3, "paths": 1}]
    # The forest board is every mined path there is, one row per path.
    assert engine.walk_board(w, g)["total"] == 6


def test_the_board_pages_rather_than_returning_a_whole_index(graph, tmp_path):
    """497,473 mined paths is not a page, and an offset must partition them rather than re-rank."""
    g, _ = graph
    w = _walks(tmp_path, [_mined(f"P1>P{i}", answers=900 - i) for i in range(2, 8)])
    first = engine.walk_board(w, g, root=["P1"], sort="answers", limit=2)
    second = engine.walk_board(w, g, root=["P1"], sort="answers", limit=2, offset=2)
    assert [r["id"] for r in first["rows"]] == ["P1>P2", "P1>P3"]
    assert [r["id"] for r in second["rows"]] == ["P1>P4", "P1>P5"]
    assert (first["total"], second["offset"]) == (6, 2)
    assert engine.walk_board(w, g, root=["P1"], limit=999)["limit"] == engine.WALK_BOARD_LIMIT


def test_the_board_sorts_by_length_by_default_and_by_the_pool_where_one_was_counted(graph,
                                                                                    tmp_path):
    """Its two orderings the tree has no use for: how long the chain is, and whether anybody has
    measured it.
    """
    g, _ = graph
    w = _walks(tmp_path, [_mined("P1>P2"), _mined("P1>P2>P3"), _mined("P1>P3")])
    g.measured[("P1", "P3")] = engine.Measurement(relations="P1>P3", pool=90_000)
    g.measured[("P1", "P2")] = engine.Measurement(relations="P1>P2", pool=1, error="429")
    assert [r["n_hops"] for r in engine.walk_board(w, g, root=["P1"], sort="hops")["rows"]] \
        == [3, 2, 2]
    assert [r["n_hops"] for r in engine.walk_board(w, g, root=["P1"], sort="short")["rows"]] \
        == [2, 2, 3]
    # An error row is not a pool, so it sorts with the chains nobody has measured at all.
    assert [r["id"] for r in engine.walk_board(w, g, root=["P1"], sort="pool")["rows"]][0] \
        == "P1>P3"


def test_the_board_counts_the_lengths_before_it_filters_to_one(graph, tmp_path):
    """The length picker says what picking another length would show, which it cannot do off the
    filtered set.
    """
    g, _ = graph
    w = _walks(tmp_path, [_mined("P1>P2"), _mined("P1>P3"), _mined("P1>P2>P3")])
    board = engine.walk_board(w, g, root=["P1"], hops=3)
    assert [r["id"] for r in board["rows"]] == ["P1>P2>P3"] and board["total"] == 1
    assert board["lengths"] == [{"n_hops": 2, "paths": 2}, {"n_hops": 3, "paths": 1}]


def test_the_root_picker_ranks_by_how_much_walk_hangs_off_each_relation(graph, tmp_path):
    """A root's own counts say nothing about the tree below it, which is what the picker offers."""
    g, _ = graph
    w = _walks(tmp_path, [_mined("P1", answers=900), _mined("P2"), _mined("P2>P1"),
                          _mined("P2>P3"), _mined("P2>P3>P1")])
    assert [r["pid"] for r in engine.walk_roots(w, g, sort="paths")] == ["P2", "P1"]
    assert [r["paths"] for r in engine.walk_roots(w, g, sort="paths")] == [4, 1]
    # Ranked by the node itself instead, the bigger single observation leads.
    assert [r["pid"] for r in engine.walk_roots(w, g, sort="answers")] == ["P1", "P2"]
    assert [r["pid"] for r in engine.walk_roots(w, g, query="p2")] == ["P2"]


def test_coverage_divides_by_the_heads_that_could_have_shown_the_path(graph, tmp_path):
    """Past the free levels only the classes whose beam carried the parent walked it, so dividing
    by every head walked at that depth reads a deep path as ~0 covered.
    """
    g, _ = graph
    rows = [_mined("P1"), _mined("P1", "Q11424"), _mined("P2", "Q11424"),
            # Only Q5 carried P1 onwards, and it walked 400 heads doing it.
            _mined("P1>P2", "Q5", heads=100, support=200),
            _mined("P2>P1", "Q11424", heads=40, support=120)]
    w = _walks(tmp_path, rows)
    assert w.walked[("Q5", 2)] == 1_000 and w.asked(("P1", "P2")) == 1_000
    deep = engine.walks(w, g, root=["P1"], depth=1)["nodes"][0]
    assert (deep["heads"], deep["walked"]) == (100, 1_000)
    assert deep["head_rate"] == 0.1
    # Its sibling under the other class is judged against that class' draw, not the two together.
    other = engine.walks(w, g, root=["P2"], depth=1)["nodes"][0]
    assert (other["walked"], other["head_rate"]) == (1_000, 0.04)


def test_a_projection_appears_only_where_an_extent_was_measured_and_says_when_it_is_a_floor(
        graph, tmp_path):
    """The estimate is the only entry count a deep path has, so it must never read as a count."""
    g, _ = graph
    rows = [_mined("P1", heads=100, support=300),
            _mined("P1>P2", heads=50, support=150), _mined("P1>P2>P3", heads=25, support=100)]
    w = _walks(tmp_path, rows)
    # No extents on disk: the column is absent rather than zero, and nothing is projected.
    assert engine.walks(w, g, root=["P1"], depth=1)["nodes"][0]["projected"] is None
    w.extents = {"Q5": 20_000}
    hop2, hop3 = engine.walks(w, g, root=["P1"], depth=2)["nodes"]
    assert hop2["projected"] == 50 / 1_000 * 20_000
    assert hop2["projection_floor"] is False
    # Past `FREE_HOPS` the beam decides which classes walked at all, so the number is a floor.
    assert hop3["projection_floor"] is True
    assert [n["id"] for n in engine.walks(w, g, root=["P1"], depth=2, sort="projected")["nodes"]] \
        == ["P1>P2", "P1>P2>P3"]


# --- where a parallel leg's pool comes from ----------------------------------
def _intersect_graph(graph):
    """The fixture graph with a multi-valued relation an intersection can actually meet at."""
    g, _ = graph
    g.props["P4"] = _prop("P4", n_subjects=50_000, n_single=5_000)
    g.obj_fracs["P4"] = {"Q2": 1.0}
    return g


def test_an_intersect_leg_reads_both_pool_sources_so_a_longer_leg_can_hold_a_number(graph):
    """The property counts are one hop only, which left every longer leg with no number at all."""
    from comptail.data.graphs import Combinator
    g = _intersect_graph(graph)
    g.measured[("P1", "P4")] = engine.Measurement(relations="P1>P4", pool=12_345)
    pools = engine._leg_pools(g, Combinator.INTERSECT)
    assert pools[("P1", "P4")] == 12_345
    # The one-hop fallback is still there for the legs `measured.csv` can never hold.
    assert pools[("P4",)] == g.props["P4"].n_subjects


def test_a_measured_pool_of_zero_never_displaces_a_counted_property_number(graph):
    """An intersect leg ends multi-valued, so its linear measurement is 0 by construction."""
    from comptail.data.graphs import Combinator
    g = _intersect_graph(graph)
    g.measured[("P4",)] = engine.Measurement(relations="P4", pool=0)
    assert engine._leg_pools(g, Combinator.INTERSECT)[("P4",)] == g.props["P4"].n_subjects
    assert engine.leg_pool_source(g, ["P4"], {("P4",)}) == "property"


def test_each_leg_names_its_own_provenance_rather_than_taking_the_combinators(graph):
    """The three provenances must never be read as one column — see "Conventions & gotchas"."""
    g = _intersect_graph(graph)
    g.measured[("P1", "P4")] = engine.Measurement(relations="P1>P4", pool=12_345)
    keys = {("P4",)}
    assert engine.leg_pool_source(g, ["P1", "P4"], keys) == "measured"
    assert engine.leg_pool_source(g, ["P4"], keys) == "property"
    # Nobody has paid for this one, which is a gap and not a third kind of number.
    assert engine.leg_pool_source(g, ["P1", "P2", "P4"], keys) == ""


def test_an_errored_measurement_is_a_gap_and_not_a_pool(graph):
    from comptail.data.graphs import Combinator
    g = _intersect_graph(graph)
    g.measured[("P1", "P4")] = engine.Measurement(relations="P1>P4", pool=12_345, error="429")
    assert ("P1", "P4") not in engine._leg_pools(g, Combinator.INTERSECT)
    assert engine.leg_pool_source(g, ["P1", "P4"], set()) == ""
