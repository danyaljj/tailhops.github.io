"""Offline unit tests for the parallel candidate enumeration (no network)."""

import pytest

from comptail.data import pargraph
from comptail.data.graphs import Combinator
from comptail.data.measure import Measurement
from comptail.data.relgraph import ChainTerms, Property


def _prop(pid, dt="WikibaseItem", rows=10_000, subjects=5_000, objects=4_000, single=1.0,
          label=""):
    return Property(
        pid=pid, label=label or pid, datatype=dt, n_rows=rows, n_subjects=subjects,
        n_objects=objects, n_single=int(subjects * single),
        n_sitelinked_subj=rows, n_sitelinked_obj=rows,
    )


YEAR = _prop("P571", dt="Time", label="inception")
YEAR2 = _prop("P569", dt="Time", label="date of birth")
PLACE = _prop("P19", label="place of birth")
CAST = _prop("P161", single=0.2, label="cast member")
CAST2 = _prop("P175", single=0.3, label="performer")
# The two relations the shipped pools lead with, so a generated template reads like one of theirs.
AUTHOR = _prop("P50", label="author")
DIRECTOR = _prop("P57", label="director")


def _terms(*props, obj_fracs=None):
    return ChainTerms(
        props={p.pid: p for p in props},
        obj_fracs=obj_fracs or {},
        hits={},
        inverse=set(),
        head_class={},
    )


def _measured(**pools):
    return {
        tuple(k.split("_")): Measurement(relations=">".join(k.split("_")), pool=v, answers=500)
        for k, v in pools.items()
    }


TERMS = _terms(YEAR, YEAR2, PLACE, CAST, CAST2, AUTHOR, DIRECTOR)
POOLS = _measured(P50_P571=20_000, P57_P19=30_000, P161=50_000)


# --- what each combinator will and will not accept ---------------------------
def test_a_comparison_needs_a_literal_terminal():
    pools = {k: m.pool for k, m in POOLS.items()}
    assert pargraph.reject_leg(TERMS, Combinator.COMPARE, ("P50", "P571"), pools) == ""
    assert (pargraph.reject_leg(TERMS, Combinator.COMPARE, ("P57", "P19"), pools)
            == "uncomparable_terminal")


def test_two_legs_ordered_on_different_datatypes_are_not_one_comparison():
    terms = _terms(_prop("Pa", dt="Time"), _prop("Pb", dt="Quantity"))
    assert pargraph.reject_rendezvous(
        terms, Combinator.COMPARE, [("Pa",), ("Pb",)]
    ) == "mixed_terminal"


def test_an_intersection_rejects_a_single_valued_leg():
    """A leg with one target answers the question on its own, so only the other leg is a hop."""
    pools = {("P19",): 9_999, ("P161",): 50_000}
    assert (pargraph.reject_leg(TERMS, Combinator.INTERSECT, ("P19",), pools)
            == "degenerate_single_valued")
    assert pargraph.reject_leg(TERMS, Combinator.INTERSECT, ("P161",), pools) == ""


def test_a_one_hop_leg_on_an_unaskable_relation_is_rejected_too():
    """A one-hop leg never reaches `relgraph.reject_hop`, so the leg gate has to ask as well."""
    terms = _terms(CAST, _prop("P910", single=0.2, label="topic's main category"))
    pools = {("P161",): 50_000, ("P910",): 50_000}
    assert pargraph.reject_leg(terms, Combinator.INTERSECT, ("P161",), pools) == ""
    assert (pargraph.reject_leg(terms, Combinator.INTERSECT, ("P910",), pools)
            == "unaskable:P910:wikipedia_internal")
    # Ahead of the pool gate, since an unaskable relation is unaskable whatever it measures.
    assert (pargraph.reject_leg(terms, Combinator.INTERSECT, ("P910",), {})
            == "unaskable:P910:wikipedia_internal")


def test_a_composer_judges_a_leg_nobody_has_measured_on_its_structure_alone():
    """A branch is composed before anything is measured, so the pool gates have to be skippable."""
    empty: dict[tuple[str, ...], int] = {}
    assert pargraph.reject_leg(TERMS, Combinator.COMPARE, ("P50", "P571"), empty) == "not_measured"
    assert pargraph.reject_leg(
        TERMS, Combinator.COMPARE, ("P50", "P571"), empty, require_pool=False) == ""
    # Skipping the pool gate must not skip the structural one.
    assert pargraph.reject_leg(
        TERMS, Combinator.COMPARE, ("P57", "P19"), empty, require_pool=False
    ) == "uncomparable_terminal"


def test_a_reason_is_reported_per_leg_so_the_offending_leg_is_named():
    legs = [("P50", "P571"), ("P57", "P19")]
    pools = {k: m.pool for k, m in POOLS.items()}
    assert pargraph.leg_rejects(TERMS, Combinator.COMPARE, legs, pools) == [
        "", "uncomparable_terminal"]
    # The whole-question verdict is the first of those, which is what it always was.
    assert pargraph.reject_pair(
        TERMS, Combinator.COMPARE, legs, pools) == "uncomparable_terminal"


def test_a_candidate_leg_is_judged_against_the_legs_it_would_stand_beside():
    """This is what restricts a composer's options once a question branches."""
    pools = {k: m.pool for k, m in POOLS.items()}
    beside_a_year = [["P50", "P571"], ["P57", "P19"]]
    assert pargraph.reject_candidate_leg(
        TERMS, Combinator.COMPARE, beside_a_year, 1, pools, require_pool=False
    ) == "uncomparable_terminal"
    # The same candidate ending on a literal meets it.
    ok = [["P50", "P571"], ["P57", "P569"]]
    assert pargraph.reject_candidate_leg(
        TERMS, Combinator.COMPARE, ok, 1, pools, require_pool=False) == ""
    # A single leg restricts nothing, so the linear composer is unchanged.
    assert pargraph.reject_candidate_leg(
        TERMS, Combinator.COMPARE, [["P57", "P19"]], 0, pools) == ""


def test_a_join_only_demands_injectivity_of_its_free_leg():
    thin = _prop("Pz", rows=10_000, objects=100)
    terms = _terms(thin)
    pools = {("Pz",): 5_000}
    assert pargraph.reject_leg(terms, Combinator.JOIN, ("Pz",), pools) == ""
    assert (pargraph.reject_leg(terms, Combinator.JOIN, ("Pz",), pools, free=True)
            == "free_leg_not_unique")


# --- the finding that shaped the enumeration ---------------------------------
def test_intersect_legs_come_from_properties_because_measured_chains_are_all_single_valued():
    """`relgraph` drops every multi-valued property, so `measured.csv` can hold no intersect leg."""
    legs = pargraph.intersect_leg_pools(TERMS)
    assert set(legs) == {("P161",), ("P175",)}
    # The single-valued ones a linear chain is built from are exactly what is missing.
    assert ("P19",) not in legs and ("P571",) not in legs


def test_a_tie_rate_is_inflated_over_the_uniform_prediction():
    """Terminal values cluster, so the uniform estimate understates ties — measured at 2.4x."""
    uniform = 1 / 452
    assert pargraph.tie_rate(452, 2) == pytest.approx(uniform * pargraph.TIE_CLUSTERING, rel=0.01)
    assert pargraph.tie_rate(0, 2) == 1.0
    # More legs, more chances to collide.
    assert pargraph.tie_rate(100, 3) > pargraph.tie_rate(100, 2)


# --- the estimate ------------------------------------------------------------
def test_a_homogeneous_pool_partitions_its_leg_where_a_heterogeneous_one_zips():
    homo = pargraph.estimate_parallel(
        TERMS, Combinator.COMPARE, [["P50", "P571"]] * 2, POOLS
    )
    assert homo.homogeneous and homo.n_legs == 2
    # 20,000 items make 10,000 disjoint pairs, less the ties.
    assert 9_000 <= homo.est_pool <= 10_000
    assert homo.leg_source == "measured"


def test_the_edge_count_is_every_leg_hop_plus_the_combination():
    skel = pargraph.estimate_parallel(TERMS, Combinator.COMPARE, [["P50", "P571"]] * 2, POOLS)
    assert skel.n_edges == 5
    assert pargraph.estimate_parallel(
        TERMS, Combinator.COMPARE, [["P50", "P571"]] * 3, POOLS
    ).n_edges == 7


def test_a_comparison_records_its_guessing_floor():
    two = pargraph.estimate_parallel(TERMS, Combinator.COMPARE, [["P50", "P571"]] * 2, POOLS)
    three = pargraph.estimate_parallel(TERMS, Combinator.COMPARE, [["P50", "P571"]] * 3, POOLS)
    assert two.guessing_floor == pytest.approx(0.5)
    assert three.guessing_floor == pytest.approx(1 / 3)


def test_a_thin_leg_is_recorded_rather_than_dropped():
    skel = pargraph.estimate_parallel(
        TERMS, Combinator.COMPARE, [["P50", "P571"]] * 2, POOLS, min_pool=100_000
    )
    assert skel.reject == "thin_leg" and not skel.viable


def test_a_skeleton_round_trips_through_its_csv_row():
    skel = pargraph.estimate_parallel(TERMS, Combinator.COMPARE, [["P50", "P571"]] * 2, POOLS)
    back = pargraph.skeleton_from_row(pargraph._row(skel))
    assert back.legs == skel.legs and back.est_pool == skel.est_pool
    assert back.guessing_floor == pytest.approx(skel.guessing_floor)
    assert back.homogeneous is True


# --- the provisional templates -----------------------------------------------
def _leg(pids, head="written work"):
    """The provisional `ChainSpec` a leg would be screened as, which is the generator's input."""
    from comptail.data.relgraph import Skeleton, spec_from_skeleton

    skel = Skeleton(relations=">".join(pids), labels="", n_hops=len(pids), est_rows=0.0,
                    est_pool=0.0, reach_min=0.0, single_min=0.0, sitelink_min=0.0, head_rows=0,
                    head_class="Q1", min_objects=0,
                    terminal_literal=not TERMS.props[pids[-1]].entity_valued, reject="")
    return spec_from_skeleton(skel, TERMS.props, {"Q1": head})


def test_a_generated_comparison_states_every_leg_and_passes_the_graphspec_guards():
    """The guards are what prove the question names only heads, so a generated one must clear
    them.
    """
    legs = [_leg(("P50", "P571")), _leg(("P57", "P571"), head="film")]
    tmpl = pargraph.parallel_template(TERMS, Combinator.COMPARE, legs, order="min")
    assert tmpl.spec is not None and not tmpl.combine_note
    assert "{head1}" in tmpl.question and "{head2}" in tmpl.question
    # A question naming a leg's VALUE would state the fact the model has to recover.
    assert "{value1}" not in tmpl.question
    # The control is handed every leg's answer, which is what makes it price the combination.
    assert "{value1}" in tmpl.combine_q and "{value2}" in tmpl.combine_q
    assert "earlier" in tmpl.question and "later" in pargraph.parallel_template(
        TERMS, Combinator.COMPARE, legs, order="max").question


def test_a_three_leg_comparison_reads_as_a_superlative():
    legs = [_leg(("P50", "P571"))] * 3
    assert "earliest" in pargraph.parallel_template(TERMS, Combinator.COMPARE, legs).question


def test_the_generated_labels_are_the_ones_a_built_item_would_carry():
    """Edges run leg-major with the combination last, then one control per leg — the label algebra
    `graphs.graph_hop_specs` fixes.
    """
    legs = [_leg(("P50", "P571"))] * 2
    tmpl = pargraph.parallel_template(TERMS, Combinator.COMPARE, legs)
    assert [lab for lab, _ in pargraph.template_questions(tmpl)] == [
        "full", "a", "b", "c", "d", "e", "p1", "p2"]
    # A leg's own control is its source pool's composed question verbatim.
    assert dict(pargraph.template_questions(tmpl))["p1"] == legs[0].question_tmpl


def test_an_intersection_gets_no_generated_combination_control_and_says_why():
    """Its legs bind the same node, so naming a leg's value in the control states the answer."""
    legs = [_leg(("P161",), head="film")] * 2
    tmpl = pargraph.parallel_template(TERMS, Combinator.INTERSECT, legs)
    assert tmpl.combine_q == "" and tmpl.spec is None
    assert "states the answer" in tmpl.combine_note
    # The composed question is still generated, and the source carries the gap as a TODO.
    assert "{head1}" in tmpl.question and "TODO" in pargraph.template_source(tmpl)


def test_a_generated_join_never_names_the_free_legs_head():
    legs = [_leg(("P50", "P19")), _leg(("P57", "P19"), head="film")]
    tmpl = pargraph.parallel_template(TERMS, Combinator.JOIN, legs)
    assert tmpl.spec is not None and tmpl.spec.legs[-1].bound is False
    assert "{head1}" in tmpl.question and "{head2}" not in tmpl.question
    assert "bound=False" in pargraph.template_source(tmpl)


def test_the_legs_string_parses_back_into_its_chains():
    skel = pargraph.estimate_parallel(
        TERMS, Combinator.COMPARE, [["P50", "P571"], ["P57", "P19"]], POOLS
    )
    assert skel.chains == (("P50", "P571"), ("P57", "P19"))


def test_an_intersection_is_sized_by_a_real_count_rather_than_a_class_dot_product():
    """The dot product is a first moment where an intersection's true size is a second one."""
    fracs = {"P161": {"Q5": 1.0}, "P175": {"Q5": 1.0}}
    terms = _terms(CAST, CAST2, obj_fracs=fracs)
    legs = [["P161"], ["P175"]]
    pools = {("P161",): 90_000, ("P175",): 80_000}
    est = pargraph.estimate_parallel(terms, Combinator.INTERSECT, legs, {}, pools=pools,
                                     leg_source="property")
    counted = pargraph.estimate_parallel(terms, Combinator.INTERSECT, legs, {}, pools=pools,
                                         leg_source="property",
                                         rendezvous={("P161", "P175"): 23_013})
    # The bare subject count says 80,000 heads; the endpoint says 23,013 nodes actually meet.
    assert est.est_pool == 80_000 and est.rendezvous == 0
    assert counted.est_pool == 23_013 and counted.rendezvous == 23_013
    assert not counted.reject


def test_a_counted_pair_too_thin_to_intersect_is_rejected_rather_than_re_estimated():
    terms = _terms(CAST, CAST2, obj_fracs={"P161": {"Q5": 1.0}, "P175": {"Q5": 1.0}})
    skel = pargraph.estimate_parallel(
        terms, Combinator.INTERSECT, [["P161"], ["P175"]], {},
        pools={("P161",): 90_000, ("P175",): 80_000}, leg_source="property",
        rendezvous={("P161", "P175"): pargraph.MIN_RENDEZVOUS - 1})
    assert skel.reject == "thin_rendezvous"


def test_the_multivalued_leg_source_is_not_read_as_a_measurement():
    """Three provenances share one column, so a counted pair must not read as a 4-query pool."""
    terms = _terms(CAST, CAST2, obj_fracs={"P161": {"Q5": 1.0}, "P175": {"Q5": 1.0}})
    pools = {("P161",): 90_000, ("P175",): 80_000}
    kw = dict(pools=pools, leg_source="property")
    assert pargraph.estimate_parallel(
        terms, Combinator.INTERSECT, [["P161"], ["P175"]], {}, **kw).leg_source == "property"
    assert pargraph.estimate_parallel(
        terms, Combinator.INTERSECT, [["P161"], ["P175"]], {},
        rendezvous={("P161", "P175"): 23_013}, **kw).leg_source == "multivalued"
    # A pair is symmetric, so the key does not depend on which leg was written first.
    assert pargraph.intersect_key(["P175"], ["P161"]) == ("P161", "P175")


def test_the_counted_rendezvous_survives_the_parallel_csv():
    """A new column has to invert through the csv, or the count is lost the moment it is written."""
    terms = _terms(CAST, CAST2, obj_fracs={"P161": {"Q5": 1.0}, "P175": {"Q5": 1.0}})
    skel = pargraph.estimate_parallel(
        terms, Combinator.INTERSECT, [["P161"], ["P175"]], {},
        pools={("P161",): 90_000, ("P175",): 80_000}, leg_source="property",
        rendezvous={("P161", "P175"): 23_013})
    back = pargraph.skeleton_from_row(pargraph._row(skel))
    assert (back.rendezvous, back.leg_source, back.est_pool) == (23_013, "multivalued", 23_013)


def test_a_measurement_written_in_usage_order_still_finds_its_candidate(monkeypatch, tmp_path):
    """`shapes` writes the busier relation first, a candidate is keyed sorted."""
    from comptail.data import shapes
    shapes.append_intersection(
        shapes.Intersection(relations="P2860+P186", rendezvous=227, measured_at="2026-08-18"),
        tmp_path / "intersect.part-0.csv")
    monkeypatch.setattr(shapes.relgraph, "RELGRAPH_DIR", tmp_path)
    assert pargraph.measured_rendezvous() == {("P186", "P2860"): 227}


def test_a_pair_the_endpoint_could_not_count_is_rejected_rather_than_re_estimated():
    """A hub self-join times out, and falling back would put the un-measured estimate on top."""
    terms = _terms(CAST, CAST2, obj_fracs={"P161": {"Q5": 1.0}, "P175": {"Q5": 1.0}})
    skel = pargraph.estimate_parallel(
        terms, Combinator.INTERSECT, [["P161"], ["P175"]], {},
        pools={("P161",): 90_000, ("P175",): 80_000}, leg_source="property",
        rendezvous={("P161", "P175"): pargraph.UNMEASURABLE})
    assert skel.reject == "rendezvous_unmeasurable"
    # The count column stays 0, since a failed attempt is not a rendezvous of zero.
    assert skel.rendezvous == 0


def test_the_counted_pair_shortcut_applies_only_to_one_hop_legs():
    """`shapes` counts a pair of RELATIONS, so a longer leg keyed by its terminal reads a question
    nobody composed.
    """
    terms = _terms(CAST, CAST2, DIRECTOR, obj_fracs={"P161": {"Q5": 1.0}, "P175": {"Q5": 1.0}})
    counted = {("P161", "P175"): 23_013}
    pools = {("P161",): 90_000, ("P175",): 80_000, ("P57", "P161"): 40_000}
    one_hop = pargraph.estimate_parallel(
        terms, Combinator.INTERSECT, [["P161"], ["P175"]], {}, pools=pools,
        leg_source="property", rendezvous=counted)
    assert (one_hop.rendezvous, one_hop.est_pool) == (23_013, 23_013)
    # The same terminals over a two-hop leg must not inherit that count.
    deeper = pargraph.estimate_parallel(
        terms, Combinator.INTERSECT, [["P57", "P161"], ["P175"]], {}, pools=pools,
        leg_source="property", rendezvous=counted)
    assert deeper.rendezvous == 0
    assert deeper.leg_source == "property"


def test_an_unmeasured_value_axis_is_unknown_rather_than_a_projected_zero():
    """`tie_rate(0, k)` is 1.0, which once sent every unmeasured comparison to a pool of 0 while
    reporting it viable — a wrong number rather than a missing one.
    """
    skel = pargraph.estimate_parallel(
        TERMS, Combinator.COMPARE, [["P50", "P571"]] * 2, {},
        pools={("P50", "P571"): 20_000})
    import math
    assert math.isnan(skel.tie_rate)
    assert skel.est_pool == 10_000
    assert skel.reject == ""
    # Measured, the same candidate is priced by its real value axis.
    priced = pargraph.estimate_parallel(TERMS, Combinator.COMPARE, [["P50", "P571"]] * 2, POOLS)
    assert priced.tie_rate > 0 and priced.est_pool < 10_000
