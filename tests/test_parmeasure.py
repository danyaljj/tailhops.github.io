"""Offline unit tests for the parallel combination's own measurement (no network)."""

import math

import pytest

from comptail.data import pargraph, parmeasure
from comptail.data.graphs import Combinator
from comptail.data.pargraph import ParallelSkeleton
from comptail.data.parmeasure import ParallelMeasurement


def _skel(legs, combinator, **kw):
    chains = [leg.split(">") for leg in legs.split("|")]
    fields = dict(
        legs=legs, combinator=combinator.value, n_legs=len(chains),
        n_edges=sum(len(c) for c in chains) + 1,
        homogeneous=len({tuple(c) for c in chains}) == 1,
    )
    return ParallelSkeleton(**{**fields, **kw})


def _m(legs, combinator, **kw):
    return ParallelMeasurement(legs=legs, combinator=combinator.value, **kw)


# --- the tie share, counted rather than predicted -----------------------------
def test_two_identical_legs_tie_at_exactly_the_collision_probability():
    """The uniform model with its clustering fudge is an estimate; this is the closed form."""
    hist = {1900: 3, 1950: 5, 2000: 2}
    total = sum(hist.values())
    expect = sum((c / total) ** 2 for c in hist.values())
    assert parmeasure.tie_fraction([hist, hist]) == pytest.approx(expect)


def test_legs_that_share_no_value_can_never_tie():
    assert parmeasure.tie_fraction([{1900: 4}, {2000: 7}]) == pytest.approx(0.0)


def test_one_value_everywhere_ties_every_tuple():
    assert parmeasure.tie_fraction([{1900: 4}, {1900: 7}]) == pytest.approx(1.0)


def test_a_wider_comparison_ties_more_often_which_is_what_bounds_one():
    """Another leg is another chance to share the extremum, so `k` costs a comparison items."""
    hist = {1900: 1, 1950: 1, 2000: 1}
    assert parmeasure.tie_fraction([hist] * 3) > parmeasure.tie_fraction([hist] * 2)


def test_the_uniform_model_understates_a_tie_because_real_values_cluster():
    """Counting is the point: on `P50>P569` the model predicted 0.175% against 0.739% measured."""
    hist = {0: 500, **{i: 1 for i in range(1, 100)}}
    assert parmeasure.tie_fraction([hist, hist]) > 20 * pargraph.tie_rate(len(hist), 2)


def test_an_uncounted_value_axis_is_unknown_and_not_zero():
    assert math.isnan(parmeasure.tie_fraction([]))
    assert math.isnan(parmeasure.tie_fraction([{1900: 3}, {}]))


# --- the graph pattern --------------------------------------------------------
def test_the_legs_meet_by_sharing_a_variable_and_never_by_a_filter_equality():
    """The `FILTER(?a1 = ?b1)` form builds the unfiltered cross product first and never returns."""
    lines = parmeasure.rendezvous_pattern([["P161"], ["P527"]])
    body = "\n".join(lines)
    assert "?a0 wdt:P161 ?m ." in body
    assert "?b0 wdt:P527 ?m ." in body
    # An equality filter, i.e. `?a1 = ?b1`, is exactly what must not appear.
    assert " = ?" not in body
    # And the two heads are kept apart, or a homogeneous shape meets every head with itself.
    assert "  FILTER(?a0 != ?b0)" in lines


def test_every_entity_node_carries_the_enwiki_sitelink_the_build_requires():
    body = "\n".join(parmeasure.rendezvous_pattern([["P50", "P19"], ["P57", "P19"]]))
    for var in ("?a0", "?a1", "?b0", "?b1", "?m"):
        assert f"{var}Art schema:about {var} ; schema:isPartOf" in body


def test_an_intersection_answers_with_the_meeting_and_a_join_with_its_free_leg():
    """One shape covers both joining combinators, which is why there is one `measure_items`."""
    assert parmeasure.item_vars(Combinator.INTERSECT, 2) == (["?a0", "?b0"], "?m")
    assert parmeasure.item_vars(Combinator.JOIN, 2) == (["?a0"], "?b0")
    assert parmeasure.item_vars(Combinator.JOIN, 3) == (["?a0", "?b0"], "?c0")


# --- the pool and the answer axis are different quantities --------------------
def test_a_comparison_has_no_meeting_so_its_pool_comes_from_its_legs():
    m = _m("P50>P569|P50>P569", Combinator.COMPARE, values=1_370, tie_frac=0.02,
           unparsed_frac=0.0)
    assert m.pool == 0
    assert m.survival == pytest.approx(0.98)
    skel = _skel("P50>P569|P50>P569", Combinator.COMPARE, leg_pool_min=20_000, est_pool=10_000)
    out = parmeasure.apply(skel, m)
    # Homogeneous, so one leg pool partitions into disjoint pairs before the tie share is priced.
    assert out.est_pool == int((20_000 // 2) * 0.98)
    assert out.tie_rate == pytest.approx(0.02)
    assert out.viable


def test_a_heterogeneous_comparison_zips_its_legs_instead_of_partitioning_one():
    m = _m("P50>P569|P57>P571", Combinator.COMPARE, values=900, tie_frac=0.1, unparsed_frac=0.0)
    skel = _skel("P50>P569|P57>P571", Combinator.COMPARE, leg_pool_min=20_000)
    assert parmeasure.apply(skel, m).est_pool == int(20_000 * 0.9)


def test_a_thin_value_axis_is_rejected_on_the_count_and_not_on_the_estimate():
    m = _m("P50>P569|P50>P569", Combinator.COMPARE, values=3, tie_frac=0.4, unparsed_frac=0.0)
    skel = _skel("P50>P569|P50>P569", Combinator.COMPARE, leg_pool_min=20_000)
    assert parmeasure.apply(skel, m).reject == "few_distinct_values"


def test_a_comparison_whose_survival_is_uncounted_leaves_the_estimate_alone():
    m = _m("P50>P569|P50>P569", Combinator.COMPARE, values=900)
    skel = _skel("P50>P569|P50>P569", Combinator.COMPARE, leg_pool_min=20_000, est_pool=7_777)
    assert parmeasure.apply(skel, m).est_pool == 7_777


def test_a_meeting_counted_and_found_empty_is_a_real_answer_and_not_a_gap():
    m = _m("P161|P527", Combinator.INTERSECT, rendezvous=0, tuples=0, unique=0)
    skel = _skel("P161|P527", Combinator.INTERSECT, est_pool=135_169, leg_source="property")
    out = parmeasure.apply(skel, m)
    assert (out.est_pool, out.rendezvous, out.reject) == (0, 0, "empty_rendezvous")
    assert out.leg_source == "multivalued"


def test_the_answer_axis_is_gated_and_the_pool_it_poses_is_not():
    """A shape can pose millions of questions off a handful of answers, which is a floor."""
    m = _m("P161|P527", Combinator.INTERSECT, rendezvous=7, tuples=900_000, unique=800_000)
    out = parmeasure.apply(_skel("P161|P527", Combinator.INTERSECT), m)
    assert out.reject == "thin_rendezvous"
    # The measured pool still replaces the estimate, so the rejection is readable rather than blank.
    assert out.est_pool == 800_000


def test_a_meeting_that_pins_no_unique_gold_is_its_own_rejection():
    m = _m("P161|P527", Combinator.INTERSECT, rendezvous=4_053, tuples=28_107, unique=0)
    assert parmeasure.apply(_skel("P161|P527", Combinator.INTERSECT), m).reject == "no_unique_gold"


def test_a_measurement_of_another_shape_is_never_applied():
    skel = _skel("P161|P527", Combinator.INTERSECT, est_pool=123)
    assert parmeasure.apply(skel, None).est_pool == 123
    assert parmeasure.apply(skel, _m("P161|P161", Combinator.INTERSECT,
                                     rendezvous=99, unique=5)).est_pool == 123
    # Same legs, different combinator: a join over them is not this intersection.
    assert parmeasure.apply(skel, _m("P161|P527", Combinator.JOIN,
                                     rendezvous=99, unique=5)).est_pool == 123
    # And an endpoint failure leaves the estimate standing rather than reading as a zero.
    assert parmeasure.apply(skel, _m("P161|P527", Combinator.INTERSECT,
                                     error="timeout")).est_pool == 123


def test_an_errored_row_reports_no_pool_at_all():
    assert _m("P161|P527", Combinator.INTERSECT, unique=500, error="429").pool == 0


def test_a_measurements_legs_read_back_as_the_chains_they_name():
    m = _m("P50>P569|P57", Combinator.COMPARE, heads="20000|30000")
    assert m.chains == (("P50", "P569"), ("P57",))
    assert m.head_counts == (20_000, 30_000)
    assert not m.homogeneous
    assert _m("P161|P161", Combinator.JOIN).homogeneous


# --- persistence, which a sharded run reads as one view -----------------------
def test_a_measurement_survives_the_csv_round_trip(tmp_path):
    path = tmp_path / "parallel_measured.csv"
    m = _m("P50>P569|P50>P569", Combinator.COMPARE, heads="20000|20000", values=1_370,
           tie_frac=0.00739, unparsed_frac=0.0, seconds=2.8, measured_at="2026-08-23T00:00:00")
    parmeasure.append_parallel(m, path)
    parmeasure.append_parallel(_m("P161|P527", Combinator.INTERSECT, rendezvous=4_053,
                                  tuples=28_107, unique=26_114, measured_at="2026-08-23T00:01:00"),
                               path)
    back = parmeasure.load_parallel(path)
    assert back[m.key] == m
    assert back[("P161|P527", "intersect")].pool == 26_114


def test_an_uncounted_number_reads_back_as_unmeasured_rather_than_as_zero(tmp_path):
    path = tmp_path / "parallel_measured.csv"
    parmeasure.append_parallel(_m("P161|P527", Combinator.INTERSECT, rendezvous=9), path)
    back = parmeasure.load_parallel(path)[("P161|P527", "intersect")]
    assert math.isnan(back.tie_frac) and math.isnan(back.unparsed_frac)


def test_a_real_measurement_beats_an_error_row_from_any_shard(tmp_path):
    err = _m("P161|P527", Combinator.INTERSECT, error="timeout", measured_at="2026-08-23T09:00:00")
    real = _m("P161|P527", Combinator.INTERSECT, rendezvous=4_053, unique=26_114,
              measured_at="2026-08-23T08:00:00")
    parmeasure.append_parallel(err, tmp_path / "parallel_measured-000.csv")
    parmeasure.append_parallel(real, tmp_path / "parallel_measured-001.csv")
    # Even though the error is the later row, and whichever part file sorts first.
    assert parmeasure.load_all_parallel(tmp_path)[real.key].unique == 26_114
    assert parmeasure._supersedes(err, real)
    assert not parmeasure._supersedes(real, err)


def test_every_part_file_reads_as_one_view_with_no_merge_step(tmp_path):
    parmeasure.append_parallel(_m("P161|P527", Combinator.INTERSECT, unique=1),
                               tmp_path / "parallel_measured-000.csv")
    parmeasure.append_parallel(_m("P161|P161", Combinator.JOIN, unique=2),
                               tmp_path / "parallel_measured-001.csv")
    assert set(parmeasure.load_all_parallel(tmp_path)) == {
        ("P161|P527", "intersect"), ("P161|P161", "join")}


def test_a_missing_file_is_an_empty_view_and_not_an_error(tmp_path):
    assert parmeasure.load_parallel(tmp_path / "nope.csv") == {}
    assert parmeasure.load_all_parallel(tmp_path) == {}


# --- the shards partition, which is what the stride order decides -------------
def _candidates(n):
    return [(Combinator.INTERSECT, ((f"P{i}",), ("P161",))) for i in range(n)]


def test_the_stride_comes_before_the_done_check_so_the_shards_partition():
    """Filtering first gives every shard a different list, i.e. duplicates and gaps in silence."""
    cands = _candidates(20)
    done = {(pargraph.legs_key(c[1]), c[0].value) for c in cands[:7]}
    got = [parmeasure.shard_candidates(cands, done, s, 4) for s in range(4)]
    flat = [c for part in got for c in part]
    assert len(flat) == len(set(map(str, flat))) == 13
    assert set(map(str, flat)) == set(map(str, cands[7:]))


def test_a_shard_that_starts_late_takes_the_same_stride_it_always_would():
    cands = _candidates(20)
    fresh = parmeasure.shard_candidates(cands, set(), 1, 4)
    done = {(pargraph.legs_key(c[1]), c[0].value) for c in fresh[:2]}
    assert parmeasure.shard_candidates(cands, done, 1, 4) == fresh[2:]


def test_a_single_shard_is_the_whole_list():
    cands = _candidates(5)
    assert parmeasure.shard_candidates(cands, set(), 0, 1) == cands
