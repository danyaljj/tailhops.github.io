"""Offline unit tests for the property graph, its composability estimate and its skeletons."""

import csv
from dataclasses import replace

import pytest

from comptail.data import relgraph
from comptail.data.chains import CHAIN_SPECS
from comptail.data.relgraph import (
    MIN_EST_POOL_FOR_EXTENSION,
    PHRASINGS,
    ChainTerms,
    Property,
    Skeleton,
    build_skeletons,
    candidate_specs,
    estimate_chain,
    extend_skeletons,
    hit_rates,
    phrasing,
    reach,
    reject_hop,
    skeleton_from_row,
    slug,
    spec_from_skeleton,
    top_skeletons,
)


def _prop(pid, label, dt="WikibaseItem", rows=100_000, subj=90_000, single=85_000,
          sl_s=80_000, sl_o=90_000, objs=50_000):
    return Property(pid=pid, label=label, datatype=dt, n_rows=rows, n_subjects=subj,
                    n_objects=objs, n_single=single, n_sitelinked_subj=sl_s,
                    n_sitelinked_obj=sl_o)


def _skel(relations, *, labels="a > b", n_hops=2, est_pool=500.0, reject="",
          terminal_literal=False, head_class="Q1"):
    return Skeleton(relations=relations, labels=labels, n_hops=n_hops, est_rows=10.0,
                    est_pool=est_pool, reach_min=0.5, single_min=0.9, sitelink_min=0.9,
                    head_rows=10, head_class=head_class, min_objects=50_000,
                    terminal_literal=terminal_literal, reject=reject)


@pytest.fixture
def graph():
    """A four-property graph shaped like the pools that shipped: film -> human -> place/school."""
    props = {
        "P57": _prop("P57", "director", rows=380_000, subj=350_000, single=330_000,
                     sl_s=200_000, sl_o=300_000, objs=180_000),
        "P19": _prop("P19", "place of birth", rows=4_000_000, subj=3_900_000, single=3_800_000,
                     sl_s=1_000_000, sl_o=3_600_000, objs=280_000),
        "P69": _prop("P69", "educated at", rows=2_000_000, subj=1_200_000, single=800_000,
                     sl_s=600_000, sl_o=1_800_000, objs=40_000),
        "P571": _prop("P571", "inception", dt="Time", rows=3_000_000, subj=2_900_000,
                      single=2_800_000, sl_s=900_000, sl_o=0, objs=6_000),
    }
    subj_sigs = {"P57": {"Q11424": 340_000}, "P19": {"Q5": 3_900_000},
                 "P69": {"Q5": 1_200_000}, "P571": {"Q3918": 50_000}}
    obj_sigs = {"P57": {"Q5": 375_000}, "P19": {"Q515": 3_000_000},
                "P69": {"Q3918": 1_500_000}, "P571": {}}
    sizes = {"Q11424": 400_000, "Q5": 11_000_000, "Q515": 900_000, "Q3918": 100_000}
    return props, subj_sigs, obj_sigs, sizes


# --- the estimate -------------------------------------------------------------
def test_reach_is_the_share_of_a_class_carrying_the_next_property():
    # 1.2M of 11M humans went to school, so a property landing only on humans reaches 10.9%.
    hits = hit_rates({"Q5": 1_200_000}, 1_200_000, {"Q5": 11_000_000})
    assert reach({"Q5": 1.0}, hits) == pytest.approx(1_200_000 / 11_000_000)


def test_reach_is_zero_when_the_two_sides_never_share_a_class():
    hits = hit_rates({"Q5": 100}, 100, {"Q5": 1000})
    assert reach({"Q515": 1.0}, hits) == 0.0


def test_a_class_whose_members_all_carry_the_property_saturates_rather_than_exceeding_one():
    # More subjects than class members is a sign of subclassing, not a probability above 1.
    hits = hit_rates({"Q5": 900}, 5_000, {"Q5": 1_000})
    assert hits["Q5"] == 1.0


def test_an_unsized_class_contributes_nothing_rather_than_dividing_by_zero():
    assert hit_rates({"Q999": 10}, 10, {}) == {}


# --- the rejects --------------------------------------------------------------
def test_a_relation_composed_with_itself_is_rejected(graph):
    props, *_ = graph
    assert reject_hop(props["P57"], props["P57"], set()) == "same_property"


def test_an_inverse_pair_is_rejected_because_it_composes_back_to_the_head(graph):
    props, *_ = graph
    assert reject_hop(props["P19"], props["P57"], {("P19", "P57")}) == "inverse_pair"


def test_a_literal_cannot_sit_in_the_middle_of_a_chain(graph):
    props, *_ = graph
    assert reject_hop(props["P571"], props["P19"], set()) == "nonentity_middle"


def test_a_mostly_multi_valued_hop_is_rejected_by_the_unambiguous_gold_rule(graph):
    props, *_ = graph
    crowded = _prop("P0", "x", rows=99, subj=90, single=1)
    assert reject_hop(props["P57"], crowded, set()) == "thin_property"
    fat = _prop("P0", "x", rows=99_000, subj=90_000, single=1_000)
    assert reject_hop(props["P57"], fat, set()) == "multi_valued"


def test_a_relation_with_too_few_distinct_values_has_no_axis_to_stratify(graph):
    # "the language of the given name of X" projects a huge pool over a few hundred languages.
    props, *_ = graph
    narrow = _prop("P0", "x", objs=900)
    assert reject_hop(props["P57"], narrow, set()) == "low_diversity"


def test_only_an_unenumerable_reject_is_fatal_and_every_prior_can_be_overruled(graph):
    # The priors state what the property table EXPECTS; only a literal mid-chain makes the
    # enumeration empty by construction, and it is the one a caller may not waive.
    from comptail.data.relgraph import fatal_reject

    assert fatal_reject("nonentity_middle")
    for prior in ("low_diversity", "multi_valued", "thin_property", "not_measured",
                  "same_property", "inverse_pair", "no_composition",
                  "unaskable:P910:wikipedia_internal"):
        assert not fatal_reject(prior)


def test_an_uncounted_property_is_rejected_rather_than_scored_from_zeros(graph):
    props, *_ = graph
    assert reject_hop(props["P57"], Property("P0", "x", "WikibaseItem", n_rows=10**6),
                      set()) == "not_measured"


# --- the enumeration ----------------------------------------------------------
def test_every_ordered_combination_appears_including_the_rejected_ones(graph):
    props, subj, obj, sizes = graph
    skels = [s for s in build_skeletons(props, obj, subj, sizes, set()) if s.n_hops == 2]
    # Three entity-valued heads against all four properties, rejects kept as the record.
    assert len(skels) == 3 * 4
    assert {s.relations for s in skels} >= {"P57>P19", "P57>P571", "P19>P57", "P69>P571"}
    assert any(s.reject for s in skels) and any(s.viable for s in skels)


def test_the_cross_product_is_ordered_so_a_pair_appears_both_ways_round(graph):
    props, subj, obj, sizes = graph
    rels = {s.relations for s in build_skeletons(props, obj, subj, sizes, set())}
    assert {"P57>P69", "P69>P57"} <= rels


def test_three_hop_skeletons_extend_only_the_pairs_worth_enumerating(graph):
    props, subj, obj, sizes = graph
    none = [s for s in build_skeletons(props, obj, subj, sizes, set(), extend_top=0)]
    some = [s for s in build_skeletons(props, obj, subj, sizes, set(), extend_top=10)]
    assert not any(s.n_hops == 3 for s in none)
    triples = [s for s in some if s.n_hops == 3]
    assert triples and all(s.relations.count(">") == 2 for s in triples)
    # Every extended pair cleared the floor as a 2-hop skeleton in its own right.
    pools = {s.relations: s.est_pool for s in some if s.n_hops == 2}
    for t in triples:
        a, b, _ = t.relations.split(">")
        assert pools[f"{a}>{b}"] >= MIN_EST_POOL_FOR_EXTENSION


def _terms(graph):
    props, subj, obj, sizes = graph
    return ChainTerms.build(props, subj, obj, sizes, set())


def test_the_generalized_estimate_reproduces_the_enumerated_skeleton_at_both_lengths(graph):
    props, subj, obj, sizes = graph
    filed = {s.relations: s
             for s in build_skeletons(props, obj, subj, sizes, set(), extend_top=10)}
    terms = _terms(graph)
    for relations, skel in filed.items():
        live = estimate_chain(terms, relations.split(">"))
        for name in ("est_rows", "est_pool"):
            assert getattr(live, name) == pytest.approx(getattr(skel, name), rel=1e-12)
        assert replace(live, est_rows=0.0, est_pool=0.0) == replace(skel, est_rows=0.0,
                                                                    est_pool=0.0)


def test_extending_a_parent_offers_every_usable_tail_with_its_reason_for_rejection(graph):
    terms = _terms(graph)
    rows = list(extend_skeletons(terms, [("P57",)]))
    assert {s.relations for s in rows} == {f"P57>{pid}" for pid in terms.props}
    # A repeat and an unreachable junction are recorded rather than dropped, so the file stays the
    # complete record of what was considered.
    by_rel = {s.relations: s for s in rows}
    assert by_rel["P57>P57"].reject == "same_property"
    assert by_rel["P57>P571"].reject == "low_diversity"
    assert not by_rel["P57>P19"].reject


@pytest.fixture
def ladder():
    """Four hops that actually compose, since the pool-shaped fixture dead-ends after two."""
    props = {f"P{i}": _prop(f"P{i}", f"hop {i}") for i in range(1, 5)}
    props["P5"] = _prop("P5", "when", dt="Time", objs=20_000)
    subj_sigs = {f"P{i}": {f"Q{i}": 90_000} for i in range(1, 5)} | {"P5": {"Q4": 90_000}}
    obj_sigs = {f"P{i}": {f"Q{i + 1}": 90_000} for i in range(1, 5)} | {"P5": {}}
    sizes = {f"Q{i}": 100_000 for i in range(1, 6)}
    return ChainTerms.build(props, subj_sigs, obj_sigs, sizes, set())


def test_a_four_hop_extension_carries_every_hops_single_valued_and_sitelink_terms(ladder):
    three = estimate_chain(ladder, ["P1", "P2", "P3"])
    four = next(s for s in extend_skeletons(ladder, [("P1", "P2", "P3")])
                if s.relations == "P1>P2>P3>P4")
    assert four.n_hops == 4 and not four.reject
    # The added hop can only shrink the pool, since every term it contributes is a fraction.
    assert 0 < four.est_pool < three.est_pool
    # The terminal's own single-valued and sitelink terms are the only ones the fourth hop adds.
    p4 = ladder.props["P4"]
    assert four.est_pool == pytest.approx(
        three.est_pool * reach(ladder.obj_fracs["P3"], ladder.hits["P4"])
        * p4.single_frac * p4.obj_sitelink_frac)


def test_a_literal_still_terminates_a_four_hop_chain(ladder):
    four = estimate_chain(ladder, ["P1", "P2", "P3", "P5"])
    assert four.n_hops == 4 and four.terminal_literal and not four.reject
    # The rule survives the generalization: a literal may only ever be the last node.
    assert estimate_chain(ladder, ["P1", "P2", "P3", "P5", "P4"]).reject == "nonentity_middle"


def test_a_parent_naming_an_unknown_property_is_skipped_rather_than_raising(graph):
    assert list(extend_skeletons(_terms(graph), [("P57", "P9999")])) == []


def test_skeletons_past_three_hops_are_filed_in_their_own_length_s_file():
    assert relgraph.skeleton_path_for(3) == relgraph.skeleton_path()
    assert relgraph.skeleton_path_for(4).name.startswith("skeletons-4hop.csv")


def test_a_terminal_literal_is_flagged_so_the_spec_drops_its_sitelink(graph):
    props, subj, obj, sizes = graph
    by_rel = {s.relations: s for s in build_skeletons(props, obj, subj, sizes, set())}
    assert by_rel["P69>P571"].terminal_literal
    assert not by_rel["P57>P19"].terminal_literal


def test_the_thin_property_floor_bounds_the_cross_product(graph):
    props, subj, obj, sizes = graph
    props["P9"] = _prop("P9", "tiny", rows=10, subj=9, single=9, sl_s=9, sl_o=9)
    wide = {s.relations for s in build_skeletons(props, obj, subj, sizes, set(), min_rows=1)}
    narrow = {s.relations for s in build_skeletons(props, obj, subj, sizes, set(), min_rows=1000)}
    assert any(r.startswith("P9>") for r in wide)
    assert not any(r.startswith("P9>") for r in narrow)


# --- provisional templates ----------------------------------------------------
def test_the_generated_two_hop_question_matches_the_pool_that_shipped(graph):
    props, subj, obj, sizes = graph
    skel = next(s for s in build_skeletons(props, obj, subj, sizes, set())
                if s.relations == "P57>P19")
    spec = spec_from_skeleton(skel, props, {"Q11424": "film"})
    shipped = CHAIN_SPECS["film_director_birthplace"]
    assert spec.question_tmpl == "Where was the director of {film} born?"
    # The same sentence the hand-authored spec asks, less the year qualifier relgraph cannot infer.
    assert shipped.question_tmpl.replace("the {head_year} film ", "") == spec.question_tmpl
    assert spec.sub_q_tmpls == ("Who directed {film}?", "Where was {director} born?")


def test_a_prefix_question_truncates_before_its_own_hop_nests_the_phrase(graph):
    props, subj, obj, sizes = graph
    skel = next(s for s in build_skeletons(props, obj, subj, sizes, set(), extend_top=10)
                if s.relations == "P57>P69>P571")
    spec = spec_from_skeleton(skel, props, {"Q11424": "film"})
    assert spec.prefix_q_tmpls == ("Where did the director of {film} study?",)
    assert spec.question_tmpl == (
        "In what year was the school that the director of {film} attended founded?")


def test_every_relative_clause_of_phrase_carries_an_explicit_marker():
    # {x} at the end of the phrase (a noun phrase, or a passive/participial "... by/in {x}") is
    # unambiguous when nested; {x} mid-phrase needs an explicit "that"/"where" or nesting it
    # produces an unmarked, garbled run-on once two or more stack in one chain.
    for pid, (_, of) in PHRASINGS.items():
        if not of.endswith("{x}"):
            assert "that " in of or "where " in of, (
                f"{pid}: {of!r} needs an explicit relative pronoun")


def test_stacked_relative_clauses_stay_readable_when_nested_four_deep():
    # P17 and P1001 are both verb-final ("... is in", "... applies to"); nested together without
    # "that" this chain produced exactly the garbled run-on a reviewer flagged as unreadable.
    props = {p: _prop(p, label) for p, label in
              (("P840", "setting"), ("P17", "country"), ("P163", "flag"),
               ("P1001", "jurisdiction"))}
    skel = _skel("P840>P17>P163>P1001", n_hops=4)
    spec = spec_from_skeleton(skel, props, {})
    assert spec.question_tmpl == (
        "What jurisdiction does the flag of the country that the setting of {entity} is in "
        "apply to?"
    )


def test_a_generated_spec_satisfies_the_leak_guards_it_is_constructed_through(graph):
    # ChainSpec raises in __post_init__, so building one at all is the assertion.
    props, subj, obj, sizes = graph
    labels = {"Q11424": "film", "Q5": "human"}
    built = [spec_from_skeleton(s, props, labels)
             for s in build_skeletons(props, obj, subj, sizes, set(), extend_top=10) if s.viable]
    assert built and all(s.node_names[0] in s.question_tmpl for s in built)


def test_spec_from_skeleton_threads_the_object_signature_into_the_who_vs_what_fallback():
    # P9999 has no PHRASINGS entry, so the generic frame's who/what must read the passed signature.
    skel = _skel("P9999", n_hops=1, head_class="Q5")
    props = {"P9999": _prop("P9999", "life partner")}
    spec = spec_from_skeleton(skel, props, {"Q5": "human"}, {"P9999": {"Q5": 90, "Q1": 10}})
    assert spec.question_tmpl == "Who is the life partner of {human}?"


def test_an_unlabelled_head_class_still_yields_a_usable_placeholder(graph):
    props, subj, obj, sizes = graph
    skel = next(s for s in build_skeletons(props, obj, subj, sizes, set())
                if s.relations == "P57>P19")
    assert spec_from_skeleton(skel, props, {}).node_names[0] == "entity"


def test_a_property_without_a_hand_phrasing_falls_back_to_a_generic_one():
    ask, of = phrasing(Property("P4242", "favourite colour", "WikibaseItem"))
    assert ask == "What is the favourite colour of {x}?"
    assert of == "the favourite colour of {x}"


def test_a_human_dominated_object_signature_asks_who_not_what():
    prop = Property("P9999", "life partner", "WikibaseItem")
    ask, of = phrasing(prop, {"Q5": 90, "Q1": 10})
    assert ask == "Who is the life partner of {x}?"
    assert of == "the life partner of {x}"


def test_a_non_human_object_signature_still_asks_what():
    prop = Property("P9999", "operating system", "WikibaseItem")
    ask, _ = phrasing(prop, {"Q5": 1, "Q1": 99})
    assert ask == "What is the operating system of {x}?"


def test_a_hand_phrasing_wins_over_the_signature():
    # P26 (spouse) has no PHRASINGS entry of its own in this test's small property table, so a
    # property that DOES have one must ignore the signature entirely.
    ask, _ = phrasing(Property("P19", "place of birth", "WikibaseItem"), {"Q5": 100})
    assert ask == PHRASINGS["P19"][0]


def test_p47_has_its_own_phrasing_rather_than_the_naive_verb_phrase_frame():
    ask, of = phrasing(Property("P47", "shares border with", "WikibaseItem"))
    assert ask == "What country does {x} border?"
    assert of == "the country bordering {x}"


def test_a_label_that_is_already_possessive_does_not_repeat_the_of():
    ask, of = phrasing(Property("P279", "subclass of", "WikibaseItem"))
    assert ask == "What is the subclass of {x}?"
    assert of == "the subclass of {x}"


def test_a_brace_in_a_label_cannot_become_a_template_placeholder():
    # The only {x} left must be the one the frame put there, or the label captures the node.
    ask, _ = phrasing(Property("P4242", "set {x} of", "WikibaseItem"))
    assert ask.format(x="Q1") == "What is the set x of Q1?"


@pytest.mark.parametrize("label,want", [
    ("place of birth", "birth"), ("Director", "director"),
    ("1st edition", "edition"), ("head/coach", "coach"), ("", "node"),
])
def test_a_label_slugs_to_one_bare_token(label, want):
    assert slug(label) == want


def test_a_duplicate_node_name_is_disambiguated_rather_than_shadowing(graph):
    # A chain whose two relations share a label would otherwise name one placeholder twice.
    props, subj, obj, sizes = graph
    props["P69"] = Property(**{**props["P69"].__dict__, "label": "director"})
    skel = next(s for s in build_skeletons(props, obj, subj, sizes, set())
                if s.relations == "P57>P69")
    names = spec_from_skeleton(skel, props, {"Q11424": "film"}).node_names
    assert len(set(names)) == len(names)


# --- persistence --------------------------------------------------------------
def test_a_property_round_trips_through_its_csv(tmp_path, graph):
    props, *_ = graph
    path = tmp_path / "properties.csv"
    relgraph.save_properties(props, path)
    assert relgraph.load_properties(path) == props


def test_signatures_are_appended_so_a_kill_loses_at_most_one_property(tmp_path):
    path = tmp_path / "signatures.csv"
    relgraph.append_signature(path, "P57", "obj", {"Q5": 10})
    subj, obj = relgraph.load_signatures(path)
    assert obj == {"P57": {"Q5": 10}} and subj == {}
    relgraph.append_signature(path, "P57", "subj", {"Q11424": 7})
    subj, obj = relgraph.load_signatures(path)
    assert subj == {"P57": {"Q11424": 7}}
    assert path.read_text().count("side") == 1


def test_a_property_with_no_typed_values_is_recorded_so_a_resume_stops_refetching_it(tmp_path):
    path = tmp_path / "signatures.csv"
    relgraph.append_signature(path, "P57", "obj", {})
    _, obj = relgraph.load_signatures(path)
    assert obj == {"P57": {}}


def test_a_skeleton_round_trips_through_its_csv_row(tmp_path, graph):
    props, subj, obj, sizes = graph
    path = tmp_path / "skeletons.csv"
    skels = list(build_skeletons(props, obj, subj, sizes, set()))
    relgraph.write_rows(path, (relgraph._skeleton_row(s) for s in skels),
                        relgraph._SKELETON_FIELDS)
    with path.open() as fh:
        back = [skeleton_from_row(r) for r in csv.DictReader(fh)]
    assert [s.relations for s in back] == [s.relations for s in skels]
    assert [s.terminal_literal for s in back] == [s.terminal_literal for s in skels]
    assert back[0].est_pool == pytest.approx(skels[0].est_pool, rel=1e-6)


def test_the_top_view_ranks_by_projected_pool_and_skips_the_rejects(tmp_path):
    path = tmp_path / "skeletons.csv"
    rows = [
        _skel("P1>P2", est_pool=500.0),
        _skel("P3>P4", est_pool=900.0),
        _skel("P5>P6", est_pool=999.0, reject="thin_property"),
        _skel("P7>P8>P9", n_hops=3, est_pool=700.0, terminal_literal=True),
    ]
    relgraph.write_rows(path, (relgraph._skeleton_row(s) for s in rows),
                        relgraph._SKELETON_FIELDS)
    assert [r["relations"] for r in top_skeletons(path, 10)] == ["P3>P4", "P7>P8>P9", "P1>P2"]
    assert [r["relations"] for r in top_skeletons(path, 10, n_hops=2)] == ["P3>P4", "P1>P2"]


def test_a_row_filter_restricts_the_candidate_set_before_the_ranking(tmp_path):
    path = tmp_path / "skeletons.csv"
    rows = [_skel("P1>P2", est_pool=500.0),
            _skel("P3>P4", est_pool=900.0),
            _skel("P1>P2>P9", n_hops=3, est_pool=100.0)]
    relgraph.write_rows(path, (relgraph._skeleton_row(s) for s in rows),
                        relgraph._SKELETON_FIELDS)
    keep = lambda row: row["relations"].startswith("P1>P2")  # noqa: E731
    assert [r["relations"] for r in top_skeletons(path, 10, keep=keep)] == ["P1>P2", "P1>P2>P9"]
    # The bound is applied to what survives the filter, not to the file.
    assert [r["relations"] for r in top_skeletons(path, 1, keep=keep)] == ["P1>P2"]


def test_candidate_specs_never_hands_the_screener_two_candidates_under_one_key(
        tmp_path, monkeypatch, graph):
    props, *_ = graph
    path = tmp_path / "skeletons.csv"
    # Two different chains whose labels slug identically would collide on the generated key.
    rows = [_skel("P57>P19", est_pool=900.0, head_class="Q11424"),
            _skel("P57>P19", est_pool=800.0, head_class="Q11424")]
    relgraph.write_rows(path, (relgraph._skeleton_row(s) for s in rows),
                        relgraph._SKELETON_FIELDS)
    monkeypatch.setattr(relgraph, "load_properties", lambda *a, **k: props)
    monkeypatch.setattr(relgraph, "fetch_class_labels", lambda *a, **k: {"Q11424": "film"})
    specs = candidate_specs(path, n=5)
    assert len({s.key for s in specs}) == len(specs) == 2


@pytest.mark.network
def test_the_property_inventory_query_is_one_the_endpoint_answers():
    # Smoke only: that the wikibase vocabulary resolves, not what the counts are.
    props = relgraph.fetch_properties()
    assert len(props) > 10_000
    assert props["P31"].label == "instance of"
    assert sum(p.entity_valued for p in props.values()) > 1_000


def test_a_rank_band_can_be_read_past_the_head_of_the_ranking(tmp_path):
    # Size alone puts hub relations on top, so the interesting band starts below rank one.
    path = tmp_path / "skeletons.csv"
    rows = [_skel(f"P{i}>P9", est_pool=1000.0 - i) for i in range(6)]
    relgraph.write_rows(path, (relgraph._skeleton_row(s) for s in rows),
                        relgraph._SKELETON_FIELDS)
    assert [r["relations"] for r in top_skeletons(path, 2)] == ["P0>P9", "P1>P9"]
    assert [r["relations"] for r in top_skeletons(path, 2, skip=2)] == ["P2>P9", "P3>P9"]
    assert [r["relations"] for r in top_skeletons(path, 99, skip=5)] == ["P5>P9"]


@pytest.fixture
def selfloop():
    """A property whose objects are its own subjects, i.e. the administrative ladder's shape."""
    props = {"P131": _prop("P131", "located in the administrative territorial entity"),
             "P36": _prop("P36", "capital")}
    subj_sigs = {"P131": {"Q1": 90_000}, "P36": {"Q1": 90_000}}
    obj_sigs = {"P131": {"Q1": 90_000}, "P36": {"Q2": 90_000}}
    sizes = {"Q1": 100_000, "Q2": 100_000}
    return ChainTerms.build(props, subj_sigs, obj_sigs, sizes, set())


def test_a_ladder_repeats_only_when_ladders_are_allowed(selfloop):
    # The default is what every shipped skeleton file was enumerated under, so it must not move.
    assert estimate_chain(selfloop, ["P131", "P131"]).reject == "same_property"
    assert estimate_chain(selfloop, ["P131", "P131"], ladders=True).reject == ""


def test_a_non_ladder_property_still_cannot_repeat_even_with_ladders_allowed(selfloop):
    assert estimate_chain(selfloop, ["P36", "P36"], ladders=True).reject == "same_property"


def test_a_ladder_stops_at_max_repeats(selfloop):
    deep = ["P131"] * relgraph.MAX_LADDER_REPEATS
    assert estimate_chain(selfloop, deep, ladders=True).reject == ""
    assert estimate_chain(selfloop, [*deep, "P131"], ladders=True).reject == "same_property"


def test_a_ladder_mixed_with_another_hop_still_composes(selfloop):
    assert estimate_chain(selfloop, ["P131", "P131", "P36"], ladders=True).reject == ""


def test_extending_threads_the_ladder_flag_through(selfloop):
    plain = {s.relations: s.reject for s in extend_skeletons(selfloop, [("P131",)])}
    allowed = {s.relations: s.reject
               for s in extend_skeletons(selfloop, [("P131",)], ladders=True)}
    assert plain["P131>P131"] == "same_property"
    assert allowed["P131>P131"] == ""


def test_an_unaskable_relation_is_named_with_its_reason():
    assert relgraph.unaskable(["P50", "P19"]) == ""
    assert relgraph.unaskable(["P50", "P910"]) == "unaskable:P910:wikipedia_internal"


@pytest.fixture
def unaskable_graph():
    """Two askable relations against two the repo refuses to ask any English question about."""
    props = {"P50": _prop("P50", "author"), "P57": _prop("P57", "director"),
             "P910": _prop("P910", "topic's main category"),
             "P279": _prop("P279", "subclass of")}
    sigs = {pid: {"Q1": 90_000} for pid in props}
    return ChainTerms.build(props, sigs, dict(sigs), {"Q1": 100_000}, set())


def test_an_unaskable_relation_is_rejected_before_it_is_ever_measured(unaskable_graph):
    assert estimate_chain(unaskable_graph, ["P50", "P57"]).reject == ""
    assert estimate_chain(unaskable_graph, ["P50", "P910"]).reject == (
        "unaskable:P910:wikipedia_internal")


def test_an_unaskable_relation_is_rejected_wherever_it_sits_in_the_chain(unaskable_graph):
    want = "unaskable:P910:wikipedia_internal"
    assert estimate_chain(unaskable_graph, ["P910", "P50"]).reject == want
    assert estimate_chain(unaskable_graph, ["P50", "P910", "P57"]).reject == want
    assert estimate_chain(unaskable_graph, ["P50", "P57", "P910"]).reject == want


def test_the_unaskable_reject_reaches_the_cross_product_and_the_generalized_estimate_alike(
    unaskable_graph,
):
    # `build_skeletons` duplicates the estimate's arithmetic, so the reason has to reach both.
    props, sigs = unaskable_graph.props, {pid: {"Q1": 90_000} for pid in unaskable_graph.props}
    enumerated = {s.relations: s.reject
                  for s in build_skeletons(props, dict(sigs), sigs, {"Q1": 100_000}, set())}
    for relations, reject in enumerated.items():
        assert estimate_chain(unaskable_graph, relations.split(">")).reject == reject
    assert enumerated["P50>P910"] == "unaskable:P910:wikipedia_internal"


def test_a_ladder_relation_that_is_also_unaskable_is_still_rejected(unaskable_graph):
    # P279 sat in both lists, and "type is not a fact" is the stronger claim of the two.
    assert "P279" not in relgraph.LADDER_PIDS
    assert estimate_chain(unaskable_graph, ["P279", "P279"], ladders=True).reject == (
        "unaskable:P279:type_not_fact")


def test_top_skeletons_takes_an_injectable_score(tmp_path):
    path = tmp_path / "skeletons.csv"
    rows = [
        {"relations": "P1>P2", "labels": "", "n_hops": "2", "est_rows": "0", "est_pool": "10",
         "reach_min": "0", "single_min": "0", "sitelink_min": "0", "head_rows": "0",
         "head_class": "", "min_objects": "0", "terminal_literal": "False", "reject": ""},
        {"relations": "P3>P4", "labels": "", "n_hops": "2", "est_rows": "0", "est_pool": "99",
         "reach_min": "0", "single_min": "0", "sitelink_min": "0", "head_rows": "0",
         "head_class": "", "min_objects": "0", "terminal_literal": "False", "reject": ""},
    ]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # The default ordering is `est_pool`, which every existing caller depends on.
    assert [r["relations"] for r in top_skeletons(path, 0)] == ["P3>P4", "P1>P2"]
    flipped = top_skeletons(path, 0, score=lambda r: -float(r["est_pool"]))
    assert [r["relations"] for r in flipped] == ["P1>P2", "P3>P4"]


def test_the_label_rules_find_the_internal_families_and_spare_the_words_they_share():
    assert relgraph.label_unaskable("P910", "topic's main category") == "wikipedia_internal"
    assert relgraph.label_unaskable("P1855", "Wikidata property example") == "wikidata_internal"
    assert relgraph.label_unaskable("P5137", "item for this sense") == "lexicographic"
    assert relgraph.label_unaskable("P1950", "second family name in Spanish name") == "many_to_one"
    # A real fact whose label happens to carry a swept word is pinned askable by pid.
    assert relgraph.label_unaskable("P814", "IUCN protected areas category") == ""
    assert relgraph.label_unaskable("P50", "author") == ""


def test_the_table_is_closed_under_its_own_rules():
    # Every rule hit is materialized, since `data/relgraph/` is gitignored and a fresh clone that
    # swept a missing properties.csv would reject nothing.
    props = [_prop(pid, "") for pid in relgraph.UNASKABLE]
    assert relgraph.sweep_unaskable(props) == {}


def test_the_sweep_offers_only_the_datatypes_a_hop_can_traverse():
    found = relgraph.sweep_unaskable([
        _prop("P9001", "category for the view of the item"),
        _prop("P9002", "Commons category", dt="ExternalId"),
    ])
    assert list(found) == ["P9001"] and found["P9001"][0] == "wikipedia_internal"


def test_askable_drops_exactly_what_the_table_names():
    props = [_prop("P50", "author"), _prop("P910", "topic's main category")]
    assert [p.pid for p in relgraph.askable(props)] == ["P50"]
