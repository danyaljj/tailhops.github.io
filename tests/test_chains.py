"""Offline unit tests for the N-hop chain schema and its row -> item mapping (no network)."""

import pytest

from comptail.data import chains
from comptail.data.chains import (
    ASTEROID_SCHOOL_SPEC,
    BUILDING_ARCHITECT_SPEC,
    INVENTION_SCHOOL_SPEC,
    WORK_SCHOOL_SPEC,
    ChainSpec,
    items_from_rows,
    partition_numbered_eponyms,
    row_to_item,
    split_designation,
    year_from_literal,
)
from comptail.data.chains import (
    BIRTHPLACE_CAPITAL_SPEC as CAPITAL_SPEC,
)
from comptail.data.chains import (
    FILM_DIRECTOR_BIRTHPLACE_SPEC as FILM_SPEC,
)
from comptail.data.split import (
    dump_multihop_items,
    load_multihop_items,
    multihop_from_dict,
    multihop_to_dict,
)
from comptail.data.templated import BIRTHPLACE_SCHEMA

ENT = "http://www.wikidata.org/entity/"


def _row(inv, inventor, school, year, *, inv_qid="Q1", inventor_qid="Q2", school_qid="Q3"):
    """One QLever binding row for the invention chain."""
    cells = {
        "n0": ENT + inv_qid, "n0Label": inv, "n0Title": inv,
        "n1": ENT + inventor_qid, "n1Label": inventor, "n1Title": inventor,
        "n2": ENT + school_qid, "n2Label": school, "n2Title": school,
        "n3": year,
    }
    return {k: {"type": "literal", "value": v} for k, v in cells.items()}


def test_the_invention_spec_builds_a_four_node_item_with_a_literal_year():
    item = row_to_item(_row("Zipper", "Whitcomb Judson", "Knox College", "1837-01-01"),
                       INVENTION_SCHOOL_SPEC)
    assert item is not None
    assert item.n_hops == 3
    assert [e.name for e in item.nodes] == ["Zipper", "Whitcomb Judson", "Knox College", "1837"]
    assert item.head.name == "Zipper"
    assert item.answer.name == "1837"
    assert [e.name for e in item.bridges] == ["Whitcomb Judson", "Knox College"]


def test_the_literal_terminal_is_excluded_from_the_pageviews_axis():
    item = row_to_item(_row("Zipper", "Whitcomb Judson", "Knox College", "1837-01-01"),
                       INVENTION_SCHOOL_SPEC)
    assert item is not None
    # A year has no QID, so the rareness axis measures head + both bridges only.
    assert item.answer.qid is None
    assert [e.name for e in item.entity_nodes()] == [
        "Zipper", "Whitcomb Judson", "Knox College"
    ]


def test_each_sub_question_names_only_its_own_hop_source():
    item = row_to_item(_row("Zipper", "Whitcomb Judson", "Knox College", "1837-01-01"),
                       INVENTION_SCHOOL_SPEC)
    assert item is not None
    assert item.has_subquestions()
    assert item.sub_questions == (
        "Who invented Zipper?",
        "Where did Whitcomb Judson study?",
        "In what year was Knox College founded?",
    )
    # The composed question must not state either bridge.
    assert "Whitcomb Judson" not in item.question
    assert "Knox College" not in item.question


def test_a_question_template_naming_a_bridge_is_rejected():
    with pytest.raises(ValueError, match="may name only"):
        ChainSpec(
            relations=("P61", "P69"),
            node_names=("thing", "person", "school"),
            question_tmpl="Where did {person} study?",  # names the bridge outright
            sub_q_tmpls=("Who invented {thing}?", "Where did {person} study?"),
        )


def test_a_sub_question_naming_a_foreign_node_is_rejected():
    with pytest.raises(ValueError, match="sub-question 1"):
        ChainSpec(
            relations=("P61", "P69"),
            node_names=("thing", "person", "school"),
            question_tmpl="Where did the inventor of {thing} study?",
            sub_q_tmpls=("Who invented {thing}?", "Where did the inventor of {thing} study?"),
        )


def test_relation_and_node_counts_must_agree():
    with pytest.raises(ValueError, match="node names"):
        ChainSpec(
            relations=("P61", "P69"),
            node_names=("thing", "person"),
            question_tmpl="{thing}?",
            sub_q_tmpls=("{thing}?", "{person}?"),
        )
    with pytest.raises(ValueError, match="one sub-question per hop"):
        ChainSpec(
            relations=("P61", "P69"),
            node_names=("thing", "person", "school"),
            question_tmpl="{thing}?",
            sub_q_tmpls=("{thing}?",),
        )


def test_multi_valued_gold_is_dropped_at_every_hop():
    ok = _row("Zipper", "Judson", "Knox", "1837-01-01")
    # Hop 2 is ambiguous: the same inventor studied at two schools.
    amb_b = _row("Widget", "Smith", "Alpha", "1900-01-01",
                 inv_qid="Q10", inventor_qid="Q11", school_qid="Q12")
    amb_b2 = _row("Widget", "Smith", "Beta", "1901-01-01",
                  inv_qid="Q10", inventor_qid="Q11", school_qid="Q13")
    items = items_from_rows([ok, amb_b, amb_b2], INVENTION_SCHOOL_SPEC)
    assert [it.head.name for it in items] == ["Zipper"]


def test_a_head_with_two_inventors_is_dropped():
    a = _row("Gadget", "Ann", "Alpha", "1900-01-01", inv_qid="Q20", inventor_qid="Q21")
    b = _row("Gadget", "Bob", "Alpha", "1900-01-01", inv_qid="Q20", inventor_qid="Q22")
    assert items_from_rows([a, b], INVENTION_SCHOOL_SPEC) == []


def test_rows_are_deduped_on_item_id():
    row = _row("Zipper", "Judson", "Knox", "1837-01-01")
    assert len(items_from_rows([row, dict(row)], INVENTION_SCHOOL_SPEC)) == 1


def test_an_unparseable_terminal_date_drops_the_row():
    assert row_to_item(_row("Zipper", "Judson", "Knox", "unknown"), INVENTION_SCHOOL_SPEC) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1837-01-01T00:00:00Z", "1837"),
        ("1837-01-01", "1837"),
        ("-0386-01-01T00:00:00Z", "-386"),
        ("0627-01-01", "627"),
        ("not-a-date", None),
    ],
)
def test_year_extraction(raw, expected):
    assert year_from_literal(raw) == expected


def test_multihop_dict_roundtrip_preserves_nodes_and_subquestions():
    item = row_to_item(_row("Zipper", "Judson", "Knox", "1837-01-01"), INVENTION_SCHOOL_SPEC)
    assert item is not None
    back = multihop_from_dict(multihop_to_dict(item))
    assert back == item
    assert back.answer.qid is None
    assert back.sub_questions == item.sub_questions


def test_multihop_dump_load_roundtrip(tmp_path):
    items = [row_to_item(_row("Zipper", "Judson", "Knox", "1837-01-01"), INVENTION_SCHOOL_SPEC)]
    path = tmp_path / "items.jsonl"
    dump_multihop_items(items, path)
    assert load_multihop_items(path) == items


def test_the_sparql_binds_every_hop_and_leaves_the_literal_unsitelinked():
    q = INVENTION_SCHOOL_SPEC.sparql()
    assert "?n0 wdt:P61 ?n1 ." in q
    assert "?n1 wdt:P69 ?n2 ." in q
    assert "?n2 wdt:P571 ?n3 ." in q
    # Three entity nodes get sitelinks; the year terminal does not.
    assert q.count("schema:isPartOf") == 3
    assert "?n3Article" not in q


def test_the_invention_spec_declares_the_discovered_head_types_it_screens():
    # P61 is "discoverer or inventor", so the asteroids are excluded on the head's type.
    assert "Q6999" in INVENTION_SCHOOL_SPEC.head_type_exclude  # astronomical object
    assert "Q16521" in INVENTION_SCHOOL_SPEC.head_type_exclude  # taxon
    # The architect chain needs no screen, since P84 has only the one sense.
    assert BUILDING_ARCHITECT_SPEC.head_type_exclude == ()


def test_discovered_heads_are_partitioned_off_by_qid(monkeypatch):
    items = [
        row_to_item(_row("Zipper", "Judson", "Knox", "1837-01-01", inv_qid="Q1"),
                    INVENTION_SCHOOL_SPEC),
        row_to_item(_row("2073 Janacek", "Luboš Kohoutek", "Charles University", "1348-01-01",
                         inv_qid="Q2", inventor_qid="Q20", school_qid="Q30"),
                    INVENTION_SCHOOL_SPEC),
    ]
    monkeypatch.setattr(chains, "discovered_head_qids", lambda *a, **k: {"Q2"})
    kept, discovered = chains.partition_discovered_heads(items, INVENTION_SCHOOL_SPEC)
    assert [i.head.name for i in kept] == ["Zipper"]
    assert [i.head.name for i in discovered] == ["2073 Janacek"]


def _ast(asteroid, discoverer, school, year="1885-01-01", *, qid="Q1", title=None):
    """One QLever binding row for the asteroid chain, whose head surface comes from the title."""
    cells = {
        "n0": ENT + qid, "n0Label": asteroid, "n0Title": title or asteroid,
        "n1": ENT + "Q2", "n1Label": discoverer, "n1Title": discoverer,
        "n2": ENT + "Q3", "n2Label": school, "n2Title": school,
        "n3": year,
    }
    return {k: {"type": "literal", "value": v} for k, v in cells.items()}


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("8552 Hyoichi", ("8552", "Hyoichi")),
        ("(7579) 1990 TN1", ("7579", "1990 TN1")),
        ("7736 Nizhnij Novgorod", ("7736", "Nizhnij Novgorod")),
        ("Vesta", None),
    ],
)
def test_a_designation_splits_into_its_number_and_its_name(name, expected):
    assert split_designation(name) == expected


def test_a_numbered_head_takes_its_surface_from_the_enwiki_title():
    # The Wikidata label can still be the pre-naming provisional designation.
    item = row_to_item(_ast("(7703) 1991 RW", "Jim Cooney", "Yale University",
                            title="7703 Jimcooney"), ASTEROID_SCHOOL_SPEC)
    assert item is not None
    assert item.head.name == "7703 Jimcooney"
    assert "7703 Jimcooney" in item.question


def test_an_eponymous_name_token_is_stripped_leaving_the_designation_number():
    items = [row_to_item(_ast("2191 Uppsala", "Claes-Ingvar Lagerkvist", "Uppsala University"),
                         ASTEROID_SCHOOL_SPEC)]
    untouched, stripped, bare = partition_numbered_eponyms(items, ASTEROID_SCHOOL_SPEC)
    assert (untouched, stripped) == ([], [])
    # The whole name gave the school away, so only the number is left to identify the body.
    assert bare[0].head.name == "2191"
    assert bare[0].question == (
        "In what year was the university founded where the discoverer of asteroid 2191 studied?"
    )
    assert bare[0].sub_questions[0] == "Who discovered asteroid 2191?"
    assert bare[0].prefix_questions[0] == (
        "Where did the discoverer of asteroid 2191 study?"
    )


def test_a_partly_eponymous_name_keeps_the_tokens_that_reveal_nothing():
    items = [row_to_item(_ast("7736 Nizhnij Novgorod", "Lyudmila Zhuravlyova", "Novgorod College"),
                         ASTEROID_SCHOOL_SPEC)]
    _, stripped, bare = partition_numbered_eponyms(items, ASTEROID_SCHOOL_SPEC)
    assert bare == []
    assert stripped[0].head.name == "7736 Nizhnij"


def test_a_head_revealing_nothing_is_left_alone():
    items = [row_to_item(_ast("8552 Hyoichi", "Akimasa Nakamura", "University of Tsukuba"),
                         ASTEROID_SCHOOL_SPEC)]
    untouched, stripped, bare = partition_numbered_eponyms(items, ASTEROID_SCHOOL_SPEC)
    assert [i.head.name for i in untouched] == ["8552 Hyoichi"]
    assert (stripped, bare) == ([], [])


def test_a_stopword_remnant_is_not_left_standing_in_for_a_name():
    items = [row_to_item(_ast("1666 van Gent", "Hendrik van Gent", "Leiden University"),
                         ASTEROID_SCHOOL_SPEC)]
    _, stripped, bare = partition_numbered_eponyms(items, ASTEROID_SCHOOL_SPEC)
    # "1666 van" would identify nothing, so the number stands alone.
    assert stripped == []
    assert bare[0].head.name == "1666"


def test_the_asteroid_spec_restricts_its_heads_in_the_enumeration():
    q = ASTEROID_SCHOOL_SPEC.sparql()
    assert "VALUES ?headKind { wd:Q3863 }" in q
    assert "?n0 wdt:P31/wdt:P279* ?headKind ." in q
    # An include screen is the asteroid chain's alternative to P61's exclude screen.
    assert ASTEROID_SCHOOL_SPEC.head_type_exclude == ()
    assert INVENTION_SCHOOL_SPEC.head_type_include == ()


def test_the_work_spec_shares_its_first_hop_with_the_2_hop_pool():
    # Same relation and same wording, so a work asked both ways differs only past the author.
    assert WORK_SCHOOL_SPEC.relations[0] == BIRTHPLACE_SCHEMA.r1_pid
    assert WORK_SCHOOL_SPEC.sub_q_tmpls[0] == BIRTHPLACE_SCHEMA.sub_q_a_tmpl
    # P50 heads are screened by the enwiki sitelink alone — see "Conventions & gotchas".
    assert WORK_SCHOOL_SPEC.head_type_exclude == ()
    assert WORK_SCHOOL_SPEC.head_type_include == ()


def test_a_spec_without_a_head_type_screen_queries_nothing():
    # An empty exclusion short-circuits before any network call.
    assert chains.discovered_head_qids(["Q1"], BUILDING_ARCHITECT_SPEC.head_type_exclude) == set()


# --- the film pool: a head qualifier, and the remake collisions it exists to resolve ----------
def _film(film, director, place, year="1962-01-01", *, qid="Q1", dir_qid="Q2", place_qid="Q3"):
    """One QLever binding row for the film chain, whose head carries a release-date qualifier."""
    cells = {
        "n0": ENT + qid, "n0Label": film, "n0Title": film,
        "n1": ENT + dir_qid, "n1Label": director, "n1Title": director,
        "n2": ENT + place_qid, "n2Label": place, "n2Title": place,
        "n0Qual": year,
    }
    return {k: {"type": "literal", "value": v} for k, v in cells.items()}


def test_the_film_spec_puts_the_release_year_in_every_question_naming_the_head():
    item = row_to_item(_film("Cape Fear", "J. Lee Thompson", "Bristol"), FILM_SPEC)
    assert item is not None
    assert item.question == "Where was the director of the 1962 film Cape Fear born?"
    assert item.sub_questions == (
        "Who directed the 1962 film Cape Fear?",
        "Where was J. Lee Thompson born?",
    )
    # A 2-hop chain has no intermediate prefix to isolate.
    assert item.prefix_questions == ()


def test_the_film_answer_is_an_entity_so_it_keeps_a_popularity_axis():
    item = row_to_item(_film("Cape Fear", "J. Lee Thompson", "Bristol"), FILM_SPEC)
    assert item is not None
    assert item.answer.qid == "Q3"
    assert [e.name for e in item.entity_nodes()] == ["Cape Fear", "J. Lee Thompson", "Bristol"]


def test_a_head_qualifier_may_be_named_only_where_the_head_may_be():
    # The qualifier rides along with the head, but it cannot smuggle itself into a later hop.
    with pytest.raises(ValueError, match="sub-question 1"):
        ChainSpec(
            relations=("P1", "P2"), node_names=("a", "b", "c"),
            question_tmpl="{a}?", head_qualifier=("P577", "year"),
            sub_q_tmpls=("{a}?", "{b} in {head_year}?"),
        )


def test_an_unknown_qualifier_kind_is_rejected_at_construction():
    with pytest.raises(ValueError, match="unknown head qualifier kind"):
        ChainSpec(
            relations=("P1",), node_names=("a", "b"),
            question_tmpl="{a}?", sub_q_tmpls=("{a}?",), head_qualifier=("P577", "colour"),
        )


def test_a_numbered_head_may_not_also_carry_a_qualifier():
    # The designation number already identifies it, and the eponym stripper re-renders the surface.
    with pytest.raises(ValueError, match="needs no qualifier"):
        ChainSpec(
            relations=("P1",), node_names=("a", "b"),
            question_tmpl="{a}?", sub_q_tmpls=("{a}?",),
            head_numbered=True, head_qualifier=("P577", "year"),
        )


def test_a_head_missing_its_qualifier_is_dropped():
    row = _film("Cape Fear", "J. Lee Thompson", "Bristol")
    del row["n0Qual"]
    assert row_to_item(row, FILM_SPEC) is None


def test_several_release_dates_collapse_to_the_earliest_whatever_the_row_order():
    rows = [
        _film("Cape Fear", "J. Lee Thompson", "Bristol", "1962-04-12"),
        _film("Cape Fear", "J. Lee Thompson", "Bristol", "1961-11-18"),
    ]
    forward = items_from_rows(rows, FILM_SPEC)
    backward = items_from_rows(list(reversed(rows)), FILM_SPEC)
    assert len(forward) == 1
    assert forward[0].question == backward[0].question
    assert "1961 film" in forward[0].question


def test_a_remake_sharing_its_title_and_year_is_dropped_as_a_collision():
    # Two distinct films rendering one question have two different golds, so neither is answerable.
    items = items_from_rows(
        [
            _film("Cape Fear", "J. Lee Thompson", "Bristol", qid="Q1"),
            _film("Cape Fear", "Martin Scorsese", "Queens", qid="Q9", dir_qid="Q8",
                  place_qid="Q7"),
        ],
        FILM_SPEC,
    )
    kept, colliding = chains.partition_surface_collisions(items)
    assert kept == []
    assert len(colliding) == 2


def test_a_remake_in_another_year_is_kept_because_the_year_disambiguates_it():
    items = items_from_rows(
        [
            _film("Cape Fear", "J. Lee Thompson", "Bristol", "1962-01-01", qid="Q1"),
            _film("Cape Fear", "Martin Scorsese", "Queens", "1991-01-01", qid="Q9",
                  dir_qid="Q8", place_qid="Q7"),
        ],
        FILM_SPEC,
    )
    kept, colliding = chains.partition_surface_collisions(items)
    assert colliding == []
    assert sorted(i.question for i in kept) == [
        "Where was the director of the 1962 film Cape Fear born?",
        "Where was the director of the 1991 film Cape Fear born?",
    ]


def test_an_entity_answer_named_in_the_question_is_screened_as_leakage():
    # "Brooklyn", directed by someone born in Brooklyn, is answerable without the bridge.
    leaky = row_to_item(_film("Brooklyn", "John Crowley", "Brooklyn"), FILM_SPEC)
    clean = row_to_item(_film("Brooklyn", "John Crowley", "Cork"), FILM_SPEC)
    assert leaky is not None and clean is not None
    assert chains.head_reveals_bridge(leaky)
    assert not chains.head_reveals_bridge(clean)


def test_a_literal_terminal_is_not_subject_to_the_answer_leak_check():
    # A 3-hop chain answering "1837" must not be screened just because the head names that year.
    item = row_to_item(_row("The 1837 Engine", "Whitcomb Judson", "Knox College", "1837-01-01"),
                       INVENTION_SCHOOL_SPEC)
    assert item is not None
    assert item.answer.name == "1837" and item.answer.qid is None
    assert not chains.head_reveals_bridge(item)


def test_the_rendered_qualifier_is_stored_so_the_surface_can_be_reproduced():
    # Without it the validator's template round trip cannot re-render a qualifier-bearing head.
    item = row_to_item(_film("Cape Fear", "J. Lee Thompson", "Bristol"), FILM_SPEC)
    assert item is not None and item.head_qualifier == "1962"
    from comptail.data.split import multihop_from_dict, multihop_to_dict
    assert multihop_from_dict(multihop_to_dict(item)).head_qualifier == "1962"


def test_a_spec_without_a_qualifier_stores_none():
    item = row_to_item(_row("Zipper", "Whitcomb Judson", "Knox College", "1837-01-01"),
                       INVENTION_SCHOOL_SPEC)
    assert item is not None and item.head_qualifier is None


def test_the_validator_reproduces_a_qualifier_bearing_surface(tmp_path):
    from comptail.data.validate import check_multihop_item
    item = row_to_item(_film("Cape Fear", "J. Lee Thompson", "Bristol"), FILM_SPEC)
    assert item is not None
    raw = multihop_to_dict(item)
    assert check_multihop_item(raw, FILM_SPEC.key) == []
    # Dropping the stored qualifier makes the item unverifiable, which is a hard error.
    raw.pop("head_qualifier")
    names = [n for n, _ in check_multihop_item(raw, FILM_SPEC.key)]
    assert "missing_head_qualifier" in names


def test_the_validator_rejects_an_entity_answer_named_in_the_question():
    from comptail.data.validate import HARD_ERRORS, check_multihop_item
    leaky = row_to_item(_film("Brooklyn", "John Crowley", "Brooklyn"), FILM_SPEC)
    assert leaky is not None
    names = [n for n, _ in check_multihop_item(multihop_to_dict(leaky), FILM_SPEC.key)]
    assert "answer_leaked_into_question" in names
    assert "answer_leaked_into_question" in HARD_ERRORS


# --- the capital pool: a property-path hop, and the identity hop it drags in ------------------
def _capital(work, author, place, capital, *, qid="Q1", a_qid="Q2", p_qid="Q3", c_qid="Q4"):
    """One QLever binding row for the capital chain, whose last hop is a property path."""
    cells = {
        "n0": ENT + qid, "n0Label": work, "n0Title": work,
        "n1": ENT + a_qid, "n1Label": author, "n1Title": author,
        "n2": ENT + p_qid, "n2Label": place, "n2Title": place,
        "n3": ENT + c_qid, "n3Label": capital, "n3Title": capital,
    }
    return {k: {"type": "literal", "value": v} for k, v in cells.items()}


def test_a_slash_joined_relation_becomes_one_sparql_property_path():
    # The country between birthplace and capital is traversed, not measured, so it binds no node.
    assert chains.predicate_path("P17/P36") == "wdt:P17/wdt:P36"
    q = CAPITAL_SPEC.sparql()
    assert "?n2 wdt:P17/wdt:P36 ?n3 ." in q
    assert "?ctry" not in q and CAPITAL_SPEC.n_entity_nodes == 4


def test_the_capital_prefix_is_the_2_hop_pools_composed_question_verbatim():
    item = row_to_item(_capital("Ulysses", "James Joyce", "Rathgar", "Dublin"), CAPITAL_SPEC)
    assert item is not None
    assert item.question == (
        "What is the national capital of the birthplace of the author of Ulysses?"
    )
    # The p2 prefix IS `work_author_birthplace`'s question, so a paired 2-hop reading needs
    # no re-rendering.
    assert item.prefix_questions == (BIRTHPLACE_SCHEMA.question("Ulysses"),)
    assert item.sub_questions[0] == BIRTHPLACE_SCHEMA.sub_q_a("Ulysses")
    assert item.sub_questions[1] == BIRTHPLACE_SCHEMA.sub_q_b("James Joyce")


def test_the_capital_answer_is_an_entity_so_every_node_keeps_a_popularity_axis():
    item = row_to_item(_capital("Ulysses", "James Joyce", "Rathgar", "Dublin"), CAPITAL_SPEC)
    assert item is not None
    assert not CAPITAL_SPEC.terminal_literal
    assert [e.name for e in item.entity_nodes()] == \
        ["Ulysses", "James Joyce", "Rathgar", "Dublin"]


def test_an_author_born_in_the_capital_is_dropped_as_an_identity_hop():
    # 11.1% of this pool's chains end where they already were, which is a 2-hop question.
    born_there = row_to_item(_capital("Dubliners", "James Joyce", "Dublin", "Dublin",
                                      p_qid="Q3", c_qid="Q3"), CAPITAL_SPEC)
    elsewhere = row_to_item(_capital("Ulysses", "James Joyce", "Rathgar", "Dublin"), CAPITAL_SPEC)
    assert born_there is not None and elsewhere is not None
    assert chains.has_vacuous_hop(born_there)
    assert not chains.has_vacuous_hop(elsewhere)
    kept, vacuous = chains.partition_vacuous_hops([born_there, elsewhere])
    assert [i.item_id for i in kept] == [elsewhere.item_id]
    assert [i.item_id for i in vacuous] == [born_there.item_id]


def test_a_chain_whose_nodes_all_differ_survives_the_vacuous_screen():
    # Every other pool is unaffected, so the screen costs the existing splits nothing.
    item = row_to_item(_row("Zipper", "Whitcomb Judson", "Knox College", "1837-01-01"),
                       INVENTION_SCHOOL_SPEC)
    assert item is not None
    assert not chains.has_vacuous_hop(item)


def test_the_capital_pool_validates_as_a_four_node_chain(tmp_path):
    from comptail.data.validate import check_multihop_item
    item = row_to_item(_capital("Ulysses", "James Joyce", "Rathgar", "Dublin"), CAPITAL_SPEC)
    assert item is not None
    assert check_multihop_item(multihop_to_dict(item), CAPITAL_SPEC.key) == []


# --- the reduced sitelink set, which is what makes a deep chain measurable --------------------
def _spec(**kw):
    from comptail.data.chains import ChainSpec
    base = dict(
        relations=("P1", "P2"), node_names=("head", "bridge", "answer"),
        question_tmpl="What is the answer for {head}?",
        sub_q_tmpls=("What is the bridge of {head}?", "What is the answer of {bridge}?"),
    )
    return ChainSpec(**{**base, **kw})


def test_by_default_every_entity_node_needs_its_article():
    spec = _spec()
    assert spec.sitelink_indices == (0, 1, 2)
    assert sum("schema:about" in ln for ln in spec.where_lines()) == 3


def test_a_reduced_sitelink_set_emits_only_those_joins():
    spec = _spec(sitelink_nodes=(0, 2))
    assert spec.sitelink_indices == (0, 2)
    joins = [ln for ln in spec.where_lines() if "schema:about" in ln]
    assert len(joins) == 2
    assert "?n0Article" in joins[0] and "?n2Article" in joins[1]


def test_a_sitelink_node_outside_the_chain_is_refused():
    with pytest.raises(ValueError, match="outside the"):
        _spec(sitelink_nodes=(0, 9))


def test_a_reduced_spec_measures_a_chain_but_refuses_to_build_one():
    # The reduced set is a query-planner shortcut, so a build from it would leave a node untitled.
    with pytest.raises(ValueError, match="cannot build"):
        _spec(sitelink_nodes=(0, 2)).sparql()
    assert _spec().sparql().count("schema:about") == 3


def test_a_nodes_sitelink_and_label_lines_sit_right_after_it_is_bound():
    # Batching every sitelink/label at the end breaks QLever's planner past ~5 hops, so each one
    # must appear directly after the triple that binds its node, not gathered at the tail.
    spec = _spec()
    lines = spec.sparql().splitlines()
    hop0 = next(i for i, ln in enumerate(lines) if "?n0 wdt:P1 ?n1 ." in ln)
    hop1 = next(i for i, ln in enumerate(lines) if "?n1 wdt:P2 ?n2 ." in ln)
    assert any("?n1Article" in ln for ln in lines[hop0 + 1 : hop1])
    assert any('?n1 rdfs:label' in ln for ln in lines[hop0 + 1 : hop1])
    assert not any("?n2Article" in ln for ln in lines[hop0 + 1 : hop1])


def test_the_shipped_specs_are_unchanged_by_the_new_field():
    # A handful of specs registered 2026-08-30 deliberately restrict sitelink_nodes on deep
    # (>=5-hop) chains to keep QLever's query plan fast, per this repo's own documented
    # convention -- every other shipped spec still defaults to checking every entity node.
    from comptail.data.chains import CHAIN_SPECS
    for spec in CHAIN_SPECS.values():
        if spec.sitelink_nodes:
            assert spec.n_hops >= 5
        else:
            assert spec.sitelink_indices == tuple(range(spec.n_entity_nodes))


# --- the whole build ------------------------------------------------------------
def _build_rows():
    """Four invention rows: one clean, one eponymous, one discovered, one repeat of the clean."""
    return [
        _row("Zipper", "Whitcomb Judson", "Knox College", "1837-01-01"),
        _row("Burgers' equation", "Jan Burgers", "Leiden University", "1575-01-01",
             inv_qid="Q11", inventor_qid="Q12", school_qid="Q13"),
        _row("2073 Janacek", "Lubos Kohoutek", "Charles University", "1348-01-01",
             inv_qid="Q21", inventor_qid="Q22", school_qid="Q23"),
    ]


def test_the_build_runs_every_screen_and_records_what_each_one_removed(monkeypatch):
    monkeypatch.setattr(chains, "fetch_rows", lambda *a, **k: _build_rows())
    monkeypatch.setattr(chains, "discovered_head_qids", lambda *a, **k: {"Q21"})
    monkeypatch.setattr(chains, "true_ambiguous_hops", lambda *a, **k: {})
    build = chains.build_pool(INVENTION_SCHOOL_SPEC)
    assert (build.n_rows, build.n_heads, build.n_gold) == (3, 3, 3)
    removed = {s.name: s.removed for s in build.screens}
    assert removed == {
        "true_ambiguous_gold": 0, "discoveries": 1, "vacuous": 0, "eponyms": 1, "collisions": 0,
    }
    assert [i.head.name for i in build.items] == ["Zipper"]
    # Every screen's sentence is the one the CLI prints, so a build reads the same in both places.
    assert any("dropped 1 discovered heads" in line for line in build.lines)
    assert any("dropped 1 eponymous chains" in line for line in build.lines)


def test_a_screen_the_build_is_told_to_keep_does_not_run(monkeypatch):
    monkeypatch.setattr(chains, "fetch_rows", lambda *a, **k: _build_rows())
    monkeypatch.setattr(chains, "discovered_head_qids", lambda *a, **k: {"Q21"})
    monkeypatch.setattr(chains, "true_ambiguous_hops", lambda *a, **k: {})
    build = chains.build_pool(INVENTION_SCHOOL_SPEC, keep={"eponyms", "discoveries"})
    assert {s.name for s in build.screens} == {"true_ambiguous_gold", "vacuous", "collisions"}
    assert len(build.items) == 3


# --- true out-degree ambiguity, catching what a completed join hides ------------
def test_drop_true_ambiguous_removes_a_hop_flagged_by_true_out_degree():
    item = row_to_item(_row("Zipper", "Whitcomb Judson", "Knox College", "1837-01-01"),
                       INVENTION_SCHOOL_SPEC)
    assert item is not None
    kept, dropped = chains.drop_true_ambiguous([item], {1: {"Q2"}})  # inventor Q2 flagged at hop 1
    assert kept == [] and dropped == [item]


def test_drop_true_ambiguous_keeps_an_item_no_hop_flags():
    item = row_to_item(_row("Zipper", "Whitcomb Judson", "Knox College", "1837-01-01"),
                       INVENTION_SCHOOL_SPEC)
    assert item is not None
    kept, dropped = chains.drop_true_ambiguous([item], {1: {"Q99"}})
    assert kept == [item] and dropped == []


def test_a_survivorship_ambiguity_invisible_to_items_from_rows_is_caught_by_true_out_degree():
    """Reproduces the Charles-III/Diana pattern: only the branch that completes every later hop
    is ever returned as a row, so `items_from_rows` alone cannot see the sibling branch that
    silently failed to complete — the true-out-degree check catches it independently.
    """
    row = _row("Zipper", "Whitcomb Judson", "Knox College", "1837-01-01", inventor_qid="Q99991")
    items = items_from_rows([row], INVENTION_SCHOOL_SPEC)
    assert [i.nodes[1].qid for i in items] == ["Q99991"]
    kept, dropped = chains.drop_true_ambiguous(items, {1: {"Q99991"}})
    assert kept == [] and len(dropped) == 1


def test_true_out_degree_ambiguous_flags_a_source_with_more_than_one_value(monkeypatch):
    seen = []

    def _fake(query, **kw):
        seen.append(query)
        return [{"s": {"type": "uri", "value": ENT + "Q99991"}}]

    monkeypatch.setattr(chains, "run_sparql", _fake)
    out = chains.true_out_degree_ambiguous("P26", ["Q99991", "Q99992"])
    assert out == {"Q99991"}
    (query,) = seen
    assert "VALUES ?s { wd:Q99991 wd:Q99992 }" in query
    assert "?s wdt:P26 ?o ." in query
    assert "GROUP BY ?s" in query
    assert "FILTER(?k > 1)" in query


def test_true_out_degree_ambiguous_embeds_a_property_path(monkeypatch):
    seen = []
    monkeypatch.setattr(chains, "run_sparql", lambda q, **kw: seen.append(q) or [])
    chains.true_out_degree_ambiguous("P17/P36", ["Q1"])
    assert "?s wdt:P17/wdt:P36 ?o ." in seen[0]


def test_true_out_degree_ambiguous_chunks_a_large_qid_list(monkeypatch):
    seen = []
    monkeypatch.setattr(chains, "run_sparql", lambda q, **kw: seen.append(q) or [])
    qids = [f"Q{i}" for i in range(chains._DEGREE_CHUNK + 1)]
    chains.true_out_degree_ambiguous("P26", qids)
    assert len(seen) == 2


def test_true_ambiguous_hops_queries_each_hop_over_its_own_source_qids(monkeypatch):
    item = row_to_item(_row("Zipper", "Whitcomb Judson", "Knox College", "1837-01-01"),
                       INVENTION_SCHOOL_SPEC)
    assert item is not None
    seen = []

    def _fake(relation, qids, session=None):
        seen.append((relation, sorted(qids)))
        return set()

    monkeypatch.setattr(chains, "true_out_degree_ambiguous", _fake)
    chains.true_ambiguous_hops(INVENTION_SCHOOL_SPEC, [item])
    assert seen == [("P61", ["Q1"]), ("P69", ["Q2"]), ("P571", ["Q3"])]


def test_a_true_out_degree_ambiguity_is_reported_and_removed_by_the_build(monkeypatch):
    monkeypatch.setattr(chains, "fetch_rows", lambda *a, **k: _build_rows())
    monkeypatch.setattr(chains, "discovered_head_qids", lambda *a, **k: set())
    monkeypatch.setattr(chains, "true_ambiguous_hops", lambda spec, items, **k: {1: {"Q2"}})
    build = chains.build_pool(INVENTION_SCHOOL_SPEC)
    screen = next(s for s in build.screens if s.name == "true_ambiguous_gold")
    assert screen.removed == 1
    assert "Zipper" not in [i.head.name for i in build.items]


def test_a_screen_nobody_can_keep_is_a_typo_rather_than_a_silent_full_build(monkeypatch):
    monkeypatch.setattr(chains, "fetch_rows", lambda *a, **k: _build_rows())
    with pytest.raises(ValueError, match="unknown screen"):
        chains.build_pool(INVENTION_SCHOOL_SPEC, keep={"eponymous"})


def test_a_screen_that_removed_nothing_names_no_example(monkeypatch):
    monkeypatch.setattr(chains, "fetch_rows",
                        lambda *a, **k: [_row("Zipper", "Whitcomb Judson", "Knox", "1837-01-01")])
    monkeypatch.setattr(chains, "discovered_head_qids", lambda *a, **k: set())
    monkeypatch.setattr(chains, "true_ambiguous_hops", lambda *a, **k: {})
    build = chains.build_pool(INVENTION_SCHOOL_SPEC)
    assert not any(line.endswith("e.g. ") for line in build.lines)


def test_staged_enumeration_can_be_forced_below_the_node_count_heuristic(monkeypatch):
    from comptail.data import chains
    from comptail.data.chains import CHAIN_SPECS

    spec = CHAIN_SPECS["film_director_birthplace"]
    assert spec.n_entity_nodes <= chains.STAGED_FETCH_ENTITY_NODES
    called = []
    monkeypatch.setattr(chains, "fetch_rows_staged",
                        lambda s, limit=None, session=None: called.append("staged") or [])
    monkeypatch.setattr(chains, "run_sparql", lambda *a, **kw: called.append("one-query") or [])
    chains.fetch_rows(spec, staged=True)
    assert called == ["staged"]


def test_the_node_count_heuristic_still_decides_when_nothing_is_forced(monkeypatch):
    from comptail.data import chains
    from comptail.data.chains import CHAIN_SPECS

    spec = CHAIN_SPECS["film_director_birthplace"]
    called = []
    monkeypatch.setattr(chains, "fetch_rows_staged",
                        lambda s, limit=None, session=None: called.append("staged") or [])
    monkeypatch.setattr(chains, "run_sparql", lambda *a, **kw: called.append("one-query") or [])
    chains.fetch_rows(spec)
    assert "staged" not in called
