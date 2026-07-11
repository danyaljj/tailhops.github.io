"""Offline unit tests for the templated (Wikidata) dataset mapping (no network).

Only the pure SPARQL-row -> TwoHopItem mapping is exercised here; ``run_sparql`` /
``build_items`` hit WDQS and are covered by a network-marked smoke test elsewhere.
"""

from comptail.data.templated import (
    ADVISOR_SCHEMA,
    BIRTHPLACE_SCHEMA,
    SCHEMAS,
    _aliases_from_altlabel,
    _qid_from_uri,
    binding_to_item,
    items_from_bindings,
)


def _uri(qid):
    return {"type": "uri", "value": f"http://www.wikidata.org/entity/{qid}"}


def _lit(v):
    return {"type": "literal", "value": v}


def _binding():
    return {
        "head": _uri("Q782240"),
        "headLabel": _lit("On the Origin of Species"),
        "headAltLabel": _lit("The Origin of Species, Origin of Species"),
        "headTitle": _lit("On the Origin of Species"),
        "bridge": _uri("Q1035"),
        "bridgeLabel": _lit("Charles Darwin"),
        "bridgeAltLabel": _lit("Darwin"),
        "bridgeTitle": _lit("Charles Darwin"),
        "answer": _uri("Q205739"),
        "answerLabel": _lit("John Stevens Henslow"),
        "answerAltLabel": _lit("Henslow"),
        "answerTitle": _lit("John Stevens Henslow"),
    }


def test_qid_from_uri():
    assert _qid_from_uri("http://www.wikidata.org/entity/Q42") == "Q42"
    assert _qid_from_uri("http://www.wikidata.org/entity/P50") is None
    assert _qid_from_uri("https://en.wikipedia.org/wiki/Foo") is None


def test_aliases_split_and_drop_canonical():
    got = _aliases_from_altlabel(
        "The Origin of Species, Origin of Species", "On the Origin of Species"
    )
    assert got == ("The Origin of Species", "Origin of Species")
    # canonical is dropped even if it appears in the altLabel list
    assert _aliases_from_altlabel("Darwin, Charles Darwin", "Charles Darwin") == ("Darwin",)
    assert _aliases_from_altlabel(None, "x") == ()


def test_binding_maps_to_full_item():
    item = binding_to_item(_binding(), ADVISOR_SCHEMA)
    assert item is not None
    assert item.item_id == "wd_advisor-Q782240"
    assert item.dataset == "wd_advisor"
    assert item.question == (
        "Who was the doctoral advisor of the author of On the Origin of Species?"
    )
    assert item.sub_q_a == "Who was the author of On the Origin of Species?"
    assert item.sub_q_b == "Who was the doctoral advisor of Charles Darwin?"
    # head / bridge / answer fully populated from Wikidata
    assert item.head.qid == "Q782240" and item.head.wiki_title == "On the Origin of Species"
    assert item.bridge.name == "Charles Darwin" and item.bridge.qid == "Q1035"
    assert item.answer.name == "John Stevens Henslow"
    assert item.answer.aliases == ("Henslow",)
    assert item.aliases_expanded is True
    assert item.has_subquestions()


def test_bare_qid_label_falls_back_to_wiki_title():
    # The WDQS label service sometimes returns the bare QID as the "label"; the
    # reliable enwiki title (headTitle/bridgeTitle) must be used for the name so it
    # never leaks into the templated question, e.g. "Where was Q42 born?".
    b = _binding()
    b["bridgeLabel"] = _lit("Q1035")  # label service failed for the author
    item = binding_to_item(b, BIRTHPLACE_SCHEMA)
    assert item is not None
    assert item.bridge.name == "Charles Darwin"  # from bridgeTitle, not the QID
    assert item.bridge.qid == "Q1035"
    assert item.sub_q_b == "Where was Charles Darwin born?"
    assert "Q1035" not in item.sub_q_b


def test_bare_qid_label_keeps_qid_when_no_title():
    # No usable title either -> keep the raw QID rather than inventing a name.
    b = _binding()
    b["bridgeLabel"] = _lit("Q1035")
    b.pop("bridgeTitle")
    item = binding_to_item(b, BIRTHPLACE_SCHEMA)
    assert item is not None
    assert item.bridge.name == "Q1035"


def test_binding_without_head_qid_is_dropped():
    b = _binding()
    b["head"] = {"type": "bnode", "value": "t123"}  # not an entity IRI -> no qid
    assert binding_to_item(b, ADVISOR_SCHEMA) is None


def test_items_from_bindings_dedupes_on_item_id():
    items = items_from_bindings([_binding(), _binding()], ADVISOR_SCHEMA)
    assert len(items) == 1


def test_items_from_bindings_drops_head_with_multiple_bridges():
    # Same head (work), two different authors -> ambiguous first hop, dropped.
    b1 = _binding()
    b2 = _binding()
    b2["bridge"] = _uri("Q999")
    b2["bridgeLabel"] = _lit("Someone Else")
    assert items_from_bindings([b1, b2], BIRTHPLACE_SCHEMA) == []


def test_items_from_bindings_drops_bridge_with_multiple_answers():
    # Same author, two different birthplaces -> ambiguous second hop, dropped.
    b1 = _binding()
    b2 = _binding()
    b2["head"] = _uri("Q55555")  # different work, same author, different place
    b2["headTitle"] = _lit("Another Work")
    b2["headLabel"] = _lit("Another Work")
    b2["answer"] = _uri("Q7777")
    b2["answerLabel"] = _lit("Elsewhere")
    assert items_from_bindings([b1, b2], BIRTHPLACE_SCHEMA) == []


def test_birthplace_sparql_omits_not_exists_but_advisor_keeps_it():
    assert "NOT EXISTS" not in BIRTHPLACE_SCHEMA.sparql(limit=5)
    assert "NOT EXISTS" in ADVISOR_SCHEMA.sparql(limit=5)


def test_birthplace_schema_registered_and_maps_second_hop_to_place():
    assert SCHEMAS["wd_birthplace"] is BIRTHPLACE_SCHEMA
    assert (BIRTHPLACE_SCHEMA.r1_pid, BIRTHPLACE_SCHEMA.r2_pid) == ("P50", "P19")

    # Same binding rows, but the birthplace schema phrases the second hop as a
    # place-of-birth question and stamps a wd_birthplace item_id.
    b = _binding()
    b["answerLabel"] = _lit("Shrewsbury")
    b["answerTitle"] = _lit("Shrewsbury")
    item = binding_to_item(b, BIRTHPLACE_SCHEMA)
    assert item is not None
    assert item.item_id == "wd_birthplace-Q782240"
    assert item.dataset == "wd_birthplace"
    assert item.question == "Where was the author of On the Origin of Species born?"
    assert item.sub_q_a == "Who was the author of On the Origin of Species?"
    assert item.sub_q_b == "Where was Charles Darwin born?"
    assert item.answer.name == "Shrewsbury"
