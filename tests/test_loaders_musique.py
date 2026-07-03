"""Offline unit tests for the dataset row-mapping (no network).

Locks the dataset-coupled mapping contract: MuSiQue's `<head> >> <relation>`
decomposition format and 2Wiki's evidence triples.
"""

from comptail.data.loaders import _head_from_musique, _map_2wiki_row, _map_musique_row


def test_head_from_musique_takes_entity_before_separator():
    assert _head_from_musique({"question": "UHF >> distributed by"}) == "UHF"


def test_head_from_musique_preserves_commas_and_titles():
    q = {"question": "Philippe, Duke of Orléans >> father"}
    assert _head_from_musique(q) == "Philippe, Duke of Orléans"


def test_head_from_musique_falls_back_without_separator():
    # A natural-language hop with no ">>" separator degrades to the stripped text.
    assert _head_from_musique({"question": "Who founded Orion Pictures?"}) == (
        "Who founded Orion Pictures"
    )


def test_map_musique_row_builds_two_hop_item():
    row = {
        "id": "abc",
        "question": "Who is the spouse of the distributor of UHF's founder?",
        "answer": "Herb Alpert",
        "question_decomposition": [
            {"question": "UHF >> distributed by", "answer": "Orion Pictures"},
            {"question": "#1 >> founded by", "answer": "John Doe"},
        ],
    }
    item = _map_musique_row(row, index=0)
    assert item is not None
    assert item.item_id == "musique-abc"
    assert item.head.name == "UHF"
    assert item.bridge.name == "Orion Pictures"
    assert item.answer.name == "Herb Alpert"
    # hop-B "#1" placeholder is resolved to the bridge surface form.
    assert item.sub_q_b == "Orion Pictures >> founded by"


def test_map_musique_row_skips_non_two_hop():
    row = {"id": "x", "question": "q", "answer": "a", "question_decomposition": [{"a": 1}]}
    assert _map_musique_row(row, index=0) is None


def test_map_2wiki_row_unpacks_evidence_triples():
    row = {
        "_id": "w1",
        "type": "bridge",
        "question": "Who is the mother of the director of Film X?",
        "answer": "Jane Roe",
        "evidences": [
            ["Film X", "director", "John Smith"],
            ["John Smith", "mother", "Jane Roe"],
        ],
    }
    item = _map_2wiki_row(row, index=0)
    assert item is not None
    assert item.item_id == "2wiki-w1"
    assert item.head.name == "Film X"
    assert item.bridge.name == "John Smith"
    assert item.answer.name == "Jane Roe"
    assert item.reasoning_type == "bridge"


def test_map_2wiki_row_skips_wrong_type_or_short_evidence():
    assert _map_2wiki_row({"type": "comparison", "evidences": []}, index=0) is None
    assert (
        _map_2wiki_row({"type": "bridge", "evidences": [["a", "b", "c"]]}, index=0) is None
    )
