"""Offline unit tests for the pure SPARQL-row -> TwoHopItem mapping; the WDQS-hitting builders are
covered by a network-marked smoke test.
"""

from comptail.data.templated import (
    BIRTHPLACE_SCHEMA,
    SCHEMAS,
    ChainSchema,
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
        "answer": _uri("Q189288"),
        "answerLabel": _lit("Shrewsbury"),
        "answerAltLabel": _lit("Amwythig"),
        "answerTitle": _lit("Shrewsbury"),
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
    item = binding_to_item(_binding(), BIRTHPLACE_SCHEMA)
    assert item is not None
    assert item.item_id == "work_author_birthplace-Q782240"
    assert item.dataset == "work_author_birthplace"
    assert item.question == "Where was the author of On the Origin of Species born?"
    assert item.sub_q_a == "Who was the author of On the Origin of Species?"
    assert item.sub_q_b == "Where was Charles Darwin born?"
    # head / bridge / answer fully populated from Wikidata
    assert item.head.qid == "Q782240" and item.head.wiki_title == "On the Origin of Species"
    assert item.bridge.name == "Charles Darwin" and item.bridge.qid == "Q1035"
    assert item.answer.name == "Shrewsbury"
    assert item.answer.aliases == ("Amwythig",)
    assert item.aliases_expanded is True
    assert item.has_subquestions()


def test_bare_qid_label_falls_back_to_wiki_title():
    # A bare-QID label must fall back to the enwiki title so it never leaks into the question.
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
    assert binding_to_item(b, BIRTHPLACE_SCHEMA) is None


def test_items_from_bindings_dedupes_on_item_id():
    items = items_from_bindings([_binding(), _binding()], BIRTHPLACE_SCHEMA)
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


def test_sparql_not_exists_guards_follow_enforce_single():
    # work_author_birthplace sets enforce_single=False, enforcing single-valuedness in Python
    # instead.
    assert "NOT EXISTS" not in BIRTHPLACE_SCHEMA.sparql(limit=5)
    # A schema anchored on a rare r2 can afford the server-side guard.
    strict = ChainSchema(
        node_names=("work", "author", "answer"),
        r1_pid="P50",
        r2_pid="P184",
        question_tmpl="Q {work}?",
        sub_q_a_tmpl="A {work}?",
        sub_q_b_tmpl="B {author}?",
        enforce_single=True,
    )
    assert "NOT EXISTS" in strict.sparql(limit=5)


def test_birthplace_schema_registered():
    assert SCHEMAS["work_author_birthplace"] is BIRTHPLACE_SCHEMA
    assert (BIRTHPLACE_SCHEMA.r1_pid, BIRTHPLACE_SCHEMA.r2_pid) == ("P50", "P19")


# --- the streamed row count a progress bar reads -----------------------------
class _FakeResponse:
    """A response that hands its body over in fixed-size pieces, the way requests streams one."""

    status_code = 200

    def __init__(self, body: bytes, size: int):
        self._body, self._size = body, size

    def iter_content(self, chunk_size: int = 0):
        for i in range(0, len(self._body), self._size):
            yield self._body[i : i + self._size]

    def raise_for_status(self):
        return None


def _results(n):
    """A QLever result body, header included, since the header names `n0` too."""
    rows = ",".join(
        f'{{"n0": {{"type": "uri", "value": "http://www.wikidata.org/entity/Q{i}"}},'
        f' "n1": {{"type": "literal", "value": "x"}}}}' for i in range(n)
    )
    return f'{{"head": {{"vars": ["n0", "n1"]}}, "results": {{"bindings": [{rows}]}}}}'.encode()


def test_streamed_row_count_is_exact_at_every_chunk_size():
    """The count must not depend on where the socket happens to split the body."""
    from comptail.data.templated import _count_rows

    body = _results(37)
    for size in (1, 7, 64, 4096):
        seen = []
        text = _count_rows(_FakeResponse(body, size), "n0", seen.append)
        assert text.encode() == body
        assert seen[-1] == 37
        # A count that goes backwards would walk the bar backwards with it.
        assert seen == sorted(seen)


def test_streamed_run_sparql_returns_the_same_bindings(monkeypatch):
    """Counting rows is a bar, not a different query, so the rows it returns are unchanged."""
    from comptail.data import templated

    body = _results(5)

    class _Session:
        def get(self, url, params=None, headers=None, timeout=None, stream=False):
            assert stream is True
            return _FakeResponse(body, 16)

    seen = []
    rows = templated.run_sparql("SELECT ?n0 ?n1 WHERE {}", session=_Session(),
                                on_rows=seen.append, row_key="n0")
    assert len(rows) == 5
    assert seen[-1] == 5
