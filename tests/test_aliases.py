"""Offline unit tests for English-Wikipedia alias expansion.

Network is injected via a stub `fetch` callable so the default suite stays
offline; the one real end-to-end lookup is marked `network`.
"""

import pytest

from comptail.data.schema import Entity
from comptail.freq.aliases import (
    AliasCache,
    AliasExpander,
    _parse_wiki_page,
    expand_aliases,
)

# --- pure response parser ----------------------------------------------------


def _page_payload(**page):
    return {"query": {"pages": [page]}}


def test_parse_wiki_page_collects_title_and_redirects():
    payload = _page_payload(
        title="Barack Obama",
        pageprops={"wikibase_item": "Q76"},
        redirects=[{"title": "Obama"}, {"title": "President Obama"}],
    )
    rec = _parse_wiki_page(payload)
    assert rec == {"qid": "Q76", "aliases": ["Barack Obama", "Obama", "President Obama"]}


def test_parse_wiki_page_handles_pageid_keyed_dict():
    # formatversion=1 returns pages as a pageid-keyed dict, not a list.
    payload = {"query": {"pages": {"205": {"title": "X", "pageprops": {"wikibase_item": "Q1"}}}}}
    assert _parse_wiki_page(payload) == {"qid": "Q1", "aliases": ["X"]}


def test_parse_wiki_page_empty_when_missing():
    assert _parse_wiki_page(_page_payload(title="Nope", missing=True)) == {}


def test_parse_wiki_page_empty_when_disambiguation():
    payload = _page_payload(
        title="Mercury", pageprops={"disambiguation": ""}, redirects=[{"title": "Hg"}]
    )
    assert _parse_wiki_page(payload) == {}


def test_parse_wiki_page_empty_when_no_pages():
    assert _parse_wiki_page({"query": {}}) == {}


# --- expander behaviour ------------------------------------------------------


def _stub(mapping):
    def fetch(name):
        return mapping.get(name, {})

    return fetch


def test_expand_populates_aliases(tmp_path):
    cache = AliasCache(tmp_path / "a.sqlite")
    fetch = _stub({"Barack Obama": {"qid": "Q76", "aliases": ["Barack Obama", "Obama"]}})
    exp = AliasExpander(cache=cache, fetch=fetch)
    out = exp.expand(Entity(name="Barack Obama"))
    assert out.qid == "Q76"
    assert "Obama" in out.aliases
    assert "Obama" in out.surface_forms()


def test_expand_dedups_and_caps(tmp_path):
    cache = AliasCache(tmp_path / "a.sqlite")
    dup = ["Foo", "Foo", "Bar", "Bar", "Baz"]
    fetch = _stub({"Foo": {"qid": "Q1", "aliases": dup}})
    exp = AliasExpander(cache=cache, fetch=fetch, max_aliases=2)
    out = exp.expand(Entity(name="Foo"))
    assert out.aliases == ("Foo", "Bar")  # deduped, capped at 2


def test_expand_failsoft_on_fetch_error(tmp_path):
    cache = AliasCache(tmp_path / "a.sqlite")

    def boom(name):
        raise RuntimeError("network down")

    exp = AliasExpander(cache=cache, fetch=boom)
    original = Entity(name="Somebody")
    out = exp.expand(original)
    assert out == original  # unchanged, no raise
    assert exp.misses == 1


def test_expand_negative_result_is_cached(tmp_path):
    cache = AliasCache(tmp_path / "a.sqlite")
    calls = {"n": 0}

    def fetch(name):
        calls["n"] += 1
        return {}  # API responded, no match

    exp = AliasExpander(cache=cache, fetch=fetch)
    exp.expand(Entity(name="Nobody"))
    exp.expand(Entity(name="Nobody"))
    assert calls["n"] == 1  # second lookup served from negative cache


def test_expand_uses_cache_across_expanders(tmp_path):
    path = tmp_path / "a.sqlite"
    fetch = _stub({"X": {"qid": "Q2", "aliases": ["X", "Ex"]}})
    AliasExpander(cache=AliasCache(path), fetch=fetch).expand(Entity(name="X"))

    def boom(name):
        raise AssertionError("should not be called — cache hit expected")

    out = AliasExpander(cache=AliasCache(path), fetch=boom).expand(Entity(name="X"))
    assert out.aliases == ("X", "Ex")


def test_alias_cache_roundtrip(tmp_path):
    cache = AliasCache(tmp_path / "a.sqlite")
    assert cache.get("k") is None
    cache.put("k", {"qid": "Q1", "aliases": ["a"]})
    assert cache.get("k") == {"qid": "Q1", "aliases": ["a"]}


def test_module_level_expand_aliases_smoke(tmp_path):
    # The stub-compatible convenience wrapper still works with an injected expander.
    fetch = _stub({"Z": {"qid": "Q3", "aliases": ["Z", "Zed"]}})
    exp = AliasExpander(cache=AliasCache(tmp_path / "a.sqlite"), fetch=fetch)
    out = expand_aliases(Entity(name="Z"), expander=exp)
    assert out.qid == "Q3"


@pytest.mark.network
def test_expand_real_wikidata():
    out = expand_aliases(Entity(name="Barack Obama"))
    assert out.qid == "Q76"
    assert any("Obama" in a for a in out.aliases)
