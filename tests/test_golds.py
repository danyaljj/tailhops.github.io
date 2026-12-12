"""Offline tests for vetting the other names an answer may be given by."""

import json

from comptail.analysis import golds
from comptail.analysis.golds import Question, vetted


def question(text="What currency does the country of the father of X use?", others=("X",)):
    return Question("q", text, ("United States dollar",), "Q4917", "United States dollar", others)


def test_aliases_and_redirects_are_vetted_and_deduplicated():
    names = {"Q4917": {"label": "United States dollar",
                       "aliases": ["USD", "US dollar", "dollar", "U.S. dollar", "$"]}}
    redirects = {"United States dollar": ["US Dollar", "American dollar"]}
    # The label repeats the gold, lower-case and short names go, and a respelling counts once.
    assert vetted(question(), names, redirects) == ["USD", "US dollar", "American dollar"]


def test_a_name_the_question_or_another_node_uses_is_not_accepted():
    names = {"Q4917": {"label": None, "aliases": ["Greenback", "Dollar Bill"]}}
    q = question(text="What currency does Greenback County use?", others=("Dollar Bill",))
    assert vetted(q, names, {}) == []


def test_load_names_drops_vandalism(tmp_path, monkeypatch):
    path = tmp_path / "names.json"
    path.write_text(json.dumps({"Q1": {"label": "Sophie Rain", "aliases": ["Suzannah Thoresen"]}}))
    monkeypatch.setattr(golds, "NAMES", path)
    assert golds.load_names() == {"Q1": {"label": None, "aliases": ["Suzannah Thoresen"]}}
