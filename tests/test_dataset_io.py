"""Offline unit tests for the frozen-dataset jsonl writer (no network)."""

import json

from comptail.data.dataset import dump_items, item_from_dict, item_to_dict, load_items
from comptail.data.schema import Entity, TwoHopItem


def _sample():
    return [
        TwoHopItem(
            item_id="work_author_birthplace-1",
            dataset="work_author_birthplace",
            question="Who is the mother of the director of Film X?",
            head=Entity(name="Film X", qid="Q10", aliases=("Film X (1990)",),
                        wiki_title="Film X (1990 film)"),
            bridge=Entity(name="John Smith", qid="Q11", aliases=("J. Smith", "Johnny Smith")),
            answer=Entity(name="Jane Roe"),
            sub_q_a="director of Film X?",
            sub_q_b="mother of John Smith?",
            reasoning_type="2hop_template",
            aliases_expanded=True,
        ),
        TwoHopItem(
            item_id="work_author_birthplace-2",
            dataset="work_author_birthplace",
            question="q2",
            head=Entity(name="UHF"),
            bridge=Entity(name="Orion Pictures"),
            answer=Entity(name="Herb Alpert"),
        ),
    ]


def test_item_dict_roundtrip_preserves_entities():
    item = _sample()[0]
    back = item_from_dict(item_to_dict(item))
    assert back == item
    assert back.bridge.aliases == ("J. Smith", "Johnny Smith")
    assert isinstance(back.head.aliases, tuple)
    # wiki_title is carried separately from name (pageviews keys on it).
    assert back.head.wiki_title == "Film X (1990 film)"
    assert back.answer.wiki_title is None


def test_dump_load_roundtrip(tmp_path):
    items = _sample()
    path = tmp_path / "items.jsonl"
    dump_items(items, path)
    loaded = load_items(path)
    assert loaded == items
    # aliases_expanded is compare=False on the dataclass; check it survived anyway.
    assert loaded[0].aliases_expanded is True


def test_dump_writes_one_json_object_per_line(tmp_path):
    path = tmp_path / "items.jsonl"
    dump_items(_sample(), path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["item_id"] == "work_author_birthplace-1"
