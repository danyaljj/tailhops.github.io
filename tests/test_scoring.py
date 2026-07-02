"""Offline unit tests for answer matching (no network)."""

from comptail.eval.scoring import is_correct, normalize_answer


def test_normalize_strips_articles_and_punctuation():
    assert normalize_answer("The Forrest-Gump!") == "forrestgump"


def test_is_correct_matches_surface_variant():
    assert is_correct("I think it was Robert Zemeckis.", ["Zemeckis"])


def test_is_correct_false_when_absent():
    assert not is_correct("It was Spielberg.", ["Zemeckis"])


def test_is_correct_any_of_multiple_gold_forms():
    assert is_correct("directed by R. Zemeckis", ["Robert Zemeckis", "R. Zemeckis"])
