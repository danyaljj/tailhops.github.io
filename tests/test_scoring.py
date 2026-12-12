"""Offline unit tests for answer matching (no network)."""

from comptail.eval.scoring import extract_final_answer, is_correct, normalize_answer


def test_normalize_strips_articles_and_punctuation():
    assert normalize_answer("The Forrest-Gump!") == "forrestgump"


def test_is_correct_matches_surface_variant():
    assert is_correct("I think it was Robert Zemeckis.", ["Zemeckis"])


def test_is_correct_false_when_absent():
    assert not is_correct("It was Spielberg.", ["Zemeckis"])


def test_is_correct_any_of_multiple_gold_forms():
    assert is_correct("directed by R. Zemeckis", ["Robert Zemeckis", "R. Zemeckis"])


def test_the_answer_is_read_after_the_reasoning():
    text = "<think>The author is Jane, born in Springfield.</think>\nAnswer: Springfield"
    assert extract_final_answer(text) == "Springfield"


def test_the_last_answer_line_wins():
    assert extract_final_answer("Answer: first guess\nAnswer: Springfield") == "Springfield"


def test_without_an_answer_line_the_last_line_is_the_answer():
    assert extract_final_answer("<think>reasoning...</think>\nSpringfield") == "Springfield"
    assert extract_final_answer("Springfield") == "Springfield"


def test_a_gold_named_only_in_the_reasoning_does_not_count():
    text = "<think>Could be Springfield?</think>\nAnswer: Shelbyville"
    assert not is_correct(extract_final_answer(text), ["Springfield"])


def test_a_short_gold_must_match_whole_words():
    assert not is_correct("I need additional information.", ["The Ad"])
    assert not is_correct("He was born in Lisbon.", ["Bor"])


def test_hyphenated_possessive_and_plural_forms_still_match():
    assert is_correct("Duchy of Mecklenburg-Güstrow", ["Güstrow"])
    assert is_correct("Salem's Lot", ["Salem"])
    assert is_correct("Answer: 2014-2015", ["2015"])
    assert is_correct("the Habsburgs", ["Habsburg"])


def test_a_finer_answer_than_the_gold_is_wrong():
    assert not is_correct("Harvard Law School", ["Harvard University"])


def test_an_alias_counts_only_in_a_short_answer():
    assert is_correct("Answer: US dollar", ["United States dollar"], ["US dollar"])
    assert not is_correct("The father is Canadian, so the currency is the US dollar, not the euro",
                          ["United States dollar"], ["US dollar"])
    assert is_correct("The currency is the United States dollar, I believe, as it was then",
                      ["United States dollar"], ["US dollar"])
