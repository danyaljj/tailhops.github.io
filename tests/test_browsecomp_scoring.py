"""The BrowseComp extractor exists because `extract_final_answer` reads the confidence line as the
answer.
"""

from __future__ import annotations

from comptail.browsecomp.scoring import extract_answer, score
from comptail.eval.scoring import extract_final_answer

_REPLY = (
    "Explanation: the treaty was signed there.\n"
    "Exact Answer: Utrecht\n"
    "Confidence: 85%"
)


def test_the_shared_extractor_would_have_read_the_confidence_line_as_the_answer():
    # The reason this module exists, pinned so the fallback is never quietly re-adopted.
    assert extract_final_answer(_REPLY) == "Confidence: 85%"


def test_the_exact_answer_line_is_preferred_over_the_last_line():
    assert extract_answer(_REPLY).answer == "Utrecht"


def test_the_confidence_percentage_is_captured_as_a_number():
    assert extract_answer(_REPLY).confidence == 85.0


def test_a_missing_confidence_reads_as_none():
    assert extract_answer("Exact Answer: Utrecht").confidence is None


def test_a_trailing_confidence_line_is_not_mistaken_for_the_answer():
    # No answer marker at all, so the fallback runs — and must skip the confidence line.
    assert extract_answer("Utrecht\nConfidence: 85%").answer == "Utrecht"


def test_the_thinking_trace_is_stripped_before_extraction():
    text = "<think>Exact Answer: Ghent</think>\nExact Answer: Utrecht\nConfidence: 90%"
    assert extract_answer(text).answer == "Utrecht"


def test_the_repo_answer_marker_is_still_honoured_when_the_official_format_is_missing():
    assert extract_answer("Answer: Utrecht").answer == "Utrecht"


def test_the_last_exact_answer_wins_when_the_model_restates_it():
    assert extract_answer("Exact Answer: Ghent\nExact Answer: Utrecht").answer == "Utrecht"


def test_score_matches_the_gold_and_returns_what_it_scored():
    correct, extracted = score(_REPLY, "Utrecht")
    assert correct
    assert extracted.answer == "Utrecht"
    assert not score(_REPLY, "Ghent")[0]
