"""The judge is a second, offline pass whose verdict is a separate column from the match scorer."""

from __future__ import annotations

from comptail.browsecomp.judge import build_grader_prompt, judge_items, parse_grade
from comptail.eval.model import Generation

_GRADE = (
    "extracted_final_answer: Utrecht\n"
    "reasoning: the answers match.\n"
    "correct: yes\n"
    "confidence: 85"
)


class _Judge:
    """Canned grader replies, keyed by call order."""

    def __init__(self, replies):
        self.replies = replies
        self.prompts: list[str] = []

    def generate_many(self, prompts, *, max_new_tokens=64):
        self.prompts = list(prompts)
        return [Generation(text=r) for r in self.replies]


def test_the_grader_prompt_carries_the_question_response_and_correct_answer():
    prompt = build_grader_prompt("Where signed?", "Exact Answer: Utrecht", "Utrecht")
    assert "Where signed?" in prompt
    assert "Exact Answer: Utrecht" in prompt
    assert "[correct_answer]: Utrecht" in prompt


def test_a_yes_grade_parses_as_correct():
    grade = parse_grade(_GRADE)
    assert grade.correct is True
    assert grade.extracted == "Utrecht"
    assert grade.confidence == 85.0


def test_a_no_grade_parses_as_incorrect():
    assert parse_grade(_GRADE.replace("correct: yes", "correct: no")).correct is False


def test_an_unparseable_grade_leaves_the_judge_column_unset():
    # Empty is what the gateway backend returns for a failed request.
    assert parse_grade("").correct is None
    assert parse_grade("the gateway fell over").correct is None


def test_judge_items_keys_grades_by_item_id():
    backend = _Judge([_GRADE, _GRADE.replace("correct: yes", "correct: no")])
    grades = judge_items(
        [
            ("a", "q1", "r1", "gold1"),
            ("b", "q2", "r2", "gold2"),
        ],
        backend,
    )
    assert grades["a"].correct is True
    assert grades["b"].correct is False
    assert len(backend.prompts) == 2


def test_the_judge_is_given_the_final_turn_not_the_whole_search_transcript():
    # `final_text` is what the driver passes; the transcript would show it the snippets.
    prompt = build_grader_prompt("Where signed?", "Exact Answer: Utrecht", "Utrecht")
    assert "tool_response" not in prompt
    assert "signed at Utrecht" not in prompt
