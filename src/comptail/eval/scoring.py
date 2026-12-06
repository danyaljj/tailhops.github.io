"""How an answer is scored: it is right if it contains any spelling of the gold, once normalized."""

from __future__ import annotations

import re
import string
import unicodedata
from collections.abc import Sequence

ANSWER_LINE = re.compile(r"(?:^|\n)\s*answer\s*[:\-]\s*(.+)", re.IGNORECASE)


def normalize_answer(text: str) -> str:
    """Lowercase, and drop punctuation, articles and extra spaces, as SQuAD scoring does."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def is_correct(prediction: str, golds: Sequence[str]) -> bool:
    """Whether any spelling of the gold appears in the prediction."""
    prediction = normalize_answer(prediction)
    return any(gold and gold in prediction for gold in map(normalize_answer, golds))


def extract_final_answer(text: str) -> str:
    """The text after the reasoning, taken from its last `Answer:` line or else its last line."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        text = text.rsplit("<think>", 1)[1]
    text = text.strip()
    markers = list(ANSWER_LINE.finditer(text))
    if markers:
        return markers[-1].group(1).strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else text
