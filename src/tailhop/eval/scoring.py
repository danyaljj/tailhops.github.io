"""How an answer is scored: right if it names the gold, or a vetted alias of it, as whole words."""

from __future__ import annotations

import re
import string
import unicodedata
from collections.abc import Sequence

ANSWER_LINE = re.compile(r"(?:^|\n)\s*answer\s*[:\-]\s*(.+)", re.IGNORECASE)
ANSWER_PREFIX = re.compile(r"^\s*answer\s*:\s*", re.IGNORECASE)
# Dashes and curly quotes are punctuation too, so a hyphenated or possessive name splits into words.
TO_SPACE = str.maketrans({c: " " for c in string.punctuation + "–—’‘“”´"})
# An alias counts only in an answer at most this many words longer than the alias itself.
ALIAS_SLACK = 3


def normalize_answer(text: str) -> str:
    """Lowercase, and drop punctuation, articles and extra spaces, as SQuAD scoring does."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def spaced_answer(text: str) -> str:
    """As `normalize_answer`, but punctuation becomes a space rather than vanishing."""
    text = unicodedata.normalize("NFKC", text).lower().translate(TO_SPACE)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def names(prediction: str, golds: Sequence[str]) -> bool:
    """Whether any gold appears in the prediction as whole words, allowing a plural `s`."""
    for norm in (normalize_answer, spaced_answer):
        text = norm(prediction)
        for gold in golds:
            target = norm(gold)
            if target and re.search(rf"(?<!\w){re.escape(target)}s?(?!\w)", text):
                return True
    return False


def is_correct(prediction: str, golds: Sequence[str], aliases: Sequence[str] = ()) -> bool:
    """Whether the prediction names a gold, or a vetted alias in an answer barely longer than it."""
    length = len(spaced_answer(ANSWER_PREFIX.sub("", prediction)).split())
    short = [a for a in aliases if length <= len(spaced_answer(a).split()) + ALIAS_SLACK]
    return names(prediction, [*golds, *short])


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
