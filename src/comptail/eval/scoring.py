"""Answer matching: did the model's generation contain the gold answer.

Uses alias-aware, normalized containment so a correct answer written a different
way still counts (otherwise the tail looks artificially worse). Kept separate
from the runner so the matching policy is a single, testable surface.

STATUS: normalization implemented; alias-aware matching to extend once
`freq.aliases` lands.
"""

from __future__ import annotations

import re
import string
import unicodedata
from collections.abc import Sequence


def normalize_answer(text: str) -> str:
    """SQuAD-style normalization: lowercase, strip punctuation/articles/space."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def is_correct(prediction: str, gold_surface_forms: Sequence[str]) -> bool:
    """True if any normalized gold surface form appears in the prediction."""
    pred = normalize_answer(prediction)
    for gold in gold_surface_forms:
        g = normalize_answer(gold)
        if g and g in pred:
            return True
    return False


# A reasoning model emits a `<think>...</think>` trace before its answer; an
# explicit `Answer:` marker is requested in the prompt. Matching against the raw
# generation would score the scratchpad, so peel the trace + marker off first.
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_ANSWER_RE = re.compile(r"(?:^|\n)\s*answer\s*[:\-]\s*(.+)", re.IGNORECASE)


def extract_final_answer(text: str) -> str:
    """Pull the final answer out of a (possibly reasoning) generation.

    Order: (1) if the trace closed, everything after the last `</think>` is the
    answer region; otherwise strip any complete trace and drop an *unclosed*
    trailing `<think>` (thinking budget exhausted before an answer). (2) Prefer
    the last explicit `Answer:` marker. (3) Fall back to the last non-empty line.
    """
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    else:
        text = _THINK_RE.sub(" ", text)
        if "<think>" in text:
            text = text.rsplit("<think>", 1)[-1]
    text = text.strip()
    markers = list(_ANSWER_RE.finditer(text))
    if markers:
        return markers[-1].group(1).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else text
