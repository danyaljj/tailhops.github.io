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
