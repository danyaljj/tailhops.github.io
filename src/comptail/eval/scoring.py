"""Answer matching: alias-aware, normalized containment of the gold answer in the model's
generation.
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


# Trace delimiters are model-specific (Qwen3 `<think>`, Gemma `<|channel>thought`) and
# any closer is accepted regardless of which opener appeared, since the decoder may strip one side.
_THINK_OPENERS = ("<think>", "<|channel>thought")
_THINK_CLOSERS = ("</think>", "<channel|>")
_ANSWER_RE = re.compile(r"(?:^|\n)\s*answer\s*[:\-]\s*(.+)", re.IGNORECASE)


def count_thinking_tokens(tokens: Sequence[str]) -> tuple[int, bool]:
    """(tokens spent inside the reasoning trace, whether it closed), counting token *positions*
    since the budget is a token count.
    """
    acc = ""
    for i, tok in enumerate(tokens):
        acc += tok
        if any(closer in acc for closer in _THINK_CLOSERS):
            return i + 1, True
    return len(tokens), False


def has_closed_trace(text: str) -> bool:
    """True if a reasoning trace closed, distinguishing "finished within budget" from a budget-
    exhausted trace.
    """
    return any(closer in text for closer in _THINK_CLOSERS)


def _strip_thinking(text: str) -> str:
    """Remove the reasoning trace, keeping everything after the last closer or dropping an unclosed
    opener.
    """
    ends = [text.rfind(c) + len(c) for c in _THINK_CLOSERS if c in text]
    if ends:
        return text[max(ends):]
    for opener in _THINK_OPENERS:
        if opener in text:
            text = text.rsplit(opener, 1)[-1]
    return text


def extract_final_answer(text: str) -> str:
    """Pull the final answer from a generation: strip the trace, prefer the last `Answer:` marker,
    else
    the last non-empty line.
    """
    text = _strip_thinking(text).strip()
    markers = list(_ANSWER_RE.finditer(text))
    if markers:
        return markers[-1].group(1).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else text
