"""BrowseComp answer + confidence extraction, since `extract_final_answer` cannot read the official
format (see CLAUDE.md); matching itself stays the shared `is_correct`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from comptail.eval.scoring import _strip_thinking, extract_final_answer, is_correct

# `exact` is optional so a model that writes a bare "Answer:" line is still read the repo's way.
_EXACT_RE = re.compile(r"(?:^|\n)\s*(?:exact\s+)?answer\s*[:\-]\s*(.+)", re.IGNORECASE)
_CONFIDENCE_RE = re.compile(
    r"(?:^|\n)\s*confidence\s*[:\-]\s*([0-9]*\.?[0-9]+)\s*%?", re.IGNORECASE
)
# Dropped before the fallback, so the last non-empty line is never the confidence line.
_CONFIDENCE_LINE_RE = re.compile(r"(?:^|\n)[^\n]*\bconfidence\b[^\n]*", re.IGNORECASE)


@dataclass(frozen=True)
class Extracted:
    """What was scored, plus the model's stated confidence when it gave one."""

    answer: str
    confidence: float | None


def extract_answer(text: str) -> Extracted:
    """Take the last `Exact Answer:` line, else the repo extractor with confidence lines removed."""
    # Stripped first so a format rehearsed inside the trace never outranks the real answer.
    body = _strip_thinking(text).strip()
    confidence = _extract_confidence(body)
    markers = list(_EXACT_RE.finditer(body))
    if markers:
        return Extracted(markers[-1].group(1).strip(), confidence)
    return Extracted(extract_final_answer(_CONFIDENCE_LINE_RE.sub("", body)), confidence)


def score(text: str, gold: str) -> tuple[bool, Extracted]:
    """Extract then match, so both conditions use the identical offline scorer."""
    extracted = extract_answer(text)
    return is_correct(extracted.answer, (gold,)), extracted


def _extract_confidence(text: str) -> float | None:
    matches = list(_CONFIDENCE_RE.finditer(text))
    return float(matches[-1].group(1)) if matches else None
