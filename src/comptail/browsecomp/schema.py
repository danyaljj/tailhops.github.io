"""The single-question analogues of `TwoHopItem` / `ItemResult`, since BrowseComp has no bridge and
no sub-questions (see CLAUDE.md).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BrowseCompItem:
    item_id: str
    dataset: str
    question: str
    answer: str
    # Provenance of the row's decryption key, never read at eval time.
    canary: str = ""


@dataclass
class BrowseCompResult:
    item_id: str
    dataset: str
    condition: str              # Condition.DIRECT.value | Condition.RETRIEVAL.value
    correct_match: bool         # the offline, deterministic primary scorer
    extracted: str
    confidence: float | None = None    # the model's stated Confidence %, for calibration
    # Open-book only: did any search return the gold, i.e. could the answer be read off?
    gold_in_snippets: bool = False
    n_searches: int = 0
    # provenance for multi-model / multi-effort sweeps
    model: str = ""
    effort: str | None = None
    # Filled only by the judge pass; None means "not judged", deliberately not False.
    correct_judge: bool | None = None
    judge_model: str = ""
