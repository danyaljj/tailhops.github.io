"""Detect silently degraded web search, before a GPU is committed and while a sweep runs."""

from __future__ import annotations

import collections
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from comptail.agent.provider import SearchResult

# Replayed over the 2026-11-04 break, a 100-call window never fell below 0.67 before it and crossed
# this floor within four minutes after it (see CLAUDE.md).
RELEVANCE_WINDOW = 100
RELEVANCE_FLOOR = 0.55
# A fast window opens after the break it detects (three minutes late on that replay), so back off.
ONSET_MARGIN_S = 1800.0
# An engine is judged against its own first window, because each answers a different query mix.
ENGINE_RELEVANCE_KEEP = 0.6
ENGINE_ANSWER_KEEP = 0.4
MIN_BASELINE_ANSWERED = 0.2
MIN_RELEVANCE_SAMPLES = 30
# These two match article titles only, so neither can stand in for a working web search.
TITLE_ONLY_ENGINES = frozenset({"wikipedia", "grokipedia"})
CANARY_PASS_SHARE = 0.75
# Yahoo returned nothing on about half of first tries from this host, so one miss proves little.
CANARY_ATTEMPTS = 4
CANARY_DEAD_AFTER = 3
_STOP = frozenset(
    "what which where when who whom whose that this with from into than then their there were was "
    "have has had does did the and for are official name date year born birth place founded"
    .split()
)
_WORD_RE = re.compile(r"[^\W\d_]{4,}")

# Each leads with a generic word, so an engine matching only the first word misses the answer.
CANARIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("spouse of John II of Aragon", ("juana", "blanche")),
    ("doctoral advisor of Niels Bohr", ("christiansen",)),
    ("author of the novel Middlemarch", ("george eliot",)),
    ("birthplace of Marie Curie", ("warsaw",)),
    ("director of the film Seven Samurai", ("kurosawa",)),
    ("capital of Burkina Faso", ("ouagadougou",)),
    ("founder of the company Tesla Motors", ("eberhard", "tarpenning")),
    ("mother of Queen Elizabeth I", ("boleyn",)),
)


def relevance(query: str, results: Sequence[SearchResult]) -> float | None:
    """The share of a query's content words found in its results, None if it cannot be read."""
    words = {w for w in _WORD_RE.findall(query.lower()) if w not in _STOP}
    if not words or not results:
        return None
    text = " ".join(f"{r.title} {r.snippet}" for r in results).lower()
    return sum(w in text for w in words) / len(words)


@dataclass(frozen=True)
class Verdict:
    """Why search was judged degraded, and the earliest moment its results stop being trusted."""

    reason: str
    onset_unix: float
    detail: str


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


class _EngineWindow:
    """One engine's recent calls, against the first full window it ever produced."""

    def __init__(self, size: int) -> None:
        self.calls: collections.deque = collections.deque(maxlen=size)
        self.seen = 0
        self.base_answered: float | None = None
        self.base_relevance: float | None = None

    def relevances(self) -> list[float]:
        return [rel for _, _, rel in self.calls if rel is not None]

    def answered(self) -> float:
        return _mean([ok for _, ok, _ in self.calls])

    def add(self, now: float, answered: bool, rel: float | None) -> None:
        self.calls.append((now, answered, rel))
        self.seen += 1
        if self.seen == self.calls.maxlen:
            self.base_answered = self.answered()
            rels = self.relevances()
            self.base_relevance = _mean(rels) if len(rels) >= MIN_RELEVANCE_SAMPLES else None

    def fault(self) -> str | None:
        """A description of how far this engine fell, once its window is wholly post-baseline."""
        if self.base_answered is None or self.seen < 2 * (self.calls.maxlen or 0):
            return None
        now = self.answered()
        if (
            self.base_answered >= MIN_BASELINE_ANSWERED
            and now < ENGINE_ANSWER_KEEP * self.base_answered
        ):
            return f"answered {now:.2f} against a baseline of {self.base_answered:.2f}"
        rels = self.relevances()
        if self.base_relevance is not None and len(rels) >= MIN_RELEVANCE_SAMPLES:
            mean = _mean(rels)
            if mean < ENGINE_RELEVANCE_KEEP * self.base_relevance:
                return f"relevance {mean:.2f} against a baseline of {self.base_relevance:.2f}"
        return None


class SearchHealth:
    """Rolling relevance of live searches, overall and per engine, latching the first verdict."""

    def __init__(
        self,
        *,
        window: int = RELEVANCE_WINDOW,
        floor: float = RELEVANCE_FLOOR,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.window = window
        self.floor = floor
        self.clock = clock
        self.overall: collections.deque = collections.deque(maxlen=window)
        self.engines: dict[str, _EngineWindow] = {}
        self.verdict: Verdict | None = None
        self._lock = threading.Lock()

    def observe(
        self,
        query: str,
        results: Sequence[SearchResult],
        engines: Mapping[str, Sequence[SearchResult] | None],
    ) -> None:
        """Record one live attempt, passing each engine's own results or None if it failed."""
        now = self.clock()
        with self._lock:
            rel = relevance(query, results)
            if rel is not None:
                self.overall.append((now, rel))
            for name, hits in engines.items():
                window = self.engines.setdefault(name, _EngineWindow(self.window))
                window.add(now, bool(hits), relevance(query, hits or ()))
            if self.verdict is None:
                self.verdict = self._judge()

    def _judge(self) -> Verdict | None:
        if len(self.overall) == self.window:
            mean = _mean([rel for _, rel in self.overall])
            if mean < self.floor:
                return Verdict(
                    "low_relevance", self.overall[0][0] - ONSET_MARGIN_S,
                    f"mean relevance {mean:.2f} over {self.window} live searches",
                )
        for name, window in self.engines.items():
            fault = window.fault()
            if fault:
                onset = window.calls[0][0] - ONSET_MARGIN_S
                return Verdict("engine_degraded", onset, f"{name}: {fault}")
        return None

    def snapshot(self) -> dict[str, Any]:
        """The current readings, for a progress file a person or a script can check."""
        with self._lock:
            return {
                "relevance": _mean([r for _, r in self.overall]) if self.overall else None,
                "window_filled": len(self.overall),
                "engines": {
                    name: {
                        "calls": w.seen, "answered": w.answered(),
                        "relevance": _mean(w.relevances()) if w.relevances() else None,
                        "baseline_answered": w.base_answered,
                        "baseline_relevance": w.base_relevance,
                    }
                    for name, w in self.engines.items()
                },
                "verdict": asdict(self.verdict) if self.verdict else None,
            }


@dataclass(frozen=True)
class CanaryReport:
    """One engine's result on the known-answer queries."""

    engine: str
    asked: int
    answered: int
    passed: int

    @property
    def healthy(self) -> bool:
        """Answers at least half of what it was asked, and answers those correctly."""
        return (
            self.asked > 0
            and self.answered * 2 >= self.asked
            and self.passed >= CANARY_PASS_SHARE * self.answered
        )


def run_canaries(
    engine: str,
    attempt: Callable[[str], Sequence[SearchResult]],
    *,
    pause_s: float = 1.0,
) -> CanaryReport:
    """Ask one engine every canary, giving up early on an engine that refuses the first few."""
    asked = answered = passed = 0
    for query, expected in CANARIES:
        if asked >= CANARY_DEAD_AFTER and not answered:
            break
        asked += 1
        hits: Sequence[SearchResult] = ()
        for _ in range(CANARY_ATTEMPTS):
            try:
                hits = attempt(query)
            except Exception:  # noqa: BLE001 — a refusal in any form is what is being measured
                hits = ()
            time.sleep(pause_s)
            if hits:
                break
        if hits:
            answered += 1
            text = " ".join(f"{r.title} {r.snippet}" for r in hits).lower()
            passed += any(word in text for word in expected)
    return CanaryReport(engine, asked, answered, passed)


def gate(reports: Sequence[CanaryReport]) -> str | None:
    """Why a sweep must not start on these readings, or None if a general web engine works."""
    general = [r for r in reports if r.engine not in TITLE_ONLY_ENGINES]
    if any(r.healthy for r in general):
        return None
    table = ", ".join(f"{r.engine} {r.passed}/{r.answered}/{r.asked}" for r in reports)
    return f"no general web engine passed the canaries (passed/answered/asked: {table})"
