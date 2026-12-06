"""The degradation check: it must catch a silent collapse and not fire on ordinary variation."""

from __future__ import annotations

from comptail.agent.health import (
    CANARIES,
    CANARY_ATTEMPTS,
    CANARY_DEAD_AFTER,
    ONSET_MARGIN_S,
    CanaryReport,
    SearchHealth,
    gate,
    relevance,
    run_canaries,
)
from comptail.agent.provider import SearchResult

QUERY = "spouse aragon king"
GOOD = [SearchResult("King of Aragon", "his spouse", "u")]
JUNK = [SearchResult("Microsoft", "home page", "u")]


def _monitor(window=10):
    clock = iter(range(100_000))
    return SearchHealth(window=window, clock=lambda: float(next(clock)))


def test_relevance_reads_content_words_and_declines_when_it_cannot():
    assert relevance(QUERY, GOOD) == 1.0
    assert relevance(QUERY, JUNK) == 0.0
    assert relevance(QUERY, []) is None
    assert relevance("who is the", GOOD) is None


def test_healthy_search_never_trips():
    health = _monitor()
    for _ in range(100):
        health.observe(QUERY, GOOD, {"yahoo": GOOD})
    assert health.verdict is None


def test_junk_results_with_no_error_trip_and_date_the_onset_before_the_window():
    health = _monitor()
    for _ in range(50):
        health.observe(QUERY, GOOD, {})
    for _ in range(10):
        health.observe(QUERY, JUNK, {})
    assert health.verdict.reason == "low_relevance"
    assert health.verdict.onset_unix == 45 - ONSET_MARGIN_S


def test_one_engine_collapsing_is_not_masked_by_another_still_working():
    health = _monitor(window=40)
    for _ in range(80):
        health.observe(QUERY, GOOD, {"yahoo": GOOD, "wikipedia": GOOD})
    for _ in range(40):
        health.observe(QUERY, GOOD, {"yahoo": JUNK, "wikipedia": GOOD})
    assert health.verdict.reason == "engine_degraded"
    assert health.verdict.detail.startswith("yahoo")


def test_an_engine_going_silent_trips():
    health = _monitor(window=40)
    for _ in range(80):
        health.observe(QUERY, GOOD, {"yahoo": GOOD})
    for _ in range(40):
        health.observe(QUERY, GOOD, {"yahoo": None})
    assert "answered" in health.verdict.detail


def test_an_engine_dead_from_the_start_is_not_a_degradation():
    health = _monitor(window=40)
    for _ in range(200):
        health.observe(QUERY, GOOD, {"brave": None, "yahoo": GOOD})
    assert health.verdict is None


def _answering(query):
    gold = dict(CANARIES)[query][0]
    return [SearchResult(gold, "", "u")]


def test_canaries_pass_an_engine_that_answers():
    report = run_canaries("yahoo", _answering, pause_s=0)
    assert report.healthy and report.passed == len(CANARIES)


def test_canaries_fail_an_engine_returning_first_word_junk():
    report = run_canaries("yahoo", lambda q: JUNK, pause_s=0)
    assert report.answered == len(CANARIES) and not report.healthy


def test_canaries_stop_early_on_a_refusing_engine():
    calls = []

    def refuse(query):
        calls.append(query)
        raise RuntimeError("403")

    report = run_canaries("brave", refuse, pause_s=0)
    assert report.asked == CANARY_DEAD_AFTER < len(CANARIES) and not report.healthy
    assert len(calls) == CANARY_DEAD_AFTER * CANARY_ATTEMPTS


def test_gate_needs_a_general_engine_and_wikipedia_cannot_stand_in():
    wiki = CanaryReport("wikipedia", 8, 8, 8)
    dead = CanaryReport("brave", 3, 0, 0)
    assert "no general web engine" in gate([wiki, dead])
    assert gate([wiki, dead, CanaryReport("yahoo", 8, 6, 6)]) is None
