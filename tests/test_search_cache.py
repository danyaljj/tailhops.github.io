"""The search cache: keys cover every response-changing parameter, and a hit costs no live call."""

from __future__ import annotations

import time

import pytest
from ddgs.exceptions import RatelimitException, TimeoutException

from comptail.agent.cache import SearchCache
from comptail.agent.provider import (
    DDGSProvider,
    SearchError,
    SearchQuotaError,
    SearchResult,
    load_provider,
)

_HITS = [
    {"title": "Charles Harpur", "body": "Born:  January 23,\n1813", "href": "http://a"},
    {"title": "Second", "body": "more", "href": "http://b"},
]


class _FakeDDGS:
    """Stands in for a `DDGS` client, returning canned hits or raising a canned error."""

    def __init__(self, outcome=_HITS):
        self._outcome = outcome
        self.calls: list[str] = []

    def text(self, query, **kwargs):
        self.calls.append(query)
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


@pytest.fixture
def cache(tmp_path):
    c = SearchCache(tmp_path / "search.sqlite")
    yield c
    c.close()


def _provider(cache, monkeypatch, outcome=_HITS):
    """A DDGS provider wired to a fake client, with throttling and backoff sleeps removed."""
    provider = DDGSProvider(cache=cache, min_interval_s=0.0)
    client = _FakeDDGS(outcome)
    monkeypatch.setattr(provider, "_ddgs_cls", lambda **kw: client)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    return provider, client


def test_round_trips_a_value(cache):
    key = SearchCache.make_key("ddgs", "wt-wt|auto", 5, "ada lovelace")
    assert cache.get(key) is None
    cache.put(key, [{"title": "t", "snippet": "s", "link": "l"}])
    assert cache.get(key) == [{"title": "t", "snippet": "s", "link": "l"}]


def test_key_separates_top_k_and_engine_and_query():
    base = SearchCache.make_key("ddgs", "wt-wt|auto", 5, "q")
    assert base != SearchCache.make_key("ddgs", "wt-wt|auto", 10, "q")
    assert base != SearchCache.make_key("ddgs", "us-en|auto", 5, "q")
    assert base != SearchCache.make_key("ddgs", "wt-wt|auto", 5, "other")


def test_second_identical_search_makes_no_live_call(cache, monkeypatch):
    provider, client = _provider(cache, monkeypatch)
    first = provider.search("charles harpur")
    assert provider.search("charles harpur") == first
    assert client.calls == ["charles harpur"]
    assert provider.n_cache_hits == 1
    assert provider.n_live_calls == 1


def test_an_empty_query_never_reaches_the_provider(cache, monkeypatch):
    provider, client = _provider(cache, monkeypatch)
    assert provider.search("   ") == []
    assert client.calls == []


def test_the_daily_cap_stops_a_runaway_loop(cache):
    provider = DDGSProvider(cache=cache, min_interval_s=0.0, daily_cap=0)
    with pytest.raises(SearchQuotaError):
        provider.search("anything")


def test_the_body_field_is_mapped_to_snippet_and_whitespace_collapsed(cache, monkeypatch):
    provider, _ = _provider(cache, monkeypatch)
    assert provider.search("charles harpur", top_k=1) == [
        SearchResult(title="Charles Harpur", snippet="Born: January 23, 1813", link="http://a")
    ]


def test_rate_limits_are_retried_then_surface_as_a_search_error(cache, monkeypatch):
    provider, _ = _provider(cache, monkeypatch, RatelimitException("slow down"))
    with pytest.raises(SearchError, match="RatelimitException"):
        provider.search("charles harpur")
    # Every attempt is charged against the cap, so a retry storm cannot run unbounded.
    assert provider.n_live_calls == 6


def test_a_transient_failure_recovers_on_retry(cache, monkeypatch):
    attempts = []

    class _Flaky:
        def text(self, query, **kwargs):
            attempts.append(query)
            if len(attempts) == 1:
                raise TimeoutException("timed out")
            return _HITS

    provider = DDGSProvider(cache=cache, min_interval_s=0.0)
    monkeypatch.setattr(provider, "_ddgs_cls", lambda **kw: _Flaky())
    monkeypatch.setattr("time.sleep", lambda _s: None)
    assert len(provider.search("charles harpur", top_k=2)) == 2
    assert len(attempts) == 2


def test_a_programming_error_is_not_retried(cache, monkeypatch):
    # Only DDGSException subclasses are retryable; anything else must surface immediately.
    provider, _ = _provider(cache, monkeypatch, TypeError("bad argument"))
    with pytest.raises(TypeError):
        provider.search("charles harpur")
    assert provider.n_live_calls == 1


def test_cache_key_separates_region_and_backend():
    a = DDGSProvider(region="wt-wt", backend="auto")
    b = DDGSProvider(region="us-en", backend="auto")
    c = DDGSProvider(region="wt-wt", backend="duckduckgo")
    assert a.engine_key != b.engine_key
    assert a.engine_key != c.engine_key


def test_live_probe_bypasses_the_cache(cache, monkeypatch):
    # The preflight check depends on this: a cached hit would pass on an air-gapped node
    # and the run would then "retrieve" nothing at all.
    provider, client = _provider(cache, monkeypatch)
    provider.search("ada lovelace")
    provider.live_probe("ada lovelace")
    assert client.calls == ["ada lovelace", "ada lovelace"]
    assert provider.n_cache_hits == 0


def test_live_probe_surfaces_a_dead_network(cache, monkeypatch):
    provider, _ = _provider(cache, monkeypatch, RatelimitException("no route to host"))
    with pytest.raises(SearchError):
        provider.live_probe("ada lovelace")


def test_the_throttle_spaces_calls_without_serializing_the_pool(cache, monkeypatch):
    # Sleeping while holding the lock made --search-concurrency useless and crawled a real
    # sweep at ~0.5 q/s; the interval must space calls, not serialize them.
    from concurrent.futures import ThreadPoolExecutor

    provider = DDGSProvider(cache=cache, min_interval_s=0.05)
    monkeypatch.setattr(provider, "_ddgs_cls", lambda **kw: _FakeDDGS())
    slots = []
    real_throttle = provider._throttle

    def _record():
        real_throttle()
        slots.append(time.monotonic())

    monkeypatch.setattr(provider, "_throttle", _record)
    t0 = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda i: provider.search(f"q{i}"), range(8)))
    elapsed = time.monotonic() - t0
    # 8 calls at a 0.05s interval is ~0.35s of pacing; serializing under the lock made
    # the whole pool wait on each other and took far longer.
    assert elapsed < 1.5
    assert len(slots) == 8


def test_the_default_backend_pool_is_explicit_and_general_engines_come_first():
    # wikipedia and grokipedia are allowed in the pool, but an explicit list is tried IN ORDER
    # (ddgs `_get_engines` shuffles only the "auto" branch), so keeping them last is what makes
    # them a fallthrough rather than the front-loading "auto" would impose — see CLAUDE.md.
    pool = [b.strip() for b in DDGSProvider().backend.split(",")]
    assert "auto" not in pool and "all" not in pool
    coupled = {"wikipedia", "grokipedia"}
    assert coupled <= set(pool)
    assert min(pool.index(b) for b in coupled) > max(
        i for i, b in enumerate(pool) if b not in coupled)


def test_provider_factory_selects_by_name():
    assert isinstance(load_provider(), DDGSProvider)
    with pytest.raises(ValueError, match="unknown provider"):
        load_provider("bing")


def test_cache_survives_concurrent_threads(tmp_path):
    import threading

    cache = SearchCache(tmp_path / "s.sqlite")
    errors: list[Exception] = []

    def work(n: int) -> None:
        try:
            for i in range(50):
                cache.put(f"k{n}-{i}", [i])
                assert cache.get(f"k{n}-{i}") == [i]
        except Exception as exc:  # noqa: BLE001 — the test reports any failure below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def test_purge_removes_only_that_engine_from_that_moment(cache):
    old = SearchCache.make_key("ddgs", "us-en|a", 5, "old")
    new = SearchCache.make_key("ddgs", "us-en|a", 5, "new")
    other = SearchCache.make_key("ddgs", "us-en|b", 5, "new")
    cache.put(old, [])
    time.sleep(0.01)
    since = time.time()
    time.sleep(0.01)
    cache.put(new, [])
    cache.put(other, [])
    assert cache.purge_since("ddgs", "us-en|a", since) == 1
    assert cache.get(old) == [] and cache.get(new) is None and cache.get(other) == []


class _Hit:
    def __init__(self, href):
        self.title, self.body, self.href = "t", "b", href


class _Engine:
    name, provider, priority = "yahoo", "bing", 1

    def search(self, *args, **kwargs):
        return [_Hit("http://a")]


class _TracedFake(_FakeDDGS):
    def _get_engines(self, category, backend):
        return [_Engine()]

    def text(self, query, **kwargs):
        for engine in self._get_engines("text", kwargs["backend"]):
            engine.search(query)
        return super().text(query, **kwargs)


class _Recorder:
    def __init__(self):
        self.seen = []

    def observe(self, query, results, engines):
        self.seen.append((query, results, engines))


def test_a_live_search_reports_each_engine_and_a_cached_one_reports_nothing(cache, monkeypatch):
    provider = DDGSProvider(cache=cache, min_interval_s=0.0)
    monkeypatch.setattr(provider, "_ddgs_cls", lambda **kw: _TracedFake())
    provider.health = _Recorder()
    first = provider.search("charles harpur")
    assert first[0].engine == "yahoo"
    assert provider.search("charles harpur") == first
    assert len(provider.health.seen) == 1
    assert list(provider.health.seen[0][2]) == ["yahoo"]
