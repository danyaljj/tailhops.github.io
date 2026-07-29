"""Cache-first web search behind a `SearchProvider` protocol, plus an offline fake so the default
test suite makes no network calls.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from comptail.agent.cache import SearchCache
from comptail.config import (
    DDGS_BACKEND,
    DDGS_REGION,
    SEARCH_DAILY_CAP,
    SEARCH_MIN_INTERVAL_S,
    SEARCH_TIMEOUT_S,
    SEARCH_TOP_K,
)

logger = logging.getLogger(__name__)

_MAX_RETRIES = 5


@dataclass(frozen=True)
class SearchResult:
    """One search hit, carrying only the fields the model is shown."""

    title: str
    snippet: str
    link: str


class SearchQuotaError(RuntimeError):
    """The per-process live-call cap was reached, so the run stopped rather than hammering on."""


class SearchError(RuntimeError):
    """The search provider kept failing after every retry was exhausted."""

    def __init__(self, message: str, status_code: int = 0) -> None:
        super().__init__(message)
        self.status_code = status_code


class _Retryable(Exception):
    """Raised by a provider to ask the fetch loop to back off and try again."""

    def __init__(self, message: str, *, delay: float | None = None, status: int = 0) -> None:
        super().__init__(message)
        self.delay = delay      # provider-suggested wait, else the loop's own backoff
        self.status = status


@runtime_checkable
class SearchProvider(Protocol):
    # Declared because every runner records these three in its `run_meta.json` sidecar.
    name: str
    n_live_calls: int
    n_cache_hits: int

    def search(self, query: str, *, top_k: int = SEARCH_TOP_K) -> list[SearchResult]: ...


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())


class _CachedSearchProvider:
    """Cache-first, rate-limited, retrying search; a subclass supplies `engine_key` and
    `_search_once`.
    """

    name = "base"
    # Only raw-snippet sources belong here: an LLM-synthesized answer would put a second model
    # between the model under test and the evidence (see CLAUDE.md).
    max_results = 20

    def __init__(
        self,
        *,
        cache: SearchCache | None = None,
        timeout_s: float = SEARCH_TIMEOUT_S,
        min_interval_s: float = SEARCH_MIN_INTERVAL_S,
        daily_cap: int = SEARCH_DAILY_CAP,
    ) -> None:
        self.cache = cache if cache is not None else SearchCache()
        self.timeout_s = timeout_s
        self.min_interval_s = min_interval_s
        self.daily_cap = daily_cap
        self.n_live_calls = 0
        self.n_cache_hits = 0
        # The loop searches from a thread pool, so guard the throttle and counters.
        self._lock = threading.Lock()
        self._last_request_t = 0.0

    @property
    def engine_key(self) -> str:
        """Everything about this provider's config that changes the response, for the cache key."""
        raise NotImplementedError

    def _search_once(self, query: str, top_k: int) -> list[SearchResult]:
        """One attempt, raising `_Retryable` for anything the fetch loop should back off from."""
        raise NotImplementedError

    def search(self, query: str, *, top_k: int = SEARCH_TOP_K) -> list[SearchResult]:
        """Top-k hits for `query`, served from cache when the same query was issued before."""
        query = query.strip()
        if not query:
            return []
        top_k = max(1, min(top_k, self.max_results))
        key = SearchCache.make_key(self.name, self.engine_key, top_k, query)
        cached = self.cache.get(key)
        if cached is not None:
            self.n_cache_hits += 1
            return [SearchResult(**r) for r in cached]
        results = self._fetch(query, top_k)
        self.cache.put(key, [r.__dict__ for r in results])
        return results

    def live_probe(self, query: str, *, top_k: int = 3) -> list[SearchResult]:
        """A deliberately cache-bypassing search, so a preflight check tests the network rather
        than reading back an answer a previous run already stored.
        """
        return self._fetch(query.strip(), top_k)

    def _throttle(self) -> None:
        """Pace requests by claiming the next slot under the lock and sleeping *outside* it, so the
        interval spaces calls out rather than serializing the whole thread pool onto one at a time.
        """
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._last_request_t + self.min_interval_s)
            self._last_request_t = slot
        wait = slot - now
        if wait > 0:
            time.sleep(wait)

    def _reserve_call(self) -> None:
        """Take one slot from the live-call cap, raising rather than letting a loop run away."""
        with self._lock:
            if self.n_live_calls >= self.daily_cap:
                raise SearchQuotaError(
                    f"reached the {self.daily_cap}-call live search cap; raise "
                    "COMPTAIL_SEARCH_DAILY_CAP if this run really needs more queries"
                )
            self.n_live_calls += 1

    def _fetch(self, query: str, top_k: int) -> list[SearchResult]:
        backoff = 1.0
        last = _Retryable("no attempt made")
        for attempt in range(_MAX_RETRIES + 1):
            self._reserve_call()
            self._throttle()
            try:
                return self._search_once(query, top_k)
            except _Retryable as exc:
                last = exc
                if attempt >= _MAX_RETRIES:
                    break
                time.sleep(min(exc.delay if exc.delay is not None else backoff, 30.0))
                backoff = min(backoff * 2, 30.0)
        raise SearchError(
            f"{self.name} search failed after {_MAX_RETRIES} retries: {last}", last.status
        )


class DDGSProvider(_CachedSearchProvider):
    """Library-backed metasearch (the `ddgs` package) needing no key, server, or container."""

    name = "ddgs"

    def __init__(
        self,
        *,
        region: str = DDGS_REGION,
        backend: str = DDGS_BACKEND,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.region = region
        self.backend = backend
        # Imported inside __init__ so this module stays importable if the dep is missing.
        from ddgs import DDGS
        from ddgs.exceptions import DDGSException

        self._ddgs_cls = DDGS
        self._ddgs_error = DDGSException

    @property
    def engine_key(self) -> str:
        return f"{self.region}|{self.backend}"

    def _search_once(self, query: str, top_k: int) -> list[SearchResult]:
        try:
            hits = self._ddgs_cls(timeout=int(self.timeout_s)).text(
                query, region=self.region, backend=self.backend, max_results=top_k
            )
        # Rate-limit and timeout both subclass DDGSException, so this is the retryable boundary.
        except self._ddgs_error as exc:
            raise _Retryable(f"{type(exc).__name__}: {exc}") from exc
        return [
            SearchResult(
                title=_clean(h.get("title")),
                snippet=_clean(h.get("body")),
                link=(h.get("href") or "").strip(),
            )
            for h in hits
        ][:top_k]


class FakeSearchProvider:
    """Canned-response provider that keeps the loop's tests offline."""

    name = "fake"

    def __init__(
        self,
        responses: dict[str, list[SearchResult]] | None = None,
        *,
        default: list[SearchResult] | None = None,
    ) -> None:
        self.responses = responses or {}
        self.default = default if default is not None else []
        self.queries: list[str] = []
        self.n_live_calls = 0
        self.n_cache_hits = 0

    def search(self, query: str, *, top_k: int = SEARCH_TOP_K) -> list[SearchResult]:
        self.queries.append(query)
        return self.responses.get(query.strip(), self.default)[:top_k]

    def live_probe(self, query: str, *, top_k: int = 3) -> list[SearchResult]:
        """No cache to bypass, so the probe is just a search."""
        return self.search(query, top_k=top_k)


def load_provider(name: str = "ddgs", **kwargs) -> SearchProvider:
    """Factory: `load_provider("ddgs" | "fake")`."""
    providers = {"ddgs": DDGSProvider, "fake": FakeSearchProvider}
    if name not in providers:
        raise ValueError(f"unknown provider {name!r}; choose from {sorted(providers)}")
    return providers[name](**kwargs)
