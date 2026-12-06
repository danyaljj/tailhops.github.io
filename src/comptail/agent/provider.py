"""Cache-first web search behind a `SearchProvider` protocol, through ddgs or the Serpent API."""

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
    """One search hit: the three fields the model is shown and the engine that served it."""

    title: str
    snippet: str
    link: str
    engine: str = ""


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
        self.trace: dict = {}   # what each engine returned on the attempt that failed


@runtime_checkable
class SearchProvider(Protocol):
    # Declared because every runner records these three in its `run_meta.json` sidecar.
    name: str
    n_live_calls: int
    n_cache_hits: int

    def search(self, query: str, *, top_k: int = SEARCH_TOP_K) -> list[SearchResult]: ...


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())


class _TracedEngine:
    """A ddgs engine that records what it returned, since ddgs discards which engine served what."""

    def __init__(self, inner, trace: dict) -> None:
        self._inner = inner
        self._trace = trace
        self.name = inner.name
        self.provider = inner.provider
        self.priority = inner.priority

    def search(self, *args, **kwargs):
        self._trace[self.name] = None
        hits = self._inner.search(*args, **kwargs)
        self._trace[self.name] = hits or []
        return hits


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
        # Set by a sweep to watch every live attempt; any object with `observe` will do.
        self.health = None
        # Imported inside __init__ so this module stays importable if the dep is missing.
        from ddgs import DDGS
        from ddgs.exceptions import DDGSException

        self._ddgs_cls = DDGS
        self._ddgs_error = DDGSException

    @property
    def engine_key(self) -> str:
        return f"{self.region}|{self.backend}"

    def _search_once(self, query: str, top_k: int) -> list[SearchResult]:
        results, trace = [], {}
        try:
            results, trace = self._query(query, top_k, self.backend)
        except _Retryable as exc:
            trace = exc.trace
            raise
        finally:
            if self.health is not None:
                self.health.observe(query, results, self._per_engine(trace))
        return results

    def probe_engine(self, engine: str, query: str, top_k: int = 5) -> list[SearchResult]:
        """One uncached, unretried attempt on a single engine, for the canary preflight."""
        try:
            return self._query(query, top_k, engine)[0]
        except _Retryable:
            return []

    @staticmethod
    def _per_engine(trace: dict) -> dict[str, list[SearchResult] | None]:
        """Each engine's raw hits as results, keeping None for an engine that raised."""
        return {
            name: None if hits is None else [
                SearchResult(_clean(h.title), _clean(h.body), (h.href or "").strip(), name)
                for h in hits
            ]
            for name, hits in trace.items()
        }

    def _query(self, query: str, top_k: int, backend: str) -> tuple[list[SearchResult], dict]:
        """One ddgs call, returning its ranked results and what each engine contributed."""
        client = self._ddgs_cls(timeout=int(self.timeout_s))
        trace: dict = {}
        if hasattr(client, "_get_engines"):
            original = client._get_engines
            client._get_engines = lambda category, chosen: [
                _TracedEngine(e, trace) for e in original(category, chosen)
            ]
        try:
            hits = client.text(query, region=self.region, backend=backend, max_results=top_k)
        # Rate-limit and timeout both subclass DDGSException, so this is the retryable boundary.
        except self._ddgs_error as exc:
            retry = _Retryable(f"{type(exc).__name__}: {exc}")
            retry.trace = trace
            raise retry from exc
        served = {
            (h.href or "").strip(): name
            for name, found in trace.items() for h in found or []
        }
        results = [
            SearchResult(
                title=_clean(h.get("title")),
                snippet=_clean(h.get("body")),
                link=(h.get("href") or "").strip(),
                engine=served.get((h.get("href") or "").strip(), ""),
            )
            for h in hits
        ][:top_k]
        return results, trace


class SerpentProvider(_CachedSearchProvider):
    """Serpent API's organic-only Quick Search (no AI overview), keyed by `API_SERPENT_KEY`."""

    name = "serpent"
    max_results = 10
    URL = "https://apiserpent.com/api/search/quick"
    QUOTA_WORDS = ("insufficient", "credits", "quota", "balance")
    # A rate limit or maintenance window is waited out, since a failed search feeds the model an
    # empty result set and a rate limit is not a property of the query.
    PATIENT_STATUSES = (429, 503)
    MAX_PATIENCE_S = 6 * 3600.0

    def __init__(
        self, *, api_key: str | None = None, engine: str = "google", country: str = "us",
        **kwargs,
    ) -> None:
        import os

        super().__init__(**kwargs)
        self.api_key = api_key or os.environ.get("API_SERPENT_KEY", "")
        if not self.api_key:
            raise SearchError("API_SERPENT_KEY is not set")
        self.engine, self.country = engine, country
        self.backend = "serpent"
        self.health = None
        self.exhausted = False

    @property
    def engine_key(self) -> str:
        return f"serpent|quick|{self.engine}|{self.country}"

    def _search_once(self, query: str, top_k: int) -> list[SearchResult]:
        results: list[SearchResult] = []
        try:
            results = self._patient_query(query, top_k)
        finally:
            if self.health is not None:
                self.health.observe(query, results, {"serpent": results})
        return results

    def _patient_query(self, query: str, top_k: int) -> list[SearchResult]:
        """Retry a rate limit or outage for up to `MAX_PATIENCE_S`, outside the call cap."""
        waited, delay = 0.0, 30.0
        while True:
            try:
                return self._query(query, top_k)
            except _Retryable as exc:
                if exc.status not in self.PATIENT_STATUSES or waited >= self.MAX_PATIENCE_S:
                    raise
                pause = exc.delay if exc.delay is not None else delay
                logger.warning("serpent %s, waiting %.0f s: %s", exc.status, pause, exc)
                time.sleep(pause)
                waited += pause
                delay = min(delay * 2, 600.0)

    def probe_engine(self, engine: str, query: str, top_k: int = 5) -> list[SearchResult]:
        """One uncached, unretried attempt, for the canary preflight."""
        try:
            return self._query(query, top_k)
        except _Retryable:
            return []

    @staticmethod
    def organic(payload: dict) -> list[dict]:
        """The organic rows, wherever this endpoint nests them."""
        results = payload.get("results")
        if isinstance(results, dict):
            return results.get("organic") or []
        if isinstance(results, list):
            return results
        return payload.get("organic") or []

    def _query(self, query: str, top_k: int) -> list[SearchResult]:
        """One API call, raising `_Retryable` on a fault and `SearchQuotaError` once spent."""
        import json
        import urllib.error
        import urllib.parse
        import urllib.request

        # The endpoint's minimum page is 10 results; a flat charge per call whatever the count.
        params = urllib.parse.urlencode({
            "q": query, "num": 10, "engine": self.engine, "country": self.country,
        })
        request = urllib.request.Request(f"{self.URL}?{params}", headers={
            "X-API-Key": self.api_key, "Accept": "application/json",
        })
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            text = exc.read().decode(errors="replace")[:300]
            self._raise_for(exc.code, text, exc.headers.get("Retry-After"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise _Retryable(f"{type(exc).__name__}: {exc}") from exc
        if payload.get("success") is False or (payload.get("error") and not payload.get("results")):
            self._raise_for(200, str(payload.get("error") or payload)[:300])
        return [
            SearchResult(_clean(r.get("title")), _clean(r.get("snippet") or r.get("description")),
                         (r.get("url") or r.get("link") or "").strip(), f"serpent:{self.engine}")
            for r in self.organic(payload)
        ][:top_k]

    def _raise_for(self, status: int, text: str, retry_after: str | None = None) -> None:
        """Map an API error onto quota exhaustion, a retryable fault or a hard failure."""
        if status == 402 or (
            status not in self.PATIENT_STATUSES
            and any(word in text.lower() for word in self.QUOTA_WORDS)
        ):
            self.exhausted = True
            raise SearchQuotaError(f"serpent allowance spent ({status}): {text}")
        if status >= 500 or status in self.PATIENT_STATUSES:
            delay = float(retry_after) if retry_after and retry_after.isdigit() else None
            raise _Retryable(f"serpent {status}: {text}", delay=delay, status=status)
        raise SearchError(f"serpent {status}: {text}", status)


def load_provider(name: str = "ddgs", **kwargs) -> SearchProvider:
    """The search provider named `name`, "ddgs" or "serpent"."""
    providers = {"ddgs": DDGSProvider, "serpent": SerpentProvider}
    if name not in providers:
        raise ValueError(f"unknown provider {name!r}; choose from {sorted(providers)}")
    return providers[name](**kwargs)
