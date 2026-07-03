"""Hosted infini-gram API client, cache-first.

Wraps the two queries the study needs:

  * `count(term)`            -> corpus frequency f(entity)
  * `cooccurrence(x, y, w)`  -> windowed co-occurrence count for the association axis

Surface variants (aliases) are OR-expanded into a *single* CNF query so an
entity's frequency reflects all the ways it is written, and — crucially — the
co-occurrence joint expands over the *same* surface-form sets as the marginals,
so the association axis (PMI) stays coherent. Both cut request volume (one call
instead of one-per-alias), which matters against the hosted rate limit. Every
response is cached on disk, so a second run over the same items makes zero
network calls.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import requests

from comptail.config import (
    ALIAS_MAX,
    INFINIGRAM_API_URL,
    INFINIGRAM_INDEX,
    INFINIGRAM_MIN_INTERVAL_S,
    INFINIGRAM_TIMEOUT_S,
    INFINIGRAM_USER_AGENT,
)
from comptail.freq.cache import CountCache

# The hosted API throttles bursts with 403/429; a long build fires ~10^5 calls,
# so retry transient rejections with exponential backoff instead of crashing.
_RETRY_STATUSES = {403, 429, 500, 502, 503, 504}
_MAX_RETRIES = 6


class InfiniGramError(RuntimeError):
    """The infini-gram API rejected a request after exhausting all retries.

    Carries the final status code so callers can distinguish a persistent 403
    (User-Agent block or sustained rate limit) from a transient 5xx.
    """

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class InfiniGramClient:
    def __init__(
        self,
        index: str = INFINIGRAM_INDEX,
        api_url: str = INFINIGRAM_API_URL,
        cache: CountCache | None = None,
        timeout_s: float = INFINIGRAM_TIMEOUT_S,
        user_agent: str = INFINIGRAM_USER_AGENT,
        min_interval_s: float = INFINIGRAM_MIN_INTERVAL_S,
    ) -> None:
        self.index = index
        self.api_url = api_url.rstrip("/") + "/"
        self.cache = cache if cache is not None else CountCache()
        self.timeout_s = timeout_s
        self.min_interval_s = min_interval_s
        self._last_request_t = 0.0
        self._session = requests.Session()
        # A generic `python-requests` UA is 403-blocked by the API's front door;
        # identify ourselves so the request is served (see config note).
        self._session.headers.update({"User-Agent": user_agent})

    def _throttle(self) -> None:
        """Space out live requests to stay under the hosted sustained-rate cap.

        No-op when disabled or when the last request was long enough ago; only
        cache misses reach here, so cache-served reruns pay nothing.
        """
        if self.min_interval_s <= 0:
            return
        wait = self.min_interval_s - (time.monotonic() - self._last_request_t)
        if wait > 0:
            time.sleep(wait)
        self._last_request_t = time.monotonic()

    # --- low-level POST with caching -----------------------------------------
    def _post(self, kind: str, payload: dict) -> dict:
        key = CountCache.make_key(self.index, kind, payload)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        body = {"index": self.index, **payload}
        data = self._post_with_retry(body)
        # Don't cache query-level rejections (HTTP 200 + {"error": ...}): they
        # carry no count and would poison reruns / defeat the OR-query fallback.
        if "error" not in data:
            self.cache.put(key, data)
        return data

    def _post_with_retry(self, body: dict) -> dict:
        backoff = 1.0
        last_status = 0
        for attempt in range(_MAX_RETRIES + 1):
            self._throttle()
            resp = self._session.post(self.api_url, json=body, timeout=self.timeout_s)
            if resp.status_code not in _RETRY_STATUSES:
                resp.raise_for_status()
                return resp.json()
            last_status = resp.status_code
            if attempt < _MAX_RETRIES:
                retry_after = resp.headers.get("Retry-After")
                delay = float(retry_after) if retry_after else backoff
                time.sleep(min(delay, 30.0))
                backoff = min(backoff * 2, 30.0)
        # Retries exhausted on a retryable status. Don't swallow it as a generic
        # HTTPError — fail loudly with the actionable cause, since a *persistent*
        # 403 is almost never transient throttling.
        raise InfiniGramError(self._exhausted_message(last_status), last_status)

    @staticmethod
    def _exhausted_message(status: int) -> str:
        base = f"infini-gram API returned {status} after {_MAX_RETRIES} retries"
        if status == 403:
            return (
                f"{base}. A persistent 403 is usually a User-Agent block or a "
                "sustained rate limit — the hosted API has no key/account tier. "
                "Confirm config.INFINIGRAM_USER_AGENT is a descriptive contact "
                "string, reduce the request rate, or self-host the index for bulk "
                "builds."
            )
        return f"{base}."

    # --- query helpers -------------------------------------------------------
    @staticmethod
    def _extract_count(data: dict) -> int | None:
        """The count from a response, or None if the API rejected the query.

        Query-level errors arrive as HTTP 200 with an ``error`` field and no
        ``count`` (e.g. a malformed CNF or unknown index). None signals the
        caller to fall back to a simpler query shape.
        """
        if "error" in data or "count" not in data:
            return None
        return int(data["count"])

    @staticmethod
    def _clean_forms(forms: str | Sequence[str]) -> list[str]:
        """De-dup, drop empties, and cap surface forms for an OR-clause.

        Empty strings are dropped because an empty infini-gram query matches the
        whole corpus; the cap keeps CNF queries from exploding on high-alias
        entities (mirrors ``config.ALIAS_MAX``).
        """
        if isinstance(forms, str):
            forms = [forms]
        cleaned = [s for s in dict.fromkeys(forms) if s]
        return cleaned[:ALIAS_MAX]

    @staticmethod
    def _or_clause(forms: Sequence[str]) -> str:
        """Join forms into one CNF OR-clause.

        A single form is emitted bare: a solo/dangling ``OR`` is parsed by the
        API as the literal token 'OR', not an operator, so we only place ``OR``
        between two real terms.
        """
        return " OR ".join(forms)

    def _count_query(self, kind: str, query: str, extra: dict | None = None) -> int | None:
        payload = {"query_type": "count", "query": query, **(extra or {})}
        return self._extract_count(self._post(kind, payload))

    # --- public queries ------------------------------------------------------
    def count(self, term: str) -> int:
        """Corpus frequency of an exact term."""
        n = self._count_query("count", term)
        return n if n is not None else 0

    def count_surface_forms(self, surface_forms: str | Sequence[str]) -> int:
        """Frequency of an entity over all its surface variants, in one query.

        OR-expands the variants into a single CNF query: fewer calls (one instead
        of one-per-alias, which matters against the rate limit) and de-dups
        documents mentioning two variants. Falls back to summing per-form counts
        only if the API rejects the OR-query *shape* (a transport/rate failure
        propagates instead, since retrying per-form would only make it worse).
        """
        forms = self._clean_forms(surface_forms)
        if not forms:
            return 0
        if len(forms) == 1:
            return self.count(forms[0])
        n = self._count_query("count", self._or_clause(forms))
        if n is not None:
            return n
        return sum(self.count(f) for f in forms)

    def cooccurrence(
        self, x_forms: str | Sequence[str], y_forms: str | Sequence[str], window: int
    ) -> int:
        """Windowed co-occurrence of two entities, each OR-expanded over aliases.

        Emits the CNF ``(x1 OR x2 ...) AND (y1 OR y2 ...)`` so the joint expands
        over the *same* surface-form sets as the marginals in
        :meth:`count_surface_forms` — otherwise the association axis (PMI) mixes
        an alias-expanded marginal with a canonical-only joint and is biased low
        in the tail. Falls back to the canonical-name-only ``AND`` if the API
        rejects the expanded CNF shape.
        """
        x = self._clean_forms(x_forms)
        y = self._clean_forms(y_forms)
        if not x or not y:
            return 0
        extra = {"max_diff_tokens": window}
        query = f"{self._or_clause(x)} AND {self._or_clause(y)}"
        n = self._count_query("cooccurrence", query, extra)
        if n is not None:
            return n
        # Expanded CNF rejected: retry with canonical names only (first form each).
        n = self._count_query("cooccurrence", f"{x[0]} AND {y[0]}", extra)
        return n if n is not None else 0
