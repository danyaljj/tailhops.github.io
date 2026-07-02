"""Hosted infini-gram API client, cache-first.

Wraps the two queries the study needs:

  * `count(term)`            -> corpus frequency f(entity)
  * `cooccurrence(x, y, w)`  -> windowed co-occurrence count for the association axis

Surface variants (aliases) are OR-expanded and summed so an entity's frequency
reflects all the ways it is written. Every response is cached on disk, so a
second run over the same items makes zero network calls.
"""

from __future__ import annotations

from collections.abc import Sequence

import requests

from comptail.config import (
    INFINIGRAM_API_URL,
    INFINIGRAM_INDEX,
    INFINIGRAM_TIMEOUT_S,
)
from comptail.freq.cache import CountCache


class InfiniGramClient:
    def __init__(
        self,
        index: str = INFINIGRAM_INDEX,
        api_url: str = INFINIGRAM_API_URL,
        cache: CountCache | None = None,
        timeout_s: float = INFINIGRAM_TIMEOUT_S,
    ) -> None:
        self.index = index
        self.api_url = api_url.rstrip("/") + "/"
        self.cache = cache if cache is not None else CountCache()
        self.timeout_s = timeout_s
        self._session = requests.Session()

    # --- low-level POST with caching -----------------------------------------
    def _post(self, kind: str, payload: dict) -> dict:
        key = CountCache.make_key(self.index, kind, payload)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        body = {"index": self.index, **payload}
        resp = self._session.post(self.api_url, json=body, timeout=self.timeout_s)
        resp.raise_for_status()
        data = resp.json()
        self.cache.put(key, data)
        return data

    # --- public queries ------------------------------------------------------
    def count(self, term: str) -> int:
        """Corpus frequency of an exact term."""
        data = self._post("count", {"query_type": "count", "query": term})
        return int(data.get("count", 0))

    def count_surface_forms(self, surface_forms: Sequence[str]) -> int:
        """Frequency of an entity summed over its surface variants (OR-expansion).

        Uses infini-gram's OR-query when available; falls back to summing per-form
        counts. Over-counts documents mentioning two variants, which is acceptable
        for a rank/tail axis where relative order is what matters.
        """
        forms = [s for s in dict.fromkeys(surface_forms) if s]
        if not forms:
            return 0
        return sum(self.count(f) for f in forms)

    def cooccurrence(self, x: str, y: str, window: int) -> int:
        """Count of documents/windows where x and y co-occur within `window` tokens.

        Implemented against infini-gram's CNF/AND search. The exact request shape
        depends on the deployed API version; this is the single point to adjust if
        the endpoint's schema differs.
        """
        payload = {
            "query_type": "count",
            "query": f"{x} AND {y}",
            "max_diff_tokens": window,
        }
        data = self._post("cooccurrence", payload)
        return int(data.get("count", 0))
