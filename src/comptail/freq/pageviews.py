"""Wikimedia REST pageviews client, cache-first — the popularity instrument.

For the templated ``wd_advisor`` dataset the rareness axis is Wikipedia page
*popularity* (a reproducible proxy for pretraining exposure), not the literal
Dolma frequency the infini-gram path measures. This wraps the one query needed:

  * ``views(title)`` -> summed monthly pageviews of an article over a fixed
    month window (``config.PAGEVIEWS_START`` .. ``PAGEVIEWS_END``).

Keyed on the exact English-Wikipedia page title (``Entity.wiki_title``, e.g.
``"Mercury (element)"``). Every response is cached on disk, so a second pass over
the same entities makes zero network calls. A 404 (no traffic / title unknown in
the window) is a legitimate *zero*, not an error.
"""

from __future__ import annotations

import time
import urllib.parse

import requests

from comptail.config import (
    CACHE_DIR,
    PAGEVIEWS_API_URL,
    PAGEVIEWS_END,
    PAGEVIEWS_MIN_INTERVAL_S,
    PAGEVIEWS_PROJECT,
    PAGEVIEWS_START,
    PAGEVIEWS_TIMEOUT_S,
    PAGEVIEWS_USER_AGENT,
)
from comptail.data.schema import Entity
from comptail.freq.cache import CountCache

# Transient statuses worth retrying; 404 is handled separately as a zero.
_RETRY_STATUSES = {429, 500, 502, 503, 504}
_MAX_RETRIES = 5


class PageviewsError(RuntimeError):
    """The pageviews API rejected a request after exhausting all retries."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def pageview_title(entity: Entity) -> str:
    """The title to count for an entity: its wiki_title, else its bare name."""
    return entity.wiki_title or entity.name


class PageviewsClient:
    def __init__(
        self,
        start: str = PAGEVIEWS_START,
        end: str = PAGEVIEWS_END,
        project: str = PAGEVIEWS_PROJECT,
        api_url: str = PAGEVIEWS_API_URL,
        cache: CountCache | None = None,
        timeout_s: float = PAGEVIEWS_TIMEOUT_S,
        user_agent: str = PAGEVIEWS_USER_AGENT,
        min_interval_s: float = PAGEVIEWS_MIN_INTERVAL_S,
        access: str = "all-access",
        agent: str = "all-agents",
    ) -> None:
        self.start = start
        self.end = end
        self.project = project
        self.api_url = api_url.rstrip("/")
        self.access = access
        self.agent = agent
        # Separate cache file from infini-gram; the "index" slot records the
        # window+project so a re-parameterised window doesn't collide.
        self.cache = cache if cache is not None else CountCache(CACHE_DIR / "pageviews.sqlite")
        self.timeout_s = timeout_s
        self.min_interval_s = min_interval_s
        self._last_request_t = 0.0
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": user_agent})

    @property
    def _index(self) -> str:
        return f"pageviews|{self.project}|{self.access}|{self.agent}|{self.start}-{self.end}"

    def _build_url(self, title: str) -> str:
        # REST wants underscores for spaces and every other reserved char
        # percent-encoded (safe='' so '/' in titles is encoded too).
        encoded = urllib.parse.quote(title.replace(" ", "_"), safe="")
        # Month bounds as YYYYMMDD; monthly datapoints are timestamped at the 1st,
        # so a [start-01, end-01] range is inclusive of both boundary months.
        return (
            f"{self.api_url}/{self.project}/{self.access}/{self.agent}/"
            f"{encoded}/monthly/{self.start}01/{self.end}01"
        )

    @staticmethod
    def _sum_views(payload: dict) -> int:
        return sum(int(item.get("views", 0)) for item in payload.get("items", []))

    def _throttle(self) -> None:
        if self.min_interval_s <= 0:
            return
        wait = self.min_interval_s - (time.monotonic() - self._last_request_t)
        if wait > 0:
            time.sleep(wait)
        self._last_request_t = time.monotonic()

    def views(self, title: str) -> int:
        """Summed monthly pageviews of ``title`` over the window (0 if none)."""
        if not title:
            return 0
        key = CountCache.make_key(self._index, "views", {"title": title})
        cached = self.cache.get(key)
        if cached is not None:
            return int(cached)
        total = self._fetch(title)
        self.cache.put(key, total)
        return total

    def views_for_entity(self, entity: Entity) -> int:
        return self.views(pageview_title(entity))

    def _fetch(self, title: str) -> int:
        url = self._build_url(title)
        backoff = 1.0
        last_status = 0
        for attempt in range(_MAX_RETRIES + 1):
            self._throttle()
            # Transport errors (dropped connection, read timeout, chunked-encoding
            # break) aren't HTTP statuses but ARE transient over a long build — a
            # single blip would otherwise kill a multi-thousand-call pass. Treat
            # them like a retryable status and back off.
            try:
                resp = self._session.get(url, timeout=self.timeout_s)
            except requests.exceptions.RequestException:
                if attempt >= _MAX_RETRIES:
                    raise
                time.sleep(min(backoff, 30.0))
                backoff = min(backoff * 2, 30.0)
                continue
            if resp.status_code == 404:
                # No datapoints in the window == zero traffic. Cache it as 0.
                return 0
            if resp.status_code not in _RETRY_STATUSES:
                resp.raise_for_status()
                return self._sum_views(resp.json())
            last_status = resp.status_code
            if attempt < _MAX_RETRIES:
                retry_after = resp.headers.get("Retry-After")
                delay = float(retry_after) if retry_after else backoff
                time.sleep(min(delay, 30.0))
                backoff = min(backoff * 2, 30.0)
        raise PageviewsError(
            f"pageviews API returned {last_status} after {_MAX_RETRIES} retries", last_status
        )

    def close(self) -> None:
        self.cache.close()
