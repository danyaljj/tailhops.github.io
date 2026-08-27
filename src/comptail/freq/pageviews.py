"""Cache-first Wikimedia REST pageviews client — the popularity instrument, keyed on exact enwiki
page
title.
"""

from __future__ import annotations

import time
import urllib.parse

import requests

from comptail.config import (
    CACHE_DIR,
    PAGEVIEWS_AGENT,
    PAGEVIEWS_API_URL,
    PAGEVIEWS_END,
    PAGEVIEWS_MIN_INTERVAL_S,
    PAGEVIEWS_OFFLINE,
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


class PageviewsOfflineError(RuntimeError):
    """A title missed the local pvdump cache and this client is offline, so it was not fetched
    live.
    """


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
        agent: str = PAGEVIEWS_AGENT,
        offline: bool = PAGEVIEWS_OFFLINE,
    ) -> None:
        self.start = start
        self.end = end
        self.project = project
        self.api_url = api_url.rstrip("/")
        self.access = access
        self.agent = agent
        self.offline = offline
        # The "index" slot records window+project so a re-parameterised window doesn't collide.
        self.cache = cache if cache is not None else CountCache(CACHE_DIR / "pageviews.sqlite")
        self.timeout_s = timeout_s
        self.min_interval_s = min_interval_s
        self._last_request_t = 0.0
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": user_agent})

    @property
    def _index(self) -> str:
        return f"pageviews|{self.project}|{self.access}|{self.agent}|{self.start}-{self.end}"

    @property
    def _agents(self) -> tuple[str, ...]:
        """A `+`-joined set is summed component-wise, the API having no parameter for one."""
        return tuple(self.agent.split("+"))

    def _build_url(self, title: str, agent: str) -> str:
        # REST wants underscores for spaces and every reserved char percent-encoded.
        encoded = urllib.parse.quote(title.replace(" ", "_"), safe="")
        # Monthly datapoints are timestamped at the 1st, so [start-01, end-01] is inclusive.
        return (
            f"{self.api_url}/{self.project}/{self.access}/{agent}/"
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
        """Sum the window over every component agent, which is one call for a plain agent name."""
        if self.offline:
            raise PageviewsOfflineError(
                f"{title!r} is not in the local pvdump cache and this client is offline "
                "(COMPTAIL_PAGEVIEWS_OFFLINE=1); build the cache with `python -m "
                "comptail.freq.pvdump`, or set COMPTAIL_PAGEVIEWS_OFFLINE=0 to allow the live "
                "Wikimedia fallback"
            )
        return sum(self._fetch_one(title, agent) for agent in self._agents)

    def _fetch_one(self, title: str, agent: str) -> int:
        url = self._build_url(title, agent)
        backoff = 1.0
        last_status = 0
        for attempt in range(_MAX_RETRIES + 1):
            self._throttle()
            # Transport errors aren't HTTP statuses but are transient, so retry them too.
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
