"""Entity alias expansion via English Wikipedia redirects.

Aliases feed the surface-form OR-expansion in `infinigram.count_surface_forms`,
so an entity's frequency reflects every way it is written, not just the one
surface form the benchmark happens to use. Under-counting the tail here would
bias the rareness axis, so this matters more than it looks.

Why Wikipedia redirects (not Wikidata aliases): a single English-Wikipedia query
(`prop=redirects`) resolves the name to its canonical page and returns every
redirect title — the real ways editors write the entity ("Obama", "Barack H.
Obama", "44th President of the United States", …) — a richer surface-form set
than Wikidata's `aliases` field. `pageprops.wikibase_item` gives the Wikidata QID
for the record, and `redirects=1` resolves an input that is itself a redirect.

Design notes:
  * **Fail-soft**: any network/HTTP error returns the entity unchanged (empty
    aliases) rather than raising, so a build over thousands of entities never
    dies on one bad lookup. A negative result (missing page / disambiguation)
    is cached so we don't re-query it.
  * On-disk SQLite cache keyed by normalized name makes dataset rebuilds free
    and rate-limit-safe. Kept separate from `freq.cache.CountCache`, whose keys
    carry infini-gram-count semantics.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import requests

from comptail.config import (
    ALIAS_MAX,
    CACHE_DIR,
    WIKIPEDIA_API_URL,
    WIKIPEDIA_TIMEOUT_S,
    WIKIPEDIA_USER_AGENT,
)
from comptail.data.schema import Entity

# Wikimedia throttles bursts with 429; a full build fires ~10^4 lookups, so retry
# transient rejections with backoff. (Persistent failures still fail-soft.)
_RETRY_STATUSES = {429, 500, 502, 503, 504}
_MAX_RETRIES = 4


def _norm(name: str) -> str:
    """Cache key: case/space-insensitive so surface variants share a lookup."""
    return " ".join(name.split()).lower()


# --- on-disk cache -----------------------------------------------------------


class AliasCache:
    """SQLite cache mapping a normalized entity name -> {qid, aliases}."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else (CACHE_DIR / "wikipedia_aliases.sqlite")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS aliases ("
            " key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self._conn.commit()

    def get(self, key: str) -> Any | None:
        row = self._conn.execute(
            "SELECT value FROM aliases WHERE key = ?", (key,)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: Any) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO aliases (key, value) VALUES (?, ?)",
            (key, json.dumps(value, ensure_ascii=False)),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


# --- pure response parser (unit-tested offline) ------------------------------


def _parse_wiki_page(payload: dict) -> dict:
    """Canonical title + incoming redirects + QID from a `query` response.

    Returns `{"qid": str|None, "aliases": [canonical, *redirects]}` on a real
    article, or `{}` for a missing page or a disambiguation page (which must not
    contribute surface forms — its redirects are unrelated senses of the word).
    """
    pages = (payload.get("query") or {}).get("pages")
    if not pages:
        return {}
    # formatversion=1 returns a pageid-keyed dict; formatversion=2 a list.
    page_iter = pages.values() if isinstance(pages, dict) else pages
    page = next(iter(page_iter), None)
    if not page or "missing" in page:
        return {}
    props = page.get("pageprops") or {}
    if "disambiguation" in props:
        return {}
    forms: list[str] = []
    title = page.get("title")
    if title:
        forms.append(title)
    for red in page.get("redirects") or []:
        val = red.get("title")
        if val:
            forms.append(val)
    return {"qid": props.get("wikibase_item"), "aliases": forms}


# --- expander ----------------------------------------------------------------


class AliasExpander:
    """Resolve entities to their English-Wikipedia surface forms, cached + fail-soft.

    `fetch` is injectable for offline testing; the default hits Wikipedia. It maps
    a name to `{"qid": str|None, "aliases": list[str]}` on a match, `{}` when the
    page is missing/ambiguous, and *raises* on network/HTTP error (so the error
    is not negatively cached).
    """

    def __init__(
        self,
        *,
        cache: AliasCache | None = None,
        fetch: Callable[[str], dict] | None = None,
        api_url: str = WIKIPEDIA_API_URL,
        timeout_s: float = WIKIPEDIA_TIMEOUT_S,
        max_aliases: int = ALIAS_MAX,
        session: requests.Session | None = None,
    ) -> None:
        self.cache = cache if cache is not None else AliasCache()
        self.api_url = api_url
        self.timeout_s = timeout_s
        self.max_aliases = max_aliases
        self._session = session or requests.Session()
        # Session ships a default "python-requests/..." UA that Wikimedia 403s;
        # setdefault would keep it, so assign unconditionally.
        self._session.headers["User-Agent"] = WIKIPEDIA_USER_AGENT
        self._fetch = fetch or self._wiki_lookup
        self.hits = 0
        self.misses = 0

    def expand(self, entity: Entity) -> Entity:
        key = _norm(entity.name)
        if not key:
            return entity
        record = self.cache.get(key)
        if record is None:
            try:
                record = self._fetch(entity.name)
            except Exception:  # noqa: BLE001 — fail-soft on any network error
                self.misses += 1
                return entity  # do NOT cache transient failures
            self.cache.put(key, record)  # cache matches AND negative results
        qid = record.get("qid")
        forms = record.get("aliases", [])
        if not qid and not forms:
            self.misses += 1
            return entity
        self.hits += 1
        aliases = tuple(dict.fromkeys(f for f in forms if f))[: self.max_aliases]
        return replace(entity, qid=qid or entity.qid, aliases=aliases)

    def expand_many(self, entities: Sequence[Entity]) -> list[Entity]:
        return [self.expand(e) for e in entities]

    # --- network -------------------------------------------------------------
    def _wiki_lookup(self, name: str) -> dict:
        params = {
            "action": "query",
            "titles": name,
            "redirects": "1",  # resolve a name that is itself a redirect
            "prop": "redirects|pageprops",
            "ppprop": "wikibase_item|disambiguation",
            "rdlimit": "max",
            "rdnamespace": "0",  # article-namespace redirects only
            "format": "json",
            "formatversion": "2",
        }
        backoff = 1.0
        for attempt in range(_MAX_RETRIES + 1):
            resp = self._session.get(self.api_url, params=params, timeout=self.timeout_s)
            if resp.status_code in _RETRY_STATUSES and attempt < _MAX_RETRIES:
                retry_after = resp.headers.get("Retry-After")
                time.sleep(min(float(retry_after) if retry_after else backoff, 30.0))
                backoff = min(backoff * 2, 30.0)
                continue
            resp.raise_for_status()
            return _parse_wiki_page(resp.json())
        raise RuntimeError("unreachable")  # pragma: no cover

    def close(self) -> None:
        self.cache.close()


def expand_aliases(entity: Entity, expander: AliasExpander | None = None) -> Entity:
    """Return a copy of `entity` with `.aliases` populated from English Wikipedia.

    Convenience wrapper around `AliasExpander`. For bulk work (the build scripts)
    construct one `AliasExpander` and reuse it so the session + cache persist.
    """
    exp = expander or AliasExpander()
    return exp.expand(entity)
