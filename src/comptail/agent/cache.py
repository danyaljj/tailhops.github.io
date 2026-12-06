"""On-disk SQLite cache of search responses, so every effort level re-issues a query for free."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from comptail.config import CACHE_DIR


class SearchCache:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (CACHE_DIR / "search.sqlite")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Shared across the loop's provider thread pool, and a concurrent use raises InterfaceError.
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30.0)
        # A sweep runs the effort rungs as concurrent jobs against this one file, so WAL (readers
        # never block the writer) plus a long busy timeout keeps them off each other's locks.
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS searches ("
            " key TEXT PRIMARY KEY, value TEXT NOT NULL, fetched_at REAL NOT NULL)"
        )
        self._conn.commit()

    @staticmethod
    def make_key(provider: str, engine: str, top_k: int, query: str) -> str:
        """Cache key over every parameter that changes the response, not the query alone."""
        payload = {"engine": engine, "top_k": top_k, "query": query}
        return f"{provider}|{json.dumps(payload, sort_keys=True, ensure_ascii=False)}"

    def get(self, key: str) -> Any | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM searches WHERE key = ?", (key,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO searches (key, value, fetched_at) VALUES (?, ?, ?)",
                (key, json.dumps(value, ensure_ascii=False), time.time()),
            )
            self._conn.commit()

    def purge_since(self, provider: str, engine: str, since: float) -> int:
        """Delete one engine configuration's entries fetched at or after `since`, counting them."""
        prefix = f"{provider}|{{\"engine\": {json.dumps(engine, ensure_ascii=False)}, "
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM searches WHERE fetched_at >= ? AND substr(key, 1, ?) = ?",
                (since, len(prefix), prefix),
            )
            self._conn.commit()
        return cursor.rowcount

    def close(self) -> None:
        self._conn.close()
