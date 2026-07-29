"""On-disk SQLite cache for search responses, so the five effort rungs re-issue the same queries
for free.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from comptail.config import CACHE_DIR


class SearchCache:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (CACHE_DIR / "search.sqlite")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Shared across the loop's provider thread pool, so serialize access ourselves.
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
        row = self._conn.execute(
            "SELECT value FROM searches WHERE key = ?", (key,)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: Any) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO searches (key, value, fetched_at) VALUES (?, ?, ?)",
            (key, json.dumps(value, ensure_ascii=False), time.time()),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
