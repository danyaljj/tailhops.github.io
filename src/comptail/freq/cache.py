"""On-disk cache for infini-gram responses.

Counts are deterministic for a fixed (index, query), so caching makes reruns
free and sidesteps rate limits. Backed by a single SQLite file — no server, safe
for concurrent reads, good enough for the query volumes here.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from comptail.config import CACHE_DIR


class CountCache:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (CACHE_DIR / "infinigram.sqlite")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS counts ("
            " key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self._conn.commit()

    @staticmethod
    def make_key(index: str, kind: str, payload: dict[str, Any]) -> str:
        return f"{index}|{kind}|{json.dumps(payload, sort_keys=True, ensure_ascii=False)}"

    def get(self, key: str) -> Any | None:
        row = self._conn.execute(
            "SELECT value FROM counts WHERE key = ?", (key,)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: Any) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO counts (key, value) VALUES (?, ?)",
            (key, json.dumps(value, ensure_ascii=False)),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
