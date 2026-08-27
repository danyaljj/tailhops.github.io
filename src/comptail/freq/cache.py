"""On-disk SQLite cache for count/popularity API responses, so reruns are free and stay under rate
limits.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from comptail.config import CACHE_DIR


class CountCache:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (CACHE_DIR / "counts.sqlite")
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

    def put_many(self, items: Iterable[tuple[str, Any]]) -> int:
        """Insert or replace a batch in one transaction, since a per-row commit does not scale."""
        rows = [(k, json.dumps(v, ensure_ascii=False)) for k, v in items]
        self._conn.executemany(
            "INSERT OR REPLACE INTO counts (key, value) VALUES (?, ?)", rows
        )
        self._conn.commit()
        return len(rows)

    def items_with_prefix(self, prefix: str) -> Iterator[tuple[str, Any]]:
        """Every `(key, value)` under a key prefix, compared by substring so no LIKE escaping."""
        cur = self._conn.execute(
            "SELECT key, value FROM counts WHERE substr(key, 1, ?) = ?", (len(prefix), prefix)
        )
        for key, value in cur:
            yield key, json.loads(value)

    def close(self) -> None:
        self._conn.close()
