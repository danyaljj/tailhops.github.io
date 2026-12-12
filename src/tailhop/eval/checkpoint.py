"""Files a long run writes as it goes, made safe against the job being killed mid-write."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def atomic_json(path: Path, value: Any) -> None:
    """Replace a json file in one step, so a kill never leaves it half written."""
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_checkpoint(path: Path) -> list[dict[str, Any]]:
    """Read saved rows, dropping only a torn final line left by a kill."""
    if not path.exists():
        return []
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    rows = []
    for pos, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if pos != len(lines) - 1:
                raise
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return rows
