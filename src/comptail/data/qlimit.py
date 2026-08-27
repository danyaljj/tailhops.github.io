"""A cross-process rate limit on the enumeration endpoint, whose 429s are a per-IP nginx allowance
that every shard of a job array spends out of the same bucket.
"""

from __future__ import annotations

import fcntl
import os
import time
from pathlib import Path

from comptail.config import CACHE_DIR

# Seconds between chain starts across every process on this host, 0 disabling the limit.
MIN_INTERVAL_S = float(os.environ.get("COMPTAIL_QLEVER_MIN_INTERVAL_S", "0"))
# How far one 429 pushes the whole fleet's next slot, since the allowance behind it is shared.
PENALTY_S = float(os.environ.get("COMPTAIL_QLEVER_PENALTY_S", "30"))
# The longest the fleet is ever held off, so a burst of 429s cannot stall a run outright.
MAX_HOLDOFF_S = float(os.environ.get("COMPTAIL_QLEVER_MAX_HOLDOFF_S", "300"))

LIMIT_FILE = CACHE_DIR / "qlever-ratelimit.txt"


def _reserve(path: Path, interval: float, extra: float = 0.0) -> float:
    """Claim the fleet's next slot under an exclusive lock and return the wall time it starts at."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.seek(0)
            raw = fh.read().strip()
            now = time.time()
            try:
                claimed = float(raw)
            except ValueError:  # a truncated write is a missing reservation, not a fatal parse
                claimed = 0.0
            # The clamp is what keeps a stale file, or a pile-up of penalties, from stalling a run.
            start = min(max(now, claimed) + extra, now + MAX_HOLDOFF_S)
            fh.seek(0)
            fh.truncate()
            fh.write(f"{start + interval:.3f}")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    return start


def acquire(interval: float | None = None, path: Path = LIMIT_FILE) -> float:
    """Wait for this process' turn at the shared allowance and return how long that took."""
    gap = MIN_INTERVAL_S if interval is None else interval
    if gap <= 0:
        return 0.0
    wait = _reserve(path, gap) - time.time()
    if wait > 0:
        time.sleep(wait)
    return max(wait, 0.0)


def penalize(seconds: float = PENALTY_S, path: Path = LIMIT_FILE) -> None:
    """Push every process' next slot out after a 429, since the allowance they share is empty."""
    if seconds > 0:
        _reserve(path, 0.0, seconds)


def reset(path: Path = LIMIT_FILE) -> None:
    """Drop the reservation, which a run does at startup so a killed fleet leaves no holdoff."""
    path.unlink(missing_ok=True)
