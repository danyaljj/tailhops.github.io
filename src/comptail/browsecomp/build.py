"""Fetch and cache the encrypted BrowseComp CSV, decode it to items, and draw the seeded sample."""

from __future__ import annotations

import argparse
import csv
import io as _io
import logging
import random
from collections.abc import Sequence
from pathlib import Path

import requests

from comptail.browsecomp import BROWSECOMP_URL, SAMPLE_N, SAMPLE_SEED
from comptail.browsecomp.decrypt import decrypt
from comptail.browsecomp.io import dump_items
from comptail.browsecomp.schema import BrowseCompItem
from comptail.config import CACHE_DIR, DATA_DIR

logger = logging.getLogger(__name__)

# Only the RAW ciphertext is cached, never the plaintext (see CLAUDE.md).
CSV_CACHE_NAME = "browse_comp_test_set.csv"


def fetch_csv(
    url: str = BROWSECOMP_URL, *, cache_path: Path | None = None, force: bool = False
) -> Path:
    """Download the encrypted CSV unless it is already cached, returning the cached path."""
    cache_path = Path(cache_path) if cache_path is not None else CACHE_DIR / CSV_CACHE_NAME
    if cache_path.exists() and not force:
        logger.info("using cached %s", cache_path)
        return cache_path
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(resp.text, encoding="utf-8")
    return cache_path


def decode_rows(csv_text: str, *, dataset: str = "browsecomp") -> list[BrowseCompItem]:
    """Decrypt every row into a `BrowseCompItem`, numbering ids by CSV row order."""
    items: list[BrowseCompItem] = []
    for i, row in enumerate(csv.DictReader(_io.StringIO(csv_text))):
        canary = row["canary"]
        items.append(
            BrowseCompItem(
                item_id=f"browsecomp-{i:04d}",
                dataset=dataset,
                question=decrypt(row["problem"], canary),
                answer=decrypt(row["answer"], canary),
                canary=canary,
            )
        )
    return items


def draw_sample(
    items: Sequence[BrowseCompItem], n: int = SAMPLE_N, seed: int = SAMPLE_SEED
) -> list[BrowseCompItem]:
    """Draw a seeded sample in the pool's own order, so the same seed always yields the same set."""
    if n >= len(items):
        return list(items)
    picked = set(random.Random(seed).sample(range(len(items)), n))
    return [it for i, it in enumerate(items) if i in picked]


def build(
    out_dir: Path | None = None,
    *,
    csv_path: Path | None = None,
    url: str = BROWSECOMP_URL,
    n: int = SAMPLE_N,
    seed: int = SAMPLE_SEED,
    force: bool = False,
) -> tuple[Path, Path]:
    """Write `items_browsecomp.jsonl` plus the seeded `items_browsecomp_sample.jsonl`."""
    out_dir = Path(out_dir) if out_dir is not None else DATA_DIR
    path = Path(csv_path) if csv_path is not None else fetch_csv(url, force=force)
    items = decode_rows(path.read_text(encoding="utf-8"))
    sample = [
        BrowseCompItem(
            item_id=it.item_id,
            dataset="browsecomp_sample",
            question=it.question,
            answer=it.answer,
            canary=it.canary,
        )
        for it in draw_sample(items, n, seed)
    ]
    return (
        dump_items(items, out_dir / "items_browsecomp.jsonl"),
        dump_items(sample, out_dir / "items_browsecomp_sample.jsonl"),
    )


# --- CLI ---------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--csv", type=Path, default=None, help="use a local encrypted CSV instead of downloading"
    )
    ap.add_argument("--url", default=BROWSECOMP_URL)
    ap.add_argument("--sample-n", type=int, default=SAMPLE_N)
    ap.add_argument("--seed", type=int, default=SAMPLE_SEED)
    ap.add_argument("--force", action="store_true", help="re-download even if the CSV is cached")
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args()

    full, sample = build(
        args.out_dir,
        csv_path=args.csv,
        url=args.url,
        n=args.sample_n,
        seed=args.seed,
        force=args.force,
    )
    # The plaintext is gitignored on purpose, so rebuild rather than share these files.
    for path in (full, sample):
        print(f"wrote {sum(1 for _ in path.open(encoding='utf-8'))} items -> {path}")


if __name__ == "__main__":
    main()
