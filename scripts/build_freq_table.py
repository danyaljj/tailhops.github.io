"""Freq stage: 2-hop items -> infini-gram frequencies -> table.

For each item it looks up f(head)/f(bridge)/f(answer) (OR-expanded over the
alias surface forms) and the two associations, computes min_path_freq, and writes
a parquet + csv frequency table — the substrate the H1 figure and every later
join sit on. Runs WITHOUT a model.

Prefers the frozen, alias-expanded dataset at `data/items_{dataset}.jsonl`
(written by build_dataset.py) so freq counts use the same surface forms the eval
sees; falls back to loading straight from the Hub (no aliases) with a warning.

Rows stream to CSV as they complete (see `comptail.freq.table`), so a long
hosted-API build (10k+ items is slow under the rate-limit pacing) is
**resumable**: re-running skips already-written item_ids and replays the rest
from the on-disk cache. `--fresh` discards the existing table and rebuilds.

Run:
    python scripts/build_dataset.py --dataset all      # first: freeze items
    python scripts/build_freq_table.py --dataset all   # then: this (resumable)

Network: HF Hub (only on fallback) + infini-gram API (cached on disk).
"""

from __future__ import annotations

import argparse

from comptail.config import DATA_DIR
from comptail.data.dataset import load_items
from comptail.data.loaders import load_2wiki, load_musique
from comptail.freq.infinigram import InfiniGramClient
from comptail.freq.table import build_table, done_item_ids

LOADERS = {"2wiki": load_2wiki, "musique": load_musique}


def load_dataset_items(dataset: str, split: str, limit: int | None):
    """Prefer the frozen alias-expanded jsonl; fall back to the Hub loader."""
    items_path = DATA_DIR / f"items_{dataset}.jsonl"
    if items_path.exists():
        items = load_items(items_path)
        if limit is not None:
            items = items[:limit]
        print(f"[{dataset}] read {len(items)} frozen items <- {items_path}")
        return items
    print(
        f"[{dataset}] WARNING: {items_path} not found — loading from the Hub "
        f"WITHOUT alias expansion. Run build_dataset.py first for tail-accurate counts."
    )
    return LOADERS[dataset](split=split, limit=limit)


def build_one(
    dataset: str,
    split: str,
    limit: int | None,
    window: int,
    client: InfiniGramClient,
    fresh: bool,
) -> None:
    items = load_dataset_items(dataset, split, limit)
    out_base = DATA_DIR / f"freq_table_{dataset}"
    if not fresh:
        n_done = len(done_item_ids(out_base.with_suffix(".csv")))
        if n_done:
            print(f"[{dataset}] resuming: {n_done} rows already present, skipping them")
    df = build_table(items, out_base, client, window, fresh=fresh)
    print(f"[{dataset}] wrote {len(df)} rows -> {out_base}.(parquet|csv)")
    print(df[["bridge", "f_bridge", "min_path_freq"]].head(10).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=[*LOADERS, "all"], default="all")
    ap.add_argument("--split", default="validation")
    ap.add_argument(
        "--limit", type=int, default=None, help="cap items per dataset (default: full split)"
    )
    ap.add_argument("--window", type=int, default=0, help="co-occurrence token window")
    ap.add_argument(
        "--fresh", action="store_true", help="discard any existing table and rebuild from scratch"
    )
    args = ap.parse_args()

    datasets = list(LOADERS) if args.dataset == "all" else [args.dataset]
    client = InfiniGramClient()
    for name in datasets:
        build_one(name, args.split, args.limit, args.window, client, args.fresh)


if __name__ == "__main__":
    main()
