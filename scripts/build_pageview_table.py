#!/usr/bin/env python3
"""Freq stage (pageviews): frozen 2-hop items -> Wikipedia pageviews -> table.

The pageview counterpart of build_freq_table.py, and the popularity instrument for
the templated `wd_advisor` dataset. For each item it sums monthly pageviews of
head/bridge/answer over the fixed window (config.PAGEVIEWS_START..END) and writes
`data/freq_table_{dataset}.{csv,parquet}` with explicit `pv_*` columns (mirrored
into `f_*` so the existing join/filter code reads the pageview axis unchanged).

Rows stream to CSV as they complete and responses are cached on disk, so the build
is **resumable** and reruns make zero network calls. Runs WITHOUT a model.

Run:
    python scripts/build_templated_dataset.py            # first: freeze items
    python scripts/build_pageview_table.py               # then: this (resumable)

Network: Wikimedia REST pageviews API (cached on disk).
"""

from __future__ import annotations

import argparse

from comptail.config import DATA_DIR
from comptail.data.dataset import load_items
from comptail.freq.pageviews import PageviewsClient
from comptail.freq.pvtable import build_table, done_item_ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="wd_advisor")
    ap.add_argument("--limit", type=int, default=None, help="cap items (default: all)")
    ap.add_argument(
        "--fresh", action="store_true", help="discard any existing table and rebuild"
    )
    args = ap.parse_args()

    items_path = DATA_DIR / f"items_{args.dataset}.jsonl"
    if not items_path.exists():
        raise SystemExit(
            f"{items_path} not found — run build_templated_dataset.py first."
        )
    items = load_items(items_path)
    if args.limit is not None:
        items = items[: args.limit]
    print(f"[{args.dataset}] read {len(items)} frozen items <- {items_path}")

    out_base = DATA_DIR / f"freq_table_{args.dataset}"
    if not args.fresh:
        n_done = len(done_item_ids(out_base.with_suffix(".csv")))
        if n_done:
            print(f"[{args.dataset}] resuming: {n_done} rows already present, skipping them")

    client = PageviewsClient()
    try:
        df = build_table(items, out_base, client, fresh=args.fresh)
    finally:
        client.close()

    print(f"[{args.dataset}] wrote {len(df)} rows -> {out_base}.(parquet|csv)")
    print(
        df[["answer", "pv_answer", "pv_bridge", "pv_head"]]
        .sort_values("pv_answer")
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
