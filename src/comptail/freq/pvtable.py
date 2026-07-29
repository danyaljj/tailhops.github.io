"""Pageview-table builder: TwoHopItem -> Wikipedia pageviews -> one resumable CSV row per item, plus
a
parquet.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

import pandas as pd
from tqdm import tqdm

from comptail.config import DATA_DIR
from comptail.data.dataset import load_items
from comptail.data.schema import Entity, TwoHopItem
from comptail.freq.pageviews import PageviewsClient

FIELDNAMES = [
    "item_id", "dataset", "reasoning_type", "head", "bridge", "answer",
    "pv_head", "pv_bridge", "pv_answer",
    # mirrored into generic f_* names so downstream join/filter code reads pageviews unchanged.
    "f_head", "f_bridge", "f_answer", "min_path_freq",
]


def done_item_ids(csv_path: Path) -> set[str]:
    """The ``item_id``s already written to the checkpoint CSV (empty if none)."""
    if not csv_path.exists():
        return set()
    with csv_path.open(newline="") as fh:
        return {row["item_id"] for row in csv.DictReader(fh) if row.get("item_id")}


class _ViewsClient(Protocol):
    def views_for_entity(self, entity: Entity) -> int: ...


def build_row(item: TwoHopItem, client: _ViewsClient) -> dict:
    """Pageviews for one item's three entities, as a CSV/DataFrame row dict."""
    pv_head = client.views_for_entity(item.head)
    pv_bridge = client.views_for_entity(item.bridge)
    pv_answer = client.views_for_entity(item.answer)
    return {
        "item_id": item.item_id,
        "dataset": item.dataset,
        "reasoning_type": item.reasoning_type,
        "head": item.head.name,
        "bridge": item.bridge.name,
        "answer": item.answer.name,
        "pv_head": pv_head,
        "pv_bridge": pv_bridge,
        "pv_answer": pv_answer,
        "f_head": pv_head,
        "f_bridge": pv_bridge,
        "f_answer": pv_answer,
        "min_path_freq": min(pv_head, pv_bridge, pv_answer),
    }


def build_table(
    items: Iterable[TwoHopItem],
    out_base: Path,
    client: _ViewsClient,
    *,
    fresh: bool = False,
) -> pd.DataFrame:
    """Build/extend a pageview table, appending rows to CSV as they complete and skipping ones
    already
    present.
    """
    csv_path = out_base.with_suffix(".csv")
    parquet_path = out_base.with_suffix(".parquet")
    if fresh:
        csv_path.unlink(missing_ok=True)
        parquet_path.unlink(missing_ok=True)

    done = done_item_ids(csv_path)
    new_file = not csv_path.exists()
    with csv_path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        if new_file:
            writer.writeheader()
            fh.flush()
        for item in tqdm(items, desc=out_base.name):
            if item.item_id in done:
                continue
            writer.writerow(build_row(item, client))
            fh.flush()  # durable per row: a kill loses at most the in-flight item

    df = pd.read_csv(csv_path)
    df.to_parquet(parquet_path)
    return df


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
            f"{items_path} not found — run `python -m comptail.data.templated` first."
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
