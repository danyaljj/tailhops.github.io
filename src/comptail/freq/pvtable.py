"""Pageview-table builder: TwoHopItem -> Wikipedia pageviews -> one table row.

The pageview analogue of :mod:`comptail.freq.table`. It streams rows to CSV as
they complete (same resumable-checkpoint property, so an interrupted build
resumes from the on-disk pageviews cache) and materializes a parquet at the end.

The output keeps the same join contract as the infini-gram table — ``item_id``
key plus ``f_head/f_bridge/f_answer`` and ``min_path_freq`` — but those values are
**pageviews**, not corpus counts, and explicit ``pv_*`` columns record that
provenance. Filling ``f_*`` too means the existing ``analysis.join`` /
``filter_longtail`` code works unchanged on this dataset.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

import pandas as pd
from tqdm import tqdm

from comptail.data.schema import Entity, TwoHopItem
from comptail.freq.table import done_item_ids

FIELDNAMES = [
    "item_id", "dataset", "reasoning_type", "head", "bridge", "answer",
    "pv_head", "pv_bridge", "pv_answer",
    # mirrored into the infini-gram column names so downstream join/filter code
    # (which reads f_answer / f_head) works with pageviews unchanged.
    "f_head", "f_bridge", "f_answer", "min_path_freq",
]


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
    """Build/extend a pageview table, appending each row to CSV as it completes.

    Skips ``item_id``s already present so an interrupted build resumes; writes the
    parquet from the full CSV once the pass completes. ``fresh=True`` discards any
    existing table first.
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
