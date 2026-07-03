"""Freq-stage table builder: TwoHopItem -> infini-gram counts -> one table row.

Rows are appended to CSV as they complete, so a long hosted-API build (10k+
items over hours/days against the rate-limited API) **resumes** after any
interruption: successful infini-gram responses are cached on disk, so a re-run
skips finished ``item_id``s and replays the rest from cache near-instantly. The
parquet is materialized from the full CSV once a pass completes.

This module holds the freq-table logic so it is importable and testable; the
`scripts/build_freq_table.py` CLI is a thin wrapper (dataset loading + argparse).
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from comptail.config import COOCCURRENCE_WINDOW
from comptail.data.schema import TwoHopItem
from comptail.freq.infinigram import InfiniGramClient
from comptail.freq.metrics import PathFrequencies

# CSV column order; also the DictWriter schema for the resumable append file.
FIELDNAMES = [
    "item_id", "dataset", "reasoning_type", "head", "bridge", "answer",
    "f_head", "f_bridge", "f_answer", "min_path_freq",
    "cooc_head_bridge", "cooc_bridge_answer",
]


def build_row(item: TwoHopItem, client: InfiniGramClient, window: int = 0) -> dict:
    """Frequencies + co-occurrences for one item, as a CSV/DataFrame row dict."""
    window = window or COOCCURRENCE_WINDOW
    f_head = client.count_surface_forms(item.head.surface_forms())
    f_bridge = client.count_surface_forms(item.bridge.surface_forms())
    f_answer = client.count_surface_forms(item.answer.surface_forms())
    # Expand co-occurrence over the SAME surface forms as the marginals above, so
    # the association axis (PMI) is measured on a consistent basis (otherwise an
    # alias-expanded marginal is divided against a canonical-only joint).
    cooc_hb = client.cooccurrence(
        item.head.surface_forms(), item.bridge.surface_forms(), window
    )
    cooc_ba = client.cooccurrence(
        item.bridge.surface_forms(), item.answer.surface_forms(), window
    )
    feats = PathFrequencies(
        f_head=f_head,
        f_bridge=f_bridge,
        f_answer=f_answer,
        # raw co-occurrence counts here; convert to PMI in analysis with a
        # consistent corpus_size (kept out of the hot loop on purpose).
        assoc_head_bridge=float(cooc_hb),
        assoc_bridge_answer=float(cooc_ba),
    )
    return {
        "item_id": item.item_id,
        "dataset": item.dataset,
        "reasoning_type": item.reasoning_type,
        "head": item.head.name,
        "bridge": item.bridge.name,
        "answer": item.answer.name,
        "f_head": f_head,
        "f_bridge": f_bridge,
        "f_answer": f_answer,
        "min_path_freq": feats.min_path_freq,
        "cooc_head_bridge": cooc_hb,
        "cooc_bridge_answer": cooc_ba,
    }


def done_item_ids(csv_path: Path) -> set[str]:
    """The ``item_id``s already written to the checkpoint CSV (empty if none)."""
    if not csv_path.exists():
        return set()
    with csv_path.open(newline="") as fh:
        return {row["item_id"] for row in csv.DictReader(fh) if row.get("item_id")}


def build_table(
    items: Iterable[TwoHopItem],
    out_base: Path,
    client: InfiniGramClient,
    window: int = 0,
    *,
    fresh: bool = False,
) -> pd.DataFrame:
    """Build/extend a freq table, appending each row to CSV as it completes.

    Skips ``item_id``s already present so an interrupted build resumes where it
    stopped; writes the parquet from the full CSV once the pass completes. Pass
    ``fresh=True`` to discard any existing table and rebuild from scratch.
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
            writer.writerow(build_row(item, client, window))
            fh.flush()  # durable per row: a kill loses at most the in-flight item

    df = pd.read_csv(csv_path)
    df.to_parquet(parquet_path)
    return df
