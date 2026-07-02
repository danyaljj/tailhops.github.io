"""Thin end-to-end slice: benchmark items -> infini-gram frequencies -> table.

Proves the plumbing (data + freq instrument) end-to-end WITHOUT running a model.
For each 2-hop item it looks up f(head)/f(bridge)/f(answer) and the two
associations, computes min_path_freq, and writes a parquet + csv frequency table
— the substrate the H1 figure and every later join sit on.

Run (after `uv sync`):
    uv run python scripts/build_freq_table.py --dataset 2wiki --limit 50

Network: hits the HF Hub (datasets) and the infini-gram API (cached on disk).
"""

from __future__ import annotations

import argparse

import pandas as pd
from tqdm import tqdm

from comptail.config import DATA_DIR
from comptail.data.loaders import load_2wiki, load_musique
from comptail.freq.infinigram import InfiniGramClient
from comptail.freq.metrics import PathFrequencies

LOADERS = {"2wiki": load_2wiki, "musique": load_musique}


def build_row(item, client: InfiniGramClient, window: int) -> dict:
    from comptail.config import COOCCURRENCE_WINDOW  # noqa: PLC0415

    window = window or COOCCURRENCE_WINDOW
    f_head = client.count_surface_forms(item.head.surface_forms())
    f_bridge = client.count_surface_forms(item.bridge.surface_forms())
    f_answer = client.count_surface_forms(item.answer.surface_forms())
    cooc_hb = client.cooccurrence(item.head.name, item.bridge.name, window)
    cooc_ba = client.cooccurrence(item.bridge.name, item.answer.name, window)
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=list(LOADERS), default="2wiki")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--window", type=int, default=0, help="co-occurrence token window")
    args = ap.parse_args()

    items = LOADERS[args.dataset](split=args.split, limit=args.limit)
    print(f"loaded {len(items)} {args.dataset} items")

    client = InfiniGramClient()
    rows = [build_row(it, client, args.window) for it in tqdm(items, desc="freq")]
    df = pd.DataFrame(rows)

    out_base = DATA_DIR / f"freq_table_{args.dataset}"
    df.to_parquet(out_base.with_suffix(".parquet"))
    df.to_csv(out_base.with_suffix(".csv"), index=False)
    print(f"wrote {len(df)} rows -> {out_base}.(parquet|csv)")
    print(df[["bridge", "f_bridge", "min_path_freq"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
