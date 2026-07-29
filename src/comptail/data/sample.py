#!/usr/bin/env python3
"""Draw a reproducible uniform random subset of the candidate pool, writing
`freq_table_{ds}_sample.{parquet,csv}` and `items_{ds}_sample.jsonl`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from comptail.config import DATA_DIR


def sample(dataset: str, n: int, seed: int) -> None:
    data = Path(DATA_DIR)
    freq = pd.read_parquet(data / f"freq_table_{dataset}.parquet")
    pool = len(freq)

    if n >= pool:
        print(f"[{dataset}] requested n={n} >= pool={pool}; keeping the whole pool")
        kept = freq.copy()
    else:
        print(f"[{dataset}] pool n={pool}; uniform random sample n={n} (seed={seed})")
        kept = freq.sample(n=n, random_state=seed).sort_index()

    kept.to_parquet(data / f"freq_table_{dataset}_sample.parquet", index=False)
    kept.to_csv(data / f"freq_table_{dataset}_sample.csv", index=False)

    keep_ids = set(kept.item_id)
    src = data / f"items_{dataset}.jsonl"
    out = data / f"items_{dataset}_sample.jsonl"
    n_written = 0
    with src.open() as fin, out.open("w") as fout:
        for line in fin:
            if line.strip() and json.loads(line)["item_id"] in keep_ids:
                fout.write(line)
                n_written += 1

    print(f"[{dataset}] kept {len(kept)}/{pool} -> {out.name} (items_written={n_written})")
    if n_written != len(kept):
        print(f"  WARNING: {len(kept) - n_written} kept ids missing from {src.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="wd_birthplace")
    ap.add_argument("--n", type=int, default=10000, help="number of items to sample")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sample(args.dataset, args.n, args.seed)


if __name__ == "__main__":
    main()
