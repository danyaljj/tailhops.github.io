#!/usr/bin/env python3
"""Filter items to the long-tail-answer / non-long-tail-head region.

Keep entries where the answer entity is on the long tail (rare) but the head
entity is not:

    f_answer <= p25(f_answer)   AND   f_head > p25(f_head)

Percentiles are computed per-dataset over its own frequency table. Outputs a
filtered freq table (parquet + csv) and a filtered items jsonl, keyed on
item_id, plus a printed summary.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

DATA = Path("data")
DATASETS = ["2wiki", "musique"]
Q = 0.25


def filter_dataset(ds: str) -> None:
    freq = pd.read_parquet(DATA / f"freq_table_{ds}.parquet")

    ans_p25 = freq.f_answer.quantile(Q)
    head_p25 = freq.f_head.quantile(Q)
    mask = (freq.f_answer <= ans_p25) & (freq.f_head > head_p25)
    kept = freq[mask].copy()

    kept.to_parquet(DATA / f"freq_table_{ds}_longtail.parquet", index=False)
    kept.to_csv(DATA / f"freq_table_{ds}_longtail.csv", index=False)

    keep_ids = set(kept.item_id)
    src = DATA / f"items_{ds}.jsonl"
    out = DATA / f"items_{ds}_longtail.jsonl"
    n_written = 0
    with src.open() as fin, out.open("w") as fout:
        for line in fin:
            if not line.strip():
                continue
            if json.loads(line)["item_id"] in keep_ids:
                fout.write(line)
                n_written += 1

    print(
        f"{ds:8s} n={len(freq):5d}  "
        f"f_answer<=p25({ans_p25:.0f}) & f_head>p25({head_p25:.0f})  "
        f"-> kept={len(kept):4d} ({len(kept)/len(freq):5.1%})  "
        f"items_written={n_written}"
    )
    if n_written != len(kept):
        print(f"  WARNING: {len(kept) - n_written} kept ids missing from {src.name}")


def main() -> None:
    for ds in DATASETS:
        filter_dataset(ds)


if __name__ == "__main__":
    main()
