#!/usr/bin/env python3
"""Select a factorial scenario subset from the candidate pool.

Splits each of ``pv_head / pv_bridge / pv_answer`` into tail vs dense and samples
~uniformly across the 8 scenario cells (``ttt``..``ddd``), so every entity role is
observed at both tail and dense and the axes are decorrelated as far as the pool
allows. This is what lets the multi-axis regression attribute an accuracy discount
to the answer vs the bridge vs the head. Reads the pageview table (the rareness
axis only) and writes a scenario-tagged freq table + the matching items jsonl.

Run:
    python scripts/stratify_by_popularity.py --dataset wd_birthplace

Outputs: freq_table_{ds}_stratified.{parquet,csv} (with lvl_*/scenario columns),
items_{ds}_stratified.jsonl.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from comptail.analysis.stratification import (
    all_scenarios,
    assign_scenarios,
    axis_correlations,
    scenario_counts,
    stratified_sample,
)
from comptail.config import DATA_DIR


def _print_cells(label: str, df: pd.DataFrame) -> None:
    counts = scenario_counts(df)
    bars = "  ".join(f"{code}:{counts[code]}" for code in all_scenarios())
    print(f"  {label:7s} (h,b,a  t=tail d=dense): {bars}")


def stratify(dataset: str, per_cell: int | None, target: int, seed: int) -> None:
    data = Path(DATA_DIR)
    freq = pd.read_parquet(data / f"freq_table_{dataset}.parquet")

    print(f"[{dataset}] pool n={len(freq)}; factorial on pv_head x pv_bridge x pv_answer "
          f"(per_cell={per_cell or target // 8}, seed={seed})")
    corr = axis_correlations(freq)
    print("  log-popularity axis correlations (want low off-diagonal):")
    print("    " + corr.round(2).to_string().replace("\n", "\n    "))
    _print_cells("before", assign_scenarios(freq))

    kept = stratified_sample(freq, per_cell=per_cell, target=target, seed=seed)
    _print_cells("after", kept)

    kept.to_parquet(data / f"freq_table_{dataset}_stratified.parquet", index=False)
    kept.to_csv(data / f"freq_table_{dataset}_stratified.csv", index=False)

    keep_ids = set(kept.item_id)
    src = data / f"items_{dataset}.jsonl"
    out = data / f"items_{dataset}_stratified.jsonl"
    n_written = 0
    with src.open() as fin, out.open("w") as fout:
        for line in fin:
            if line.strip() and json.loads(line)["item_id"] in keep_ids:
                fout.write(line)
                n_written += 1

    print(f"[{dataset}] kept {len(kept)}/{len(freq)} -> {out.name} "
          f"(items_written={n_written})")
    if n_written != len(kept):
        print(f"  WARNING: {len(kept) - n_written} kept ids missing from {src.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="wd_birthplace")
    ap.add_argument("--per-cell", type=int, default=None,
                    help="cap rows per scenario cell (default: target // 8)")
    ap.add_argument("--target", type=int, default=2000, help="total target when --per-cell unset")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    stratify(args.dataset, args.per_cell, args.target, args.seed)


if __name__ == "__main__":
    main()
