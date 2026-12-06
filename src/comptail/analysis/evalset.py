"""The paper's evaluation set: 250 questions in each hop x pageview-decade cell, 15,500 in all."""

from __future__ import annotations

import argparse
import random
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from comptail.config import CENSUS_DIR, DATA_DIR

# The questions were drawn in two batches, the second topping up the cells the first left short.
DESIGN = DATA_DIR / "eval_runs/designs/comparison250/prefix_clean/seed0"
FILL = DATA_DIR / "eval_runs/designs/comparison250/prefix_clean_fill250/seed0"

# The first batch was drawn on 2022-2024 pageviews; every question is binned on 2022-01..2026-10.
CENSUS = CENSUS_DIR / "prefix_census/prefix_geomean.parquet"
DECADE_MAP = DESIGN / "rebin_pv202201_202610.csv"

HOPS = list(range(2, 13))
DECADES = [f"d{k}" for k in range(2, 8)]
TAIL = DECADES[:2]
CELL_SIZE = 250
# The 10^7 cells at 9-12 hops are empty: almost no question that deep is that popular.
DEEPEST_D7 = 8


def build_decade_map() -> pd.DataFrame:
    """Look every first-batch question up in the 2022-2026 census and record its new decade."""
    drawn = pd.read_csv(DESIGN / "items.csv", usecols=["item_id", "hops", "bucket", "pv_geomean"])
    census = pd.read_parquet(CENSUS, columns=["question", "pv_geomean", "bucket"])
    drawn["question"] = drawn.item_id.map(lambda h: np.uint64(int(h, 16)))
    m = drawn.rename(columns={"bucket": "bucket_frozen", "pv_geomean": "pv_frozen"}).merge(
        census, on="question", how="left", validate="one_to_one")
    m["bucket"] = ("d" + m.bucket.astype("Int64").astype(str)).where(m.bucket.notna())
    m["status"] = np.select(
        [m.pv_geomean.isna(), m.bucket.str[1:].astype(float) < int(DECADES[0][1:]),
         (m.hops > DEEPEST_D7) & m.bucket.eq("d7")],
        ["not_in_census", "below_window", "deep_d7_empty"], "kept")
    out = m[["item_id", "hops", "bucket_frozen", "pv_frozen", "bucket", "pv_geomean", "status"]]
    out.to_csv(DECADE_MAP, index=False)
    return out


def cap_cells(questions: pd.DataFrame, cap: int = CELL_SIZE) -> pd.DataFrame:
    """Keep a seeded random `cap` questions from every hops x decade cell that holds more."""
    keep = []
    for (hops, bucket), cell in questions.groupby(["hops", "bucket"], sort=True):
        ids = sorted(cell.item_id)
        if len(ids) > cap:
            ids = random.Random(f"cap:0:{hops}:{bucket}").sample(ids, cap)
        keep.extend(ids)
    return questions[questions.item_id.isin(set(keep))].reset_index(drop=True)


@cache
def questions() -> pd.DataFrame:
    """The 15,500 questions, indexed by item_id, with their decade and pageview geometric mean."""
    decades = (pd.read_csv(DECADE_MAP, dtype={"item_id": str}) if DECADE_MAP.exists()
               else build_decade_map())
    first = decades[decades.status == "kept"][["item_id", "hops", "bucket", "pv_geomean"]]
    second = pd.read_csv(FILL / "items.csv", usecols=["item_id", "hops", "bucket", "pv_geomean"],
                         dtype={"item_id": str})
    assert not second.item_id.isin(first.item_id).any() and second.bucket.isin(DECADES).all()
    both = cap_cells(pd.concat([first, second], ignore_index=True))
    return both.set_index("item_id")[["bucket", "pv_geomean"]]


def drawn_items(columns: list[str]) -> pd.DataFrame:
    """The given columns of items.csv from both batches, before re-binning and capping."""
    return pd.concat([pd.read_csv(d / "items.csv", usecols=columns, dtype={"item_id": str})
                      for d in (DESIGN, FILL)], ignore_index=True)


def restrict(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the rows whose question is in the evaluation set and give them its decade."""
    q = questions()
    out = df[df.item_id.isin(q.index)].copy()
    out["bucket"] = out.item_id.map(q.bucket)
    if "pv_geomean" in out:
        out["pv_geomean"] = out.item_id.map(q.pv_geomean)
    return out


def run_files(run: str | Path, pattern: str) -> list[Path]:
    """Files matching `pattern` in a run's directory under the first batch and then the second."""
    run = Path(run)
    run = run.relative_to(DESIGN) if run.is_absolute() else run
    return [path for design in (DESIGN, FILL) if (design / run).exists()
            for path in sorted((design / run).glob(pattern))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["rebin", "cells"],
                        help="rebin: rebuild the decade map from the census; cells: print counts")
    args = parser.parse_args()
    if args.command == "rebin":
        m = build_decade_map()
        print(m.status.value_counts().to_string())
        return
    cells = questions().join(drawn_items(["item_id", "hops"]).set_index("item_id"))
    print(f"{len(cells)} questions")
    print(pd.crosstab(cells.hops, cells.bucket).to_string())


if __name__ == "__main__":
    main()
