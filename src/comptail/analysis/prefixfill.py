"""Top up every evaluation cell left short after re-binning on 2022-2026 pageviews to 250."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from comptail.analysis.prefixdesign import draw_bucket, materialize
from comptail.config import DATA_DIR

DESIGNS = DATA_DIR / "eval_runs/designs/comparison250"
BASE = DESIGNS / "prefix_clean/seed0"
FRESH = DESIGNS / "prefix_clean_pv202610/seed0"
OUT = DESIGNS / "prefix_clean_fill250/seed0"
WINDOW = "202201-202610"
CAP = 250
SEED = 0
COLUMNS = ["item_id", "chain", "hops", "bucket", "source_item", "native", "pv_geomean",
           "n_bucket_split", "k_bucket_split", "pi_item", "split", "pi_split", "source_split",
           "window", "cell_before", "cell_need"]


def deficits(base: Path = BASE, fresh: Path = FRESH) -> pd.DataFrame:
    """Each census cell's kept base count after re-binning, against the cap it is owed."""
    kept = pd.read_csv(base / f"rebin_pv{WINDOW.replace('-', '_')}.csv")
    kept = kept[kept.status == "kept"]
    have = kept.groupby(["hops", "bucket"]).size().rename("before")
    # A cell is owed the cap only where the census holds that many, so the fresh draw is full.
    owed = pd.read_csv(fresh / "items.csv").groupby(["hops", "bucket"]).size().rename("census_draw")
    cells = pd.concat([have, owed], axis=1).fillna(0).astype(int)
    cells["need"] = (CAP - cells.before).clip(lower=0).where(cells.census_draw >= CAP, 0)
    return cells


def draw(base: Path = BASE, fresh: Path = FRESH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Draw each short cell's shortfall from the fresh census draw, reusing no base question."""
    cells = deficits(base, fresh)
    taken = set(pd.read_csv(base / "items.csv", dtype={"item_id": str}).item_id)
    pool = pd.read_csv(fresh / "items.csv", dtype={"item_id": str})
    pool = pool[~pool.item_id.isin(taken)].rename(columns={"chain": "split"})
    frames = []
    for (hops, bucket), cell in cells[cells.need > 0].iterrows():
        cand = pool[(pool.hops == hops) & (pool.bucket == bucket)].reset_index(drop=True)
        cand = cand.drop(columns=["n_bucket_split", "k_bucket_split", "pi_item"])
        if len(cand) < cell.need:
            raise SystemExit(f"{hops}-hop {bucket}: {len(cand)} candidates for {cell.need}")
        got = draw_bucket(cand, int(cell.need), SEED, int(hops), bucket)
        got["cell_before"], got["cell_need"] = int(cell.before), int(cell.need)
        frames.append(got)
    fill = pd.concat(frames, ignore_index=True)
    fill["chain"] = fill.split
    fill["pi_split"] = 1.0
    fill["source_split"] = fill.source_item.str.rsplit("-", n=1).str[0]
    fill["window"] = WINDOW
    assert fill.item_id.is_unique and not fill.item_id.isin(taken).any()
    return fill[COLUMNS].sort_values(["hops", "bucket", "item_id"]).reset_index(drop=True), cells


def build(out: Path = OUT) -> Path:
    """Freeze the fill bundle, refusing to touch one that already exists."""
    if (out / "items.csv").exists():
        raise SystemExit(f"Fill bundle already frozen: {out}")
    fill, cells = draw()
    out.mkdir(parents=True, exist_ok=True)
    materialize(fill, out)
    fill.to_csv(out / "items.csv", index=False)
    drawn = fill.groupby(["hops", "bucket"]).size()
    cells["fill"] = drawn.reindex(cells.index).fillna(0).astype(int)
    cells["after"] = cells.before + cells.fill
    cells.to_csv(out / "cells.csv")
    (out / "design.json").write_text(json.dumps({
        "kind": "bucket", "variant": "prefix_fill",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base": str(BASE.relative_to(DATA_DIR.parent)),
        "candidates": str(FRESH.relative_to(DATA_DIR.parent)),
        "window": WINDOW, "cap": CAP, "seed": SEED,
        "sampling": "For each hop x decade cell whose re-binned base count (status kept in the "
                    "base's rebin map) is under the cap and whose census holds the cap, draw the "
                    "shortfall from the fresh 202201-202610 census draw, excluding every base "
                    "item_id, balanced across chains and uniform within chain "
                    "(prefixdesign.draw_bucket); base questions are neither changed nor re-run.",
        "questions": len(fill), "prefix_questions": int((~fill.native).sum()),
        "base_items_sha256": hashlib.sha256((BASE / "items.csv").read_bytes()).hexdigest(),
    }, indent=2))
    print(cells[cells.need > 0].to_string())
    print(f"{len(fill)} fill questions over {fill.split.nunique()} chains -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["plan", "build"])
    args = ap.parse_args()
    if args.command == "plan":
        cells = deficits()
        print(cells[cells.need > 0].to_string())
        print(f"total need {cells.need.sum()}")
    else:
        build()


if __name__ == "__main__":
    main()
