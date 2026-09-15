"""Decade-bucketed eval design: per hop, split `pv_geomean` into fixed powers-of-ten buckets
(`d2` = 10^2..10^3 views, ...) spanning whatever range the corpus actually has, plus a `zero`
bucket for a head the closed pageview window never counted, and fill each bucket's flat item
budget by drawing evenly across every eligible split — Daniel's sampling method, frozen into a
portable bundle the same shape `popdesign.py` builds (reused here rather than re-derived:
`eligible_counts`, `select_splits`, `allocate`, `write_bundle`, `scored`, `split_balanced`,
`check`, `head_column`, `ZERO`).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from comptail.analysis.popdesign import (
    ZERO,
    _git_state,
    allocate,
    check,
    eligible_counts,
    frozen_ids,
    head_column,
    scored,
    select_splits,
    split_balanced,
    write_bundle,
)
from comptail.config import CLOSED_BOOK, model_tag
from comptail.data.paths import freq_table_path
from comptail.eval.sample_design import SplitDesign, SweepManifest, dump_manifest, manifest_path
from comptail.freq.pvtable import geomean_freq

DEFAULT_ROOT = "data/eval_runs/designs/decadebucket"
DEFAULT_ITEMS_PER_HOP = 500
DEFAULT_SPLITS_PER_HOP = 50
DEFAULT_MIN_ITEMS = 100
DEFAULT_PER_TASK = 8
RUNBOOK = Path(__file__).with_name("bucketdesign_RUNBOOK.md")
ITEM_COLUMNS = [
    "item_id", "split", "hops", "bucket", "pv_geomean",
    "n_bucket_split", "k_bucket_split", "pi_item", "pi_split",
]
_DESIGN_FILES = ("manifest.json", "design.json", "items.csv", "RUNBOOK.md", "splits_all.txt")


def pooled_geomean(chosen: list[str]) -> pd.DataFrame:
    """Every chosen split's frozen items with their `pv_geomean` and whether the head was never
    counted in the closed pageview window, one row per item, `split`-tagged.
    """
    frames = []
    for split in chosen:
        freq = pd.read_csv(freq_table_path(split))
        freq = freq[freq.item_id.isin(frozen_ids(split))].copy()
        freq["pv_geomean"] = geomean_freq(freq)
        col = head_column(freq)
        freq["zero_head"] = freq[col] == 0 if col is not None else False
        freq["split"] = split
        frames.append(freq[["item_id", "split", "pv_geomean", "zero_head"]])
    return pd.concat(frames, ignore_index=True)


def decade_strata(pooled_by_hop: dict[int, pd.DataFrame]) -> list[str]:
    """The fixed, corpus-wide bucket set: `zero` plus every whole `pv_geomean` decade actually
    observed across every hop (`d2` = 10^2..10^3 views), lowest to highest — steps (1) and (2) of
    the method, done once so every hop reads the same absolute popularity scale.
    """
    nonzero = pd.concat([df.loc[~df.zero_head, "pv_geomean"] for df in pooled_by_hop.values()])
    logs = np.log10(nonzero.clip(lower=1.0))
    lo, hi = int(np.floor(logs.min())), int(np.floor(logs.max()))
    return [ZERO] + [f"d{d}" for d in range(lo, hi + 1)]


def assign_stratum(pool: pd.DataFrame) -> pd.DataFrame:
    """Tag every item with its fixed decade bucket, `zero` overriding a head never counted."""
    out = pool.copy()
    out["bucket"] = "d" + np.floor(np.log10(out.pv_geomean.clip(lower=1.0))).astype(int).astype(
        str
    )
    out.loc[out.zero_head, "bucket"] = ZERO
    return out


def draw_bucket(
    bucket_df: pd.DataFrame, budget: int, seed: int, hops: int, bucket: str
) -> pd.DataFrame:
    """Step (4): split `budget` as evenly as possible over the splits present in this bucket, and
    draw that many item_ids uniformly at random from each, seeded off (hop, bucket).
    """
    rng = random.Random(f"{seed}:{hops}:{bucket}")
    avail = bucket_df.groupby("split").size().to_dict()
    quota = allocate(avail, budget)
    picked = {
        i for split, k in quota.items()
        for i in rng.sample(sorted(bucket_df.loc[bucket_df.split == split, "item_id"]), k)
    }
    out = bucket_df[bucket_df.item_id.isin(picked)].copy()
    out["n_bucket_split"] = out.split.map(avail)
    out["k_bucket_split"] = out.split.map(quota)
    out["pi_item"] = out.k_bucket_split / out.n_bucket_split
    return out


def _clear_design(design_dir: Path) -> None:
    if (design_dir / "results").exists():
        raise SystemExit(f"{design_dir}/results exists; move it away before redrawing this design")
    for name in _DESIGN_FILES:
        (design_dir / name).unlink(missing_ok=True)
    for sub in ("data", "item_ids"):
        shutil.rmtree(design_dir / sub, ignore_errors=True)


def build(
    seed: int, items_per_hop: int, splits_per_hop: int, min_items: int, root: Path | str,
    *, force: bool = False,
) -> Path:
    """Freeze a decade-bucketed design and its portable bundle under `root`."""
    path = manifest_path(seed, root)
    design_dir = path.parent
    if path.exists():
        if not force:
            raise SystemExit(f"{design_dir} already holds a frozen design; --force redraws it")
        _clear_design(design_dir)

    counts, skipped = eligible_counts()
    plans = select_splits(counts, seed, splits_per_hop, min_items)
    pooled_by_hop = {p.hops: pooled_geomean(p.chosen) for p in plans if p.chosen}
    strata = decade_strata(pooled_by_hop)
    budget = items_per_hop // len(strata)
    frames, designs = [], []
    hop_meta: dict[str, dict] = {}
    for plan in plans:
        if not plan.chosen:
            continue
        pool = assign_stratum(pooled_by_hop[plan.hops])
        drawn_hop = [
            draw_bucket(pool[pool.bucket == s], budget, seed, plan.hops, s) for s in strata
        ]
        drawn = pd.concat(drawn_hop, ignore_index=True)
        drawn["hops"] = plan.hops
        drawn["pi_split"] = plan.pi_split
        frames.append(drawn)
        for split, g in drawn.groupby("split"):
            designs.append(SplitDesign(split, plan.hops, len(g), sorted(g.item_id)))
        hop_meta[str(plan.hops)] = {
            "eligible": len(plan.eligible), "chosen": len(plan.chosen), "census": plan.census,
            "pi_split": plan.pi_split, "items": len(drawn),
            "per_bucket": {s: int((drawn.bucket == s).sum()) for s in strata},
        }

    manifest = SweepManifest(
        seed=seed, per_hop=splits_per_hop,
        n_items=max((d.n_sampled for d in designs), default=0),
        min_items=min_items, splits=designs,
    )
    dump_manifest(manifest, path)
    items = pd.concat(frames, ignore_index=True)[ITEM_COLUMNS]
    items.to_csv(design_dir / "items.csv", index=False)
    write_bundle(designs, design_dir / "data")
    meta = {
        "kind": "bucket",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code": _git_state(),
        "params": {
            "seed": seed, "items_per_hop": items_per_hop, "n_buckets": len(strata),
            "budget_per_bucket": budget,
            "splits_per_hop": splits_per_hop, "min_items": min_items,
        },
        "axis": "pv_geomean over each pool's frozen freq_table.csv, split into fixed powers-of-"
                f"ten buckets ({', '.join(strata)}) spanning the corpus's own observed range",
        "hops": hop_meta,
        "skipped_pools": skipped,
    }
    (design_dir / "design.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if RUNBOOK.exists():
        shutil.copyfile(RUNBOOK, design_dir / "RUNBOOK.md")
    _print_design(items, hop_meta, skipped, design_dir, strata)
    return design_dir


def _print_design(
    items: pd.DataFrame, hop_meta: dict, skipped: list[str], design_dir: Path, strata: list[str]
) -> None:
    for hops, h in sorted(hop_meta.items(), key=lambda kv: int(kv[0])):
        tag = "census" if h["census"] else f"drawn, pi_split={h['pi_split']:.2f}"
        buckets = " ".join(f"{s}={h['per_bucket'][s]}" for s in strata)
        print(f"  {hops:>2}-hop: {h['chosen']}/{h['eligible']} splits ({tag}), "
              f"{h['items']} items [{buckets}]")
    if skipped:
        print(f"\nskipped {len(skipped)} pools with no freq table or a disagreeing hop dir")
    print(f"\n{len(items)} items over {items.split.nunique()} splits, "
          f"{len(strata)} buckets ({', '.join(strata)}) -> {design_dir}")


def report(design_dir: Path, model: str, efforts: list[str], condition: str) -> None:
    """Per rung and hop, raw and split-balanced accuracy, plus per-bucket split-balanced
    accuracy.
    """
    summary, cells = [], []
    for effort in efforts:
        df = scored(design_dir, model, effort, condition)
        if df.empty:
            print(f"[{effort}] nothing scored under {design_dir}/results for {model}")
            continue
        for hops, g in df.groupby("hops"):
            bal, se, k = split_balanced(g)
            summary.append({
                "effort": effort, "hops": hops, "splits": k, "items": len(g),
                "raw": g.correct_full.mean(), "balanced": bal, "balanced_se": se,
            })
            for bucket, c in g.groupby("bucket"):
                bbal, bse, bk = split_balanced(c)
                cells.append({
                    "effort": effort, "hops": hops, "bucket": bucket, "n": len(c),
                    "raw": c.correct_full.mean(), "balanced": bbal, "balanced_se": bse,
                })
        s = pd.DataFrame([r for r in summary if r["effort"] == effort])
        print(f"\n=== {model}  {condition}  effort={effort} ===")
        print(s.drop(columns="effort").round(3).to_string(index=False))
        c = pd.DataFrame([r for r in cells if r["effort"] == effort])
        grid = c.pivot(index="hops", columns="bucket", values="balanced")
        print("\nsplit-balanced accuracy per popularity bucket (10^N-10^(N+1) views):")
        print(grid[sorted(grid.columns, key=lambda x: (x != ZERO, x))].round(3).to_string())
    if not summary:
        return
    out = design_dir / "reports"
    out.mkdir(exist_ok=True)
    tag = f"{model_tag(model)}__{condition}"
    pd.DataFrame(summary).to_csv(out / f"summary__{tag}.csv", index=False)
    pd.DataFrame(cells).to_csv(out / f"cells__{tag}.csv", index=False)
    print(f"\nwrote {out}/summary__{tag}.csv and cells__{tag}.csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("design", help="freeze a design and its bundle (home cluster only)")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--items-per-hop", type=int, default=DEFAULT_ITEMS_PER_HOP)
    d.add_argument("--splits-per-hop", type=int, default=DEFAULT_SPLITS_PER_HOP)
    d.add_argument("--min-items", type=int, default=DEFAULT_MIN_ITEMS)
    d.add_argument("--root", default=DEFAULT_ROOT)
    d.add_argument("--force", action="store_true", help="redraw an existing design with no results")

    c = sub.add_parser("check", help="verify a bundle against this checkout (any cluster)")
    c.add_argument("--design-dir", required=True)
    c.add_argument("--per-task", type=int, default=DEFAULT_PER_TASK)

    r = sub.add_parser("report", help="weighted per-hop accuracy from a bundle's results")
    r.add_argument("--design-dir", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--efforts", nargs="+", default=["none", "low", "medium", "high"])
    r.add_argument("--condition", default=CLOSED_BOOK)

    args = ap.parse_args()
    if args.cmd == "design":
        build(
            args.seed, args.items_per_hop, args.splits_per_hop, args.min_items, args.root,
            force=args.force,
        )
    elif args.cmd == "check":
        raise SystemExit(0 if check(Path(args.design_dir), args.per_task) else 1)
    else:
        report(Path(args.design_dir), args.model, args.efforts, args.condition)


if __name__ == "__main__":
    main()
