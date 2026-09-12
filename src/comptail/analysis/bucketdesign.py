"""Percentile-bucketed eval design: per hop, trim `pv_geomean` to its [lo, hi] percentile range,
split that range into `n` uniform log-space buckets, and fill each bucket's flat item budget by
drawing evenly across every eligible split — Daniel's sampling method, frozen into a portable
bundle the same shape `popdesign.py` builds (reused here rather than re-derived: `eligible_counts`,
`select_splits`, `allocate`, `write_bundle`, `scored`, `split_balanced`, `check`).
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
    _git_state,
    allocate,
    check,
    eligible_counts,
    frozen_ids,
    scored,
    select_splits,
    split_balanced,
    write_bundle,
)
from comptail.config import CLOSED_BOOK, model_tag
from comptail.data.paths import freq_table_path
from comptail.eval.sample_design import SplitDesign, SweepManifest, dump_manifest, manifest_path
from comptail.freq.pvtable import geomean_freq

DEFAULT_ROOT = "data/eval_designs/bucket"
DEFAULT_ITEMS_PER_HOP = 500
DEFAULT_N_BUCKETS = 5
DEFAULT_LO_PCT = 2.0
DEFAULT_HI_PCT = 98.0
DEFAULT_SPLITS_PER_HOP = 50
DEFAULT_MIN_ITEMS = 100
DEFAULT_PER_TASK = 8
RUNBOOK = Path(__file__).with_name("bucketdesign_RUNBOOK.md")
ITEM_COLUMNS = [
    "item_id", "split", "hops", "bucket", "pv_geomean", "log_pv",
    "n_bucket_split", "k_bucket_split", "pi_item", "pi_split",
]
_DESIGN_FILES = ("manifest.json", "design.json", "items.csv", "RUNBOOK.md", "splits_all.txt")


def pooled_geomean(chosen: list[str]) -> pd.DataFrame:
    """Every chosen split's frozen items with their `pv_geomean`, one row per item, `split`-tagged.
    """
    frames = []
    for split in chosen:
        freq = pd.read_csv(freq_table_path(split))
        freq = freq[freq.item_id.isin(frozen_ids(split))].copy()
        freq["pv_geomean"] = geomean_freq(freq)
        freq["split"] = split
        frames.append(freq[["item_id", "split", "pv_geomean"]])
    return pd.concat(frames, ignore_index=True)


def bucket_edges(log_pv: pd.Series, n: int, lo_pct: float, hi_pct: float) -> np.ndarray:
    """`n+1` edges splitting the [lo_pct, hi_pct] percentile range of `log_pv` uniformly in log
    space — step (1) and (2) of the method.
    """
    lo, hi = np.percentile(log_pv, [lo_pct, hi_pct])
    return np.linspace(lo, hi, n + 1)


def draw_bucket(
    bucket_df: pd.DataFrame, budget: int, seed: int, hops: int, bucket: int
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
    seed: int, items_per_hop: int, n_buckets: int, lo_pct: float, hi_pct: float,
    splits_per_hop: int, min_items: int, root: Path | str, *, force: bool = False,
) -> Path:
    """Freeze a percentile-bucketed design and its portable bundle under `root`."""
    path = manifest_path(seed, root)
    design_dir = path.parent
    if path.exists():
        if not force:
            raise SystemExit(f"{design_dir} already holds a frozen design; --force redraws it")
        _clear_design(design_dir)

    counts, skipped = eligible_counts()
    plans = select_splits(counts, seed, splits_per_hop, min_items)
    budget = items_per_hop // n_buckets
    frames, designs = [], []
    hop_meta: dict[str, dict] = {}
    for plan in plans:
        if not plan.chosen:
            continue
        pool = pooled_geomean(plan.chosen)
        pool["log_pv"] = np.log10(pool.pv_geomean.clip(lower=1.0))
        edges = bucket_edges(pool.log_pv, n_buckets, lo_pct, hi_pct)
        trimmed = pool[(pool.log_pv >= edges[0]) & (pool.log_pv <= edges[-1])].copy()
        trimmed["bucket"] = np.clip(
            np.digitize(trimmed.log_pv, edges[1:-1], right=True), 0, n_buckets - 1
        )
        drawn_hop = [
            draw_bucket(trimmed[trimmed.bucket == b], budget, seed, plan.hops, b)
            for b in range(n_buckets)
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
            "edges": edges.tolist(),
            "per_bucket": {int(b): int((drawn.bucket == b).sum()) for b in range(n_buckets)},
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
            "seed": seed, "items_per_hop": items_per_hop, "n_buckets": n_buckets,
            "lo_pct": lo_pct, "hi_pct": hi_pct, "budget_per_bucket": budget,
            "splits_per_hop": splits_per_hop, "min_items": min_items,
        },
        "axis": "pv_geomean over each pool's frozen freq_table.csv, trimmed to "
                f"[{lo_pct}, {hi_pct}] percentile then split into {n_buckets} uniform log-space "
                "buckets",
        "hops": hop_meta,
        "skipped_pools": skipped,
    }
    (design_dir / "design.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if RUNBOOK.exists():
        shutil.copyfile(RUNBOOK, design_dir / "RUNBOOK.md")
    _print_design(items, hop_meta, skipped, design_dir, n_buckets)
    return design_dir


def _print_design(
    items: pd.DataFrame, hop_meta: dict, skipped: list[str], design_dir: Path, n_buckets: int
) -> None:
    for hops, h in sorted(hop_meta.items(), key=lambda kv: int(kv[0])):
        tag = "census" if h["census"] else f"drawn, pi_split={h['pi_split']:.2f}"
        buckets = " ".join(f"b{b}={h['per_bucket'][b]}" for b in range(n_buckets))
        print(f"  {hops:>2}-hop: {h['chosen']}/{h['eligible']} splits ({tag}), "
              f"{h['items']} items [{buckets}]")
    if skipped:
        print(f"\nskipped {len(skipped)} pools with no freq table or a disagreeing hop dir")
    print(f"\n{len(items)} items over {items.split.nunique()} splits -> {design_dir}")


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
        print("\nsplit-balanced accuracy per popularity bucket (0=rarest):")
        print(grid.round(3).to_string())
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
    d.add_argument("--n-buckets", type=int, default=DEFAULT_N_BUCKETS)
    d.add_argument("--lo-pct", type=float, default=DEFAULT_LO_PCT)
    d.add_argument("--hi-pct", type=float, default=DEFAULT_HI_PCT)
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
            args.seed, args.items_per_hop, args.n_buckets, args.lo_pct, args.hi_pct,
            args.splits_per_hop, args.min_items, args.root, force=args.force,
        )
    elif args.cmd == "check":
        raise SystemExit(0 if check(Path(args.design_dir), args.per_task) else 1)
    else:
        report(Path(args.design_dir), args.model, args.efforts, args.condition)


if __name__ == "__main__":
    main()
