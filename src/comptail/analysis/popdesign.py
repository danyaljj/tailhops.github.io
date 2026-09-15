"""Popularity-stratified eval design: many splits per hop, items drawn flat over decades of
`pv_geomean` with recorded inclusion probabilities, frozen into a bundle any cluster can run (the
runbook is `popdesign_RUNBOOK.md` beside this file).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from comptail.analysis.stats import wilson
from comptail.config import CLOSED_BOOK, ROOT, model_tag
from comptail.data import load_pool_items
from comptail.data.naming import hop_dir
from comptail.data.paths import freq_table_path, items_path, results_dir
from comptail.eval.sample_design import (
    SplitDesign,
    SweepManifest,
    dump_manifest,
    load_manifest,
    manifest_path,
    pool_counts_by_hop,
)
from comptail.freq.pvtable import geomean_freq

DEFAULT_ROOT = "data/eval_runs/designs/popstrat"
DEFAULT_SPLITS_PER_HOP = 50
DEFAULT_ITEMS_PER_HOP = 2000
DEFAULT_MIN_ITEMS = 100
DEFAULT_PER_TASK = 8
DEFAULT_MIN_CELL = 30
ZERO = "zero"
RUNBOOK = Path(__file__).with_name("popdesign_RUNBOOK.md")
ITEM_COLUMNS = [
    "item_id", "split", "hops", "stratum", "decade", "pv_geomean",
    "pool_n", "n_stratum", "k_stratum", "pi_item", "pi_split",
]
# The files `build` owns inside a design directory, and so the only ones `--force` may remove.
_DESIGN_FILES = ("manifest.json", "design.json", "items.csv", "RUNBOOK.md", "splits_all.txt")


def head_column(freq: pd.DataFrame) -> str | None:
    """The head node's pageview column, `pv_node0` on an N-hop table, `pv_head` on a 2-hop one."""
    return next((c for c in ("pv_node0", "pv_head") if c in freq.columns), None)


def stratify(freq: pd.DataFrame) -> pd.DataFrame:
    """Add `pv_geomean`, its integer `decade`, and a `stratum` that is `d{decade}`, or `zero` for a
    head the closed pageview window never counted.
    """
    out = freq.assign(pv_geomean=geomean_freq(freq))
    out["decade"] = np.floor(np.log10(out.pv_geomean.clip(lower=1.0))).astype(int)
    out["stratum"] = "d" + out.decade.astype(str)
    if (col := head_column(out)) is not None:
        out.loc[out[col] == 0, "stratum"] = ZERO
    return out


def allocate(avail: dict[str, int], total: int) -> dict[str, int]:
    """Spread `total` draws as evenly as possible over the keys, capping each at what it holds and
    passing the surplus on to the larger ones.
    """
    left = min(total, sum(avail.values()))
    out: dict[str, int] = {}
    order = sorted(avail, key=lambda k: (avail[k], k))
    for i, key in enumerate(order):
        take = min(avail[key], left // (len(order) - i))
        out[key] = take
        left -= take
    return out


@dataclass
class HopPlan:
    hops: int
    eligible: list[str]
    chosen: list[str]

    @property
    def census(self) -> bool:
        return len(self.chosen) == len(self.eligible)

    @property
    def pi_split(self) -> float:
        return len(self.chosen) / len(self.eligible) if self.eligible else math.nan


def select_splits(
    counts: dict[int, dict[str, int]], seed: int, splits_per_hop: int, min_items: int
) -> list[HopPlan]:
    """Per hop, every pool of at least `min_items` items when there are at most `splits_per_hop`
    of them, else a seeded uniform draw of `splits_per_hop`.
    """
    rng = random.Random(seed)
    plans = []
    for hops in sorted(counts):
        eligible = sorted(p for p, n in counts[hops].items() if n >= min_items)
        chosen = (
            eligible if len(eligible) <= splits_per_hop
            else sorted(rng.sample(eligible, splits_per_hop))
        )
        plans.append(HopPlan(hops, eligible, chosen))
    return plans


def draw_split(split: str, pool: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Draw `n` of a stratified pool's items flat over its strata, seeded off the split name, each
    row carrying its stratum's pool size and within-split inclusion probability.
    """
    rng = random.Random(f"{seed}:{split}")
    groups = {s: sorted(g.item_id) for s, g in pool.groupby("stratum")}
    quota = allocate({s: len(ids) for s, ids in groups.items()}, n)
    picked = {i for s, ids in groups.items() for i in rng.sample(ids, quota[s])}
    out = pool[pool.item_id.isin(picked)].copy()
    out["split"] = split
    out["pool_n"] = len(pool)
    out["n_stratum"] = out.stratum.map({s: len(ids) for s, ids in groups.items()})
    out["k_stratum"] = out.stratum.map(quota)
    out["pi_item"] = out.k_stratum / out.n_stratum
    return out


def frozen_ids(split: str) -> set[str]:
    """Every item_id in a split's frozen items file, which a freq table can outlive by a rebuild."""
    with items_path(split).open(encoding="utf-8") as fh:
        return {json.loads(line)["item_id"] for line in fh if line.strip()}


def eligible_counts() -> tuple[dict[int, dict[str, int]], list[str]]:
    """Every linear pool that has a freq table and that this checkout files under the hop directory
    it sits in, plus the pools skipped for failing either.
    """
    kept: dict[int, dict[str, int]] = {}
    skipped = []
    for hops, pools in pool_counts_by_hop().items():
        for split, n in pools.items():
            if hop_dir(split) != f"{hops}-hop" or not freq_table_path(split).exists():
                skipped.append(split)
                continue
            kept.setdefault(hops, {})[split] = n
    return kept, sorted(skipped)


def write_bundle(designs: list[SplitDesign], data_root: Path) -> None:
    """Copy each split's sampled item lines verbatim into a data tree of the bundle's own, so a
    sweep pointed at it reads nothing else.
    """
    for d in designs:
        keep = set(d.item_ids)
        dst = items_path(d.split, create=True, root=data_root)
        src = items_path(d.split)
        with src.open(encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
            for line in fin:
                if line.strip() and json.loads(line)["item_id"] in keep:
                    fout.write(line)


def _git_state() -> dict[str, object]:
    """The checkout's commit and whether it had uncommitted changes, so a bundle names the code
    that drew it.
    """
    try:
        run = lambda *a: subprocess.run(  # noqa: E731
            ["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True
        ).stdout.strip()
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _clear_design(design_dir: Path) -> None:
    """Remove a design's own files so `--force` can redraw it, refusing if any results sit beside
    them.
    """
    if (design_dir / "results").exists():
        raise SystemExit(f"{design_dir}/results exists; move it away before redrawing this design")
    for name in _DESIGN_FILES:
        (design_dir / name).unlink(missing_ok=True)
    for pattern in ("splits_*hop.txt",):
        for p in design_dir.glob(pattern):
            p.unlink()
    for sub in ("data", "item_ids"):
        shutil.rmtree(design_dir / sub, ignore_errors=True)


def build(
    seed: int, splits_per_hop: int, items_per_hop: int, min_items: int, root: Path | str,
    *, force: bool = False,
) -> Path:
    """Freeze a design and its portable bundle under `root`, refusing to overwrite a frozen one
    unless `force`.
    """
    path = manifest_path(seed, root)
    design_dir = path.parent
    if path.exists():
        if not force:
            raise SystemExit(f"{design_dir} already holds a frozen design; --force redraws it")
        _clear_design(design_dir)

    counts, skipped = eligible_counts()
    plans = select_splits(counts, seed, splits_per_hop, min_items)
    frames, designs = [], []
    split_meta: dict[str, dict] = {}
    hop_meta: dict[str, dict] = {}
    for plan in plans:
        if not plan.chosen:
            continue
        pools = {}
        for split in plan.chosen:
            freq = pd.read_csv(freq_table_path(split))
            pools[split] = stratify(freq[freq.item_id.isin(frozen_ids(split))])
        budget = allocate({s: len(p) for s, p in pools.items()}, items_per_hop)
        for split, pool in pools.items():
            drawn = draw_split(split, pool, budget[split], seed)
            drawn = drawn.assign(hops=plan.hops, pi_split=plan.pi_split)
            frames.append(drawn)
            designs.append(SplitDesign(split, plan.hops, len(drawn), sorted(drawn.item_id)))
            n_by, k_by = pool.stratum.value_counts(), drawn.stratum.value_counts()
            split_meta[split] = {
                "hops": plan.hops, "pool_n": len(pool), "n_sampled": len(drawn),
                "strata": {s: [int(n_by[s]), int(k_by.get(s, 0))] for s in sorted(n_by.index)},
            }
        hop_meta[str(plan.hops)] = {
            "eligible": len(plan.eligible), "chosen": len(plan.chosen), "census": plan.census,
            "pi_split": plan.pi_split, "items": int(sum(budget.values())),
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
        "kind": "popstrat",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code": _git_state(),
        "params": {
            "seed": seed, "splits_per_hop": splits_per_hop, "items_per_hop": items_per_hop,
            "min_items": min_items,
        },
        "axis": "pv_geomean over each pool's frozen freq_table.csv, decades of log10",
        "estimand": "split-balanced: every split in a hop weighs the same, items within a split "
                    "are weighted back to that split's own popularity distribution",
        "hops": hop_meta,
        "splits": split_meta,
        "skipped_pools": skipped,
    }
    (design_dir / "design.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    shutil.copyfile(RUNBOOK, design_dir / "RUNBOOK.md")
    _print_design(items, hop_meta, skipped, design_dir)
    return design_dir


def _print_design(
    items: pd.DataFrame, hop_meta: dict, skipped: list[str], design_dir: Path
) -> None:
    for hops, h in hop_meta.items():
        tag = "census" if h["census"] else f"drawn, pi_split={h['pi_split']:.2f}"
        print(f"  {hops:>2}-hop: {h['chosen']}/{h['eligible']} splits ({tag}), {h['items']} items")
    grid = pd.crosstab(items.hops, items.stratum)
    print("\nitems per stratum (d{k} = 10^k..10^(k+1) views, zero = head never counted):")
    print(grid[sorted(grid.columns, key=lambda s: (s == ZERO, s))].to_string())
    if skipped:
        print(f"\nskipped {len(skipped)} pools with no freq table or a disagreeing hop dir")
    print(f"\n{len(items)} items over {items.split.nunique()} splits -> {design_dir}")


def check(design_dir: Path, per_task: int) -> bool:
    """Verify a bundle loads under this checkout's code exactly as frozen, printing every mismatch
    and the sbatch array range to submit.
    """
    manifest = load_manifest(design_dir / "manifest.json")
    data = design_dir / "data"
    bad = []
    for d in manifest.splits:
        if hop_dir(d.split) != f"{d.n_hops}-hop":
            bad.append(f"{d.split}: this code files it under {hop_dir(d.split)}, the design "
                       f"under {d.n_hops}-hop")
            continue
        path = items_path(d.split, root=data)
        if not path.exists():
            bad.append(f"{d.split}: missing {path}")
            continue
        got = sorted(it.item_id for it in load_pool_items(d.split, path))
        if got != d.item_ids:
            bad.append(f"{d.split}: {len(got)} items in the bundle, {len(d.item_ids)} designed")
    listed = (design_dir / "splits_all.txt").read_text(encoding="utf-8").split()
    if listed != [d.split for d in manifest.splits]:
        bad.append("splits_all.txt disagrees with manifest.json")
    for b in bad:
        print(f"  BAD {b}")
    n = len(manifest.splits)
    items = sum(d.n_sampled for d in manifest.splits)
    print(f"{n} splits, {items} items: {'OK' if not bad else f'{len(bad)} problems'}")
    print(f"submit with PER_TASK={per_task} and --array=0-{math.ceil(n / per_task) - 1}")
    return not bad


def scored(design_dir: Path, model: str, effort: str, condition: str) -> pd.DataFrame:
    """The design's items joined to one rung's `correct_full`, keeping only items it has scored."""
    items = pd.read_csv(design_dir / "items.csv")
    frames = []
    for split in items.split.unique():
        run = results_dir(split, model, effort, condition=condition, root=design_dir)
        path = run / f"results_{split}.jsonl"
        if path.exists():
            frames.append(pd.read_json(path, lines=True)[["item_id", "correct_full"]])
    if not frames:
        return items.iloc[0:0].assign(correct_full=pd.Series(dtype=bool))
    return items.merge(pd.concat(frames, ignore_index=True), on="item_id", how="inner")


def split_balanced(df: pd.DataFrame) -> tuple[float, float, int]:
    """Each split's inverse-probability-weighted accuracy averaged with equal weight per split, its
    between-split standard error, and the split count.
    """
    w = 1.0 / df.pi_item
    y = df.correct_full.astype(float)
    per = (y * w).groupby(df.split).sum() / w.groupby(df.split).sum()
    k = len(per)
    mean = float(per.mean()) if k else math.nan
    se = float(per.std(ddof=1) / math.sqrt(k)) if k > 1 else math.nan
    return mean, se, k


def cell_accuracy(df: pd.DataFrame) -> float:
    """Accuracy inside one popularity cell with each split weighted by its own pool's share of that
    cell, i.e. split-balanced within the cell.
    """
    if df.empty:
        return math.nan
    w = 1.0 / (df.pi_item * df.pool_n)
    return float((df.correct_full.astype(float) * w).sum() / w.sum())


def reference_shares(meta: dict) -> dict[int, float]:
    """Every decade's split-balanced share over all the design's pools, the one reference
    distribution each hop is standardized to.
    """
    shares: dict[int, float] = defaultdict(float)
    for m in meta["splits"].values():
        for stratum, (n, _) in m["strata"].items():
            if stratum != ZERO:
                shares[int(stratum[1:])] += n / m["pool_n"] / len(meta["splits"])
    return dict(shares)


def standardized(df: pd.DataFrame, shares: dict[int, float], decades: list[int]) -> float:
    """Accuracy re-weighted to one reference popularity distribution over `decades`, so hops
    compare at matched popularity.
    """
    total = sum(shares.get(d, 0.0) for d in decades)
    if not decades or total == 0:
        return math.nan
    cells = df[df.stratum != ZERO]
    return sum(
        shares.get(d, 0.0) / total * cell_accuracy(cells[cells.decade == d]) for d in decades
    )


def common_decades(df: pd.DataFrame, min_cell: int) -> list[int]:
    """The decades in which every hop present has at least `min_cell` scored items."""
    rated = df[df.stratum != ZERO]
    if rated.empty:
        return []
    counts = rated.groupby(["hops", "decade"]).size().unstack(fill_value=0)
    return [int(d) for d in counts.columns if (counts[d] >= min_cell).all()]


def report(
    design_dir: Path, model: str, efforts: list[str], condition: str, min_cell: int
) -> None:
    """Print and file, per rung and hop, the raw, split-balanced and popularity-standardized
    accuracy, plus every popularity cell.
    """
    meta = json.loads((design_dir / "design.json").read_text(encoding="utf-8"))
    shares = reference_shares(meta)
    summary, cells = [], []
    for effort in efforts:
        df = scored(design_dir, model, effort, condition)
        if df.empty:
            print(f"[{effort}] nothing scored under {design_dir}/results for {model}")
            continue
        common = common_decades(df, min_cell)
        for hops, g in df.groupby("hops"):
            bal, se, k = split_balanced(g)
            summary.append({
                "effort": effort, "hops": hops, "splits": k, "items": len(g),
                "raw": g.correct_full.mean(), "balanced": bal, "balanced_se": se,
                "standardized": standardized(g, shares, common),
                "std_decades": ",".join(map(str, common)),
            })
            for stratum, c in g.groupby("stratum"):
                _, lo, hi = wilson(int(c.correct_full.sum()), len(c))
                cells.append({
                    "effort": effort, "hops": hops, "stratum": stratum, "n": len(c),
                    "acc": cell_accuracy(c), "raw": c.correct_full.mean(),
                    "wilson_lo": lo, "wilson_hi": hi,
                })
        s = pd.DataFrame([r for r in summary if r["effort"] == effort]).drop(columns="effort")
        print(f"\n=== {model}  {condition}  effort={effort}  (standardized over decades "
              f"{common or 'none'}) ===")
        print(s.drop(columns="std_decades").round(3).to_string(index=False))
        c = pd.DataFrame([r for r in cells if r["effort"] == effort])
        grid = c.pivot(index="hops", columns="stratum", values="acc")
        print("\nsplit-balanced accuracy per popularity cell:")
        print(grid[sorted(grid.columns, key=lambda x: (x == ZERO, x))].round(3).to_string())
    if not summary:
        return
    out = design_dir / "reports"
    out.mkdir(exist_ok=True)
    tag = f"{model_tag(model)}__{condition}"
    pd.DataFrame(summary).to_csv(out / f"summary__{tag}.csv", index=False)
    pd.DataFrame(cells).to_csv(out / f"cells__{tag}.csv", index=False)
    print("\nwilson_* in the cells file ignore weights and split clustering")
    print(f"wrote {out}/summary__{tag}.csv and cells__{tag}.csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("design", help="freeze a design and its bundle (home cluster only)")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--splits-per-hop", type=int, default=DEFAULT_SPLITS_PER_HOP)
    d.add_argument("--items-per-hop", type=int, default=DEFAULT_ITEMS_PER_HOP)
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
    r.add_argument("--min-cell", type=int, default=DEFAULT_MIN_CELL)

    args = ap.parse_args()
    if args.cmd == "design":
        build(args.seed, args.splits_per_hop, args.items_per_hop, args.min_items, args.root,
              force=args.force)
    elif args.cmd == "check":
        raise SystemExit(0 if check(Path(args.design_dir), args.per_task) else 1)
    else:
        report(Path(args.design_dir), args.model, args.efforts, args.condition, args.min_cell)


if __name__ == "__main__":
    main()
