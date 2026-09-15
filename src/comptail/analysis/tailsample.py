"""A percentile-trimmed, inverse-bucket-size popularity sample for a composed-question-only eval:
one layer per hop count plus one `joint` layer pooling every hop, frozen so any model can be swept
against it with `eval/fullonly.py` (the RUNBOOK for that half lives beside the model-agnostic
`popdesign` design; this one is not portable across clusters, see `build`'s docstring).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from comptail.config import CLOSED_BOOK, ROOT
from comptail.data.naming import hop_dir
from comptail.data.paths import freq_table_path, results_dir
from comptail.eval.sample_design import pool_counts_by_hop
from comptail.freq.pvtable import geomean_freq

DEFAULT_ROOT = "data/eval_runs/designs/tailsample"
DEFAULT_N_PER_LAYER = 500
DEFAULT_LO_PCT = 2.0
DEFAULT_HI_PCT = 98.0
JOINT = "joint"


def eligible_splits() -> dict[int, dict[str, int]]:
    """Every linear pool with a freq table, grouped by the hop directory it actually sits in."""
    kept: dict[int, dict[str, int]] = {}
    for hops, pools in pool_counts_by_hop().items():
        for split, n in pools.items():
            if hop_dir(split) == f"{hops}-hop" and freq_table_path(split).exists():
                kept.setdefault(hops, {})[split] = n
    return kept


def population(splits: dict[str, int], hops: int) -> pd.DataFrame:
    """One (item_id, split, hops, pv_geomean) row per item across the given splits' freq tables."""
    frames = [
        pd.DataFrame({
            "item_id": (freq := pd.read_csv(freq_table_path(split))).item_id,
            "split": split, "hops": hops, "pv_geomean": geomean_freq(freq),
        })
        for split in splits
    ]
    cols = ["item_id", "split", "hops", "pv_geomean"]
    return pd.concat(frames, ignore_index=True)[cols] if frames else pd.DataFrame(columns=cols)


def trim_percentiles(df: pd.DataFrame, lo: float, hi: float) -> pd.DataFrame:
    """Keep only items whose pv_geomean falls within the [lo, hi] percentile band of this very
    population's own distribution.
    """
    if df.empty:
        return df
    q_lo, q_hi = np.percentile(df.pv_geomean, [lo, hi])
    return df[(df.pv_geomean >= q_lo) & (df.pv_geomean <= q_hi)]


def bucket(df: pd.DataFrame) -> pd.DataFrame:
    """Add `decade`, the log10 bucket 10^d..10^(d+1) a floored pv_geomean falls in."""
    out = df.copy()
    out["decade"] = np.floor(np.log10(out.pv_geomean.clip(lower=1.0))).astype(int)
    return out


def sample_inverse_bucket(df: pd.DataFrame, n: int, seed: object) -> pd.DataFrame:
    """Draw up to `n` items: each draw picks a decade with probability proportional to 1 over that
    decade's OWN size (fixed at the draw's start, never renormalized as a decade empties), then a
    uniform item from it without replacement, redrawing the decade whenever the pick lands on an
    already-exhausted one.
    """
    if df.empty or n <= 0:
        return df.iloc[0:0]
    rng = random.Random(seed)
    buckets: dict[int, list[str]] = {d: list(g.item_id) for d, g in df.groupby("decade")}
    for ids in buckets.values():
        rng.shuffle(ids)
    decades = sorted(buckets)
    weights = [1.0 / len(buckets[d]) for d in decades]
    picked: list[str] = []
    remaining = sum(len(v) for v in buckets.values())
    while len(picked) < n and remaining > 0:
        d = rng.choices(decades, weights=weights, k=1)[0]
        if not buckets[d]:
            continue
        picked.append(buckets[d].pop())
        remaining -= 1
    order = {item_id: i for i, item_id in enumerate(picked)}
    out = df[df.item_id.isin(order)].copy()
    out["draw_order"] = out.item_id.map(order)
    return out.sort_values("draw_order").drop(columns="draw_order").reset_index(drop=True)


def build_layer(
    hops: int | None, elig: dict[int, dict[str, int]], n: int, seed: int, lo: float, hi: float
) -> pd.DataFrame:
    """One design layer: every item of one hop count, or every hop pooled at once when `hops` is
    None, trimmed to the [lo, hi] percentile band and drawn by inverse-bucket-size sampling.
    """
    layer = JOINT if hops is None else f"hop{hops}"
    if hops is None:
        frames = [population(pools, h) for h, pools in elig.items()]
        pop = pd.concat(frames, ignore_index=True) if frames else population({}, 0)
    else:
        pop = population(elig.get(hops, {}), hops)
    drawn = sample_inverse_bucket(bucket(trim_percentiles(pop, lo, hi)), n, f"{seed}:{layer}")
    return drawn.assign(layer=layer)


@dataclass
class LayerDesign:
    layer: str
    hops: int | None
    n_sampled: int
    splits: list[str]
    item_ids: list[str]


# The files `build` owns inside a design directory, and so the only ones `--force` may remove.
_DESIGN_FILES = ("manifest.json", "design.json", "items.csv", "layers.txt")


def _git_state() -> dict[str, object]:
    """The checkout's commit and whether it had uncommitted changes, so a design names the code
    that drew it.
    """
    try:
        run = lambda *a: subprocess.run(  # noqa: E731
            ["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True
        ).stdout.strip()
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def design_dir_for(seed: int, root: Path | str) -> Path:
    return Path(root) / f"seed{seed}"


def build(
    seed: int, n_per_layer: int, lo: float, hi: float, root: Path | str, *, force: bool = False
) -> Path:
    """Freeze a design under `root`, refusing to overwrite a frozen one unless `force`.

    Unlike `popdesign`'s bundle, this design copies no `items.jsonl` subset — a layer's items are
    read straight out of THIS checkout's own data tree by `eval/fullonly.py --item-ids-file`, so
    the design is reproducible on this cluster only, not portable to another one.
    """
    design_dir = design_dir_for(seed, root)
    if design_dir.exists():
        if not force:
            raise SystemExit(f"{design_dir} already holds a frozen design; --force redraws it")
        if (design_dir / "results").exists():
            raise SystemExit(f"{design_dir}/results exists; move it away before redrawing")
        shutil.rmtree(design_dir)

    elig = eligible_splits()
    layers: list[LayerDesign] = []
    frames = []
    for hops in sorted(elig):
        drawn = build_layer(hops, elig, n_per_layer, seed, lo, hi)
        frames.append(drawn)
        layers.append(LayerDesign(
            f"hop{hops}", hops, len(drawn), sorted(drawn.split.unique()), sorted(drawn.item_id)
        ))
    joint = build_layer(None, elig, n_per_layer, seed, lo, hi)
    frames.append(joint)
    layers.append(LayerDesign(
        JOINT, None, len(joint), sorted(joint.split.unique()), sorted(joint.item_id)
    ))

    design_dir.mkdir(parents=True, exist_ok=True)
    ids_dir, splits_dir = design_dir / "item_ids", design_dir / "splits"
    ids_dir.mkdir(exist_ok=True)
    splits_dir.mkdir(exist_ok=True)
    for layer in layers:
        (ids_dir / f"{layer.layer}.json").write_text(
            json.dumps(layer.item_ids, ensure_ascii=False), encoding="utf-8"
        )
        (splits_dir / f"{layer.layer}.txt").write_text(
            "\n".join(layer.splits) + "\n", encoding="utf-8"
        )
    (design_dir / "layers.txt").write_text(
        "\n".join(layer.layer for layer in layers) + "\n", encoding="utf-8"
    )
    items = pd.concat(frames, ignore_index=True)
    items.to_csv(design_dir / "items.csv", index=False)
    manifest = {
        "seed": seed, "n_per_layer": n_per_layer, "lo_pct": lo, "hi_pct": hi,
        "layers": [asdict(layer) for layer in layers],
    }
    (design_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    meta = {
        "kind": "tailsample",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code": _git_state(),
        "params": {"seed": seed, "n_per_layer": n_per_layer, "lo_pct": lo, "hi_pct": hi},
        "axis": "pv_geomean over each pool's frozen freq_table.csv, log10 decades, [lo, hi] "
                "percentile-trimmed before bucketing",
        "sampling": "per draw: a decade chosen with probability proportional to 1/decade_size, "
                    "then a uniform item from it without replacement; an exhausted decade is "
                    "redrawn rather than reweighted",
        "eval": "composed question only (FULL_HOP) — no single-hop or prefix controls asked, via "
                "eval/fullonly.py",
    }
    (design_dir / "design.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _print_design(layers, design_dir)
    return design_dir


def _print_design(layers: list[LayerDesign], design_dir: Path) -> None:
    for layer in layers:
        print(f"  {layer.layer:>8}: {layer.n_sampled} items over {len(layer.splits)} splits")
    total = sum(layer.n_sampled for layer in layers)
    print(f"\n{total} items over {len(layers)} layers -> {design_dir}")


def scored(design_dir: Path, model: str, effort: str, condition: str) -> pd.DataFrame:
    """The design's items joined to one rung's `results_full_*.jsonl`, keeping only scored items."""
    items = pd.read_csv(design_dir / "items.csv")
    frames = []
    for split in items.split.unique():
        run = results_dir(split, model, effort, condition=condition)
        path = run / f"results_full_{split}.jsonl"
        if path.exists():
            frames.append(pd.read_json(path, lines=True)[["item_id", "correct_full"]])
    if not frames:
        return items.iloc[0:0].assign(correct_full=pd.Series(dtype=bool))
    scores = pd.concat(frames, ignore_index=True).drop_duplicates("item_id")
    return items.merge(scores, on="item_id", how="inner")


def report(design_dir: Path, model: str, efforts: list[str], condition: str) -> None:
    """Print, per rung, each layer's raw accuracy and its accuracy per popularity decade."""
    for effort in efforts:
        df = scored(design_dir, model, effort, condition)
        if df.empty:
            print(f"[{effort}] nothing scored under data/results for {model}")
            continue
        print(f"\n=== {model}  {condition}  effort={effort} ===")
        per_layer = df.groupby("layer").correct_full.agg(n="count", acc="mean")
        print(per_layer.round(3).to_string())
        print("\naccuracy per popularity decade:")
        grid = df.pivot_table(index="layer", columns="decade", values="correct_full")
        print(grid.round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("design", help="freeze a design (this cluster's own data tree only)")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--n-per-layer", type=int, default=DEFAULT_N_PER_LAYER)
    d.add_argument("--lo-pct", type=float, default=DEFAULT_LO_PCT)
    d.add_argument("--hi-pct", type=float, default=DEFAULT_HI_PCT)
    d.add_argument("--root", default=DEFAULT_ROOT)
    d.add_argument("--force", action="store_true", help="redraw an existing design with no results")

    r = sub.add_parser("report", help="composed-question accuracy from a design's results")
    r.add_argument("--design-dir", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--efforts", nargs="+", default=["none", "low", "medium", "high"])
    r.add_argument("--condition", default=CLOSED_BOOK)

    args = ap.parse_args()
    if args.cmd == "design":
        build(args.seed, args.n_per_layer, args.lo_pct, args.hi_pct, args.root, force=args.force)
    else:
        report(Path(args.design_dir), args.model, args.efforts, args.condition)


if __name__ == "__main__":
    main()
