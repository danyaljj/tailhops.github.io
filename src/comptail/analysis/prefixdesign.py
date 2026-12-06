"""Draw the evaluation set from the question census, 250 questions per hop x decade cell, spread
evenly over the chains in each cell so no one chain fills it.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from comptail.analysis.prefixcensus import question_hash
from comptail.config import DATA_DIR
from comptail.data.paths import items_path

ROOT = DATA_DIR / "eval_runs/designs/comparison250/prefix_clean"
POOL = DATA_DIR / "eval_runs/prefix_census/prefix_geomean.parquet"
ITEM_ID = re.compile(r'"item_id"\s*:\s*"([^"]+)"')


def allocate(available: dict[str, int], total: int) -> dict[str, int]:
    """Spread `total` draws as evenly as possible over the keys, never more than a key holds."""
    left = min(total, sum(available.values()))
    out: dict[str, int] = {}
    # Smallest first, so whatever a small key cannot take passes on to the larger ones.
    order = sorted(available, key=lambda k: (available[k], k))
    for i, key in enumerate(order):
        out[key] = min(available[key], left // (len(order) - i))
        left -= out[key]
    return out


def draw_bucket(cell: pd.DataFrame, budget: int, seed: int, hops: int,
                bucket: str) -> pd.DataFrame:
    """Draw `budget` questions from one cell, even across chains and uniform within each."""
    rng = random.Random(f"{seed}:{hops}:{bucket}")
    groups = cell.groupby("split").groups
    available = {split: len(rows) for split, rows in groups.items()}
    quota = allocate(available, budget)
    picked = []
    for split, k in quota.items():
        picked.extend(rng.sample(cell.loc[groups[split]].sort_values("item_id").index.to_list(), k))
    out = cell.loc[picked].copy()
    out["n_bucket_split"] = out.split.map(available)
    out["k_bucket_split"] = out.split.map(quota)
    out["pi_item"] = out.k_bucket_split / out.n_bucket_split
    return out


def truncate(raw: dict, depth: int, native: bool, item_id: str, split: str) -> dict:
    """Cut a frozen item down to the question asked at `depth` and the hops it needs."""
    out = dict(raw, item_id=item_id, dataset=split)
    if not native:
        out.update(question=raw["prefix_questions"][depth - 2],
                   nodes=raw["nodes"][:depth + 1],
                   sub_questions=raw["sub_questions"][:depth],
                   prefix_questions=raw["prefix_questions"][:depth - 2])
    if f"{question_hash(out['question']):016x}" != item_id:
        raise ValueError(f"Question hash mismatch: {raw['item_id']} at depth {depth}")
    # A two-hop file holds only two-hop items, so a two-hop prefix is written in that form.
    if depth == 2 and "nodes" in out:
        nodes = out.pop("nodes")
        hops = out.pop("sub_questions")
        out.pop("prefix_questions", None)
        out.pop("head_qualifier", None)
        out.update(head=nodes[0], bridge=nodes[1], answer=nodes[2],
                   sub_q_a=hops[0], sub_q_b=hops[1])
    return out


def materialize(sample: pd.DataFrame, target: Path) -> None:
    """Write every drawn question's cut-down item into the design's own data tree."""
    written = 0
    for source, rows in sample.groupby("source_split", sort=True):
        wanted = {item: group for item, group in rows.groupby("source_item")}
        with items_path(source).open(encoding="utf-8") as fh:
            for line in fh:
                # Most lines are not wanted, so the id is matched before the line is parsed.
                match = ITEM_ID.search(line)
                group = wanted.pop(match[1], None) if match else None
                if group is None:
                    continue
                raw = json.loads(line)
                for row in group.itertuples():
                    item = truncate(raw, row.hops, row.native, row.item_id, row.split)
                    with items_path(row.split, root=target / "data", create=True).open("a") as out:
                        out.write(json.dumps(item, ensure_ascii=False) + "\n")
                    written += 1
                if not wanted:
                    break
        if wanted:
            raise ValueError(f"{source}: source items not found: {sorted(wanted)[:3]}")
    if written != len(sample):
        raise ValueError(f"Wrote {written} of {len(sample)} drawn questions")


def draw(seed: int, cap: int, window: tuple[int, int], hops: int | None = None) -> pd.DataFrame:
    """Draw `cap` questions from every cell that holds at least that many."""
    frames = []
    for depth in (range(2, 13) if hops is None else [hops]):
        pool = pd.read_parquet(POOL, filters=[("depth", "==", depth)])
        pool = pool[pool.bucket.between(window[0], window[1] - 1)].copy()
        pool["source_item"] = pool.item_id
        pool["item_id"] = pool.question.map(lambda q: f"{q:016x}")
        pool["split"] = pool.chain.astype(str)
        pool["bucket"] = "d" + pool.bucket.astype(str)
        for bucket, cell in pool.groupby("bucket", sort=True):
            if len(cell) >= cap:
                drawn = draw_bucket(cell.reset_index(drop=True), cap, seed, depth, bucket)
                frames.append(drawn.assign(hops=depth))
    sample = pd.concat(frames, ignore_index=True)
    sample["pi_split"] = 1.0
    sample["source_split"] = sample.source_item.str.rsplit("-", n=1).str[0]
    return sample


def build(seed: int = 0, cap: int = 250, root: Path = ROOT, window: tuple[int, int] = (1, 8),
          hops: int | None = None) -> Path:
    """Draw and freeze a design, refusing to touch one already frozen."""
    target = Path(root) / f"seed{seed}"
    if (target / "items.csv").exists():
        raise SystemExit(f"Design already frozen: {target}")
    sample = draw(seed, cap, window, hops)
    target.mkdir(parents=True, exist_ok=True)
    materialize(sample, target)
    sample.to_csv(target / "items.csv", index=False)
    (target / "design.json").write_text(json.dumps({
        "pool": str(POOL.relative_to(DATA_DIR.parent)),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "params": {"seed": seed, "items_per_bucket": cap, "window": list(window)},
        "sampling": "Distinct native and prefix questions; capped equal-chain allocation, "
                    "uniform within chain; skip cells below cap; prefix's own node popularity.",
        "questions": len(sample), "prefix_questions": int((~sample.native).sum()),
    }, indent=2))
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cap", type=int, default=250)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--hops", type=int, default=None, help="draw only this depth")
    args = parser.parse_args()
    print(build(args.seed, args.cap, args.root, hops=args.hops))


if __name__ == "__main__":
    main()
