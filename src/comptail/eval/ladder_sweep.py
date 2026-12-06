"""Run Qwen3.8-27B on the prefix ladder, where each ten-hop chain is asked at every depth from 1 to
10 and each of its hops is also asked on its own.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

import pandas as pd

from comptail.analysis.prefixdesign import draw_bucket, truncate
from comptail.config import DATA_DIR
from comptail.data import load_pool_items
from comptail.data.paths import items_path
from comptail.eval.checkpoint import atomic_json
from comptail.eval.prompts import FULL_HOP, build_prompt, golds_for, question_for
from comptail.eval.qwen_sweep import EFFORTS, GPUS, MODEL, REVISION, run, write_jsonl

DESIGN = DATA_DIR / "eval_runs/designs/comparison250/prefix/seed0"
FIRST = DESIGN / "native_hop10_ladder"
FILL = DESIGN / "native_hop10_ladder_fill"
HOPS = DESIGN / "native_hop10_ladder_hops"
SHARDS = {FIRST: 3, FILL: 5, HOPS: 3}
# The replacements were drawn on the 2022-2024 pageview census, as the original chains were.
CENSUS = DATA_DIR / "eval_runs/prefix_census/prefix_geomean.parquet"


def depth_label(depth: int) -> str:
    """The item's own name for its leading `depth` hops: the first hop, a prefix or the whole."""
    return "a" if depth == 1 else FULL_HOP if depth == 10 else f"p{depth}"


def ladder_prompts(item, row, split: str, shard: int) -> list[dict]:
    """One chain's ten prompts, one per depth."""
    return [{
        "item_id": f"{item.item_id}:d{depth}", "parent_item_id": item.item_id,
        "split": split, "hops": depth, "parent_hops": 10, "bucket": row.bucket,
        "pv_geomean": float(row.pv_geomean), "popularity_scope": "parent_10hop",
        "source_item": row.source_item, "native": bool(row.native), "shard": shard,
        "label": depth_label(depth), "question": question_for(item, depth_label(depth)),
        "prompt": build_prompt(item, depth_label(depth)),
        "golds": golds_for(item, depth_label(depth)),
    } for depth in range(1, 11)]


def freeze(out, prompts: list[dict], **experiment) -> None:
    """Write the prompts and a record of the experiment beside them."""
    dest = out / "prompts.jsonl"
    write_jsonl(dest, prompts)
    atomic_json(out / "experiment.json", {
        "design": str(DESIGN), "model": MODEL, "revision": REVISION, "efforts": EFFORTS,
        "generations": len(EFFORTS) * len(prompts), "shards": SHARDS[out],
        "gpus_per_shard": GPUS, **experiment,
        "prompts_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
    })
    print(f"Prepared {len(prompts)} prompts at {out}")


def start(out) -> None:
    """Create a run directory, refusing to overwrite prompts already frozen there."""
    out.mkdir(parents=True, exist_ok=True)
    if (out / "prompts.jsonl").exists():
        raise SystemExit(f"Frozen prompts already exist: {out / 'prompts.jsonl'}")


def prepare() -> None:
    """Freeze the ladder for the 1,750 ten-hop chains of the original sample."""
    start(FIRST)
    sample = pd.read_csv(DESIGN / "items.csv", dtype={"item_id": str})
    sample = sample[sample.hops == 10].sort_values(["bucket", "item_id"])
    prompts = []
    for split, group in sample.groupby("split", sort=True):
        items = {it.item_id: it for it in load_pool_items(
            split, items_path(split, root=DESIGN / "data"))}
        for row in group.itertuples():
            item = items[row.item_id]
            assert item.n_hops == 10 and len(item.prefix_questions) == 8
            # Shards split whole chains, so a chain's ten depths always run together.
            shard = int(sample.index.get_loc(row.Index)) % SHARDS[FIRST]
            prompts.extend(ladder_prompts(item, row, split, shard))
    assert len({r["item_id"] for r in prompts}) == len(prompts) == 10 * len(sample)
    freeze(FIRST, prompts, parent_items=len(sample), depths=list(range(1, 11)),
           prompting="Native few-shot DIRECT prompt; the first hop at depth 1, prefixes at "
                     "2-9, the whole question at 10",
           popularity="Buckets and pv_geomean refer to the ten-hop chain")


def prepare_fill() -> None:
    """Replace, decade by decade, the chains the corpus audit removed from the original sample."""
    start(FILL)
    pool = pd.read_parquet(CENSUS)
    pool = pool[pool.depth == 10].copy()
    pool["hex"] = [f"{q:016x}" for q in pool.question]
    sample = pd.read_csv(DESIGN / "items.csv", dtype={"item_id": str})
    sample = sample[sample.hops == 10]
    survivors = sample[sample.item_id.isin(set(pool.hex))]
    survivors.to_csv(FILL / "survivors.csv", index=False)
    candidates = pd.DataFrame({
        "item_id": pool.hex, "split": pool.chain.astype(str), "hops": 10,
        "bucket": "d" + pool.bucket.astype(str), "source_item": pool.item_id,
        "native": pool.native, "pv_geomean": pool.pv_geomean})
    candidates = candidates[~candidates.item_id.isin(set(survivors.item_id))]
    candidates = candidates.reset_index(drop=True)
    drawn, deficits = [], {}
    for bucket, group in sample.groupby("bucket"):
        need = len(group) - int((survivors.bucket == bucket).sum())
        cell = candidates[candidates.bucket == bucket].reset_index(drop=True)
        deficits[bucket] = {"removed": need, "available": len(cell), "drawn": min(need, len(cell))}
        if need and len(cell):
            drawn.append(draw_bucket(cell, min(need, len(cell)), 0, 10, bucket))
    fill = pd.concat(drawn, ignore_index=True).sort_values(["bucket", "item_id"])
    fill.to_csv(FILL / "items.csv", index=False)

    # Each replacement is its source item cut to its first ten hops, written as its own split.
    raw: dict[str, dict] = {}
    for source in sorted({s.rsplit("-", 1)[0] for s in fill.source_item}):
        with items_path(source).open(encoding="utf-8") as fh:
            raw.update((r["item_id"], r) for r in map(json.loads, filter(str.strip, fh)))
    by_split: dict[str, list[dict]] = {}
    for row in fill.itertuples():
        out = truncate(raw[row.source_item], 10, bool(row.native), row.item_id, row.split)
        by_split.setdefault(row.split, []).append(out)
    for split, rows in by_split.items():
        write_jsonl(items_path(split, create=True, root=FILL / "data"), rows)

    prompts = []
    for split, group in fill.groupby("split", sort=True):
        items = {it.item_id: it for it in load_pool_items(
            split, items_path(split, root=FILL / "data"))}
        for row in group.itertuples():
            item = items[row.item_id]
            assert item.n_hops == 10 and len(item.prefix_questions) == 8
            shard = int(fill.index.get_loc(row.Index)) % SHARDS[FILL]
            prompts.extend(ladder_prompts(item, row, split, shard))
    assert len({r["item_id"] for r in prompts}) == len(prompts) == 10 * len(fill)
    freeze(FILL, prompts, parent_items=len(fill), depths=list(range(1, 11)), deficits=deficits,
           survivors=len(survivors), pool=str(CENSUS.relative_to(DATA_DIR.parent)),
           selection="Per decade, as many chains as the corpus audit removed, drawn from the "
                     "audited census without the survivors by prefixdesign.draw_bucket (seed 0)")


def prepare_hops() -> None:
    """Freeze each distinct single-hop question once, with a map back to every chain asking it."""
    start(HOPS)
    survivors = pd.read_csv(FILL / "survivors.csv", dtype={"item_id": str})
    fill = pd.read_csv(FILL / "items.csv", dtype={"item_id": str})
    questions, rows = {}, []
    for table, root in ((survivors, DESIGN / "data"), (fill, FILL / "data")):
        for split, group in table.groupby("split", sort=True):
            items = {it.item_id: it for it in load_pool_items(split, items_path(split, root=root))}
            for row in group.itertuples():
                item = items[row.item_id]
                assert item.n_hops == 10
                # Hop 1 asked alone is the ladder's depth 1, so only hops 2-10 are asked here.
                for hop, label in enumerate("bcdefghij", 2):
                    prompt = build_prompt(item, label)
                    golds = golds_for(item, label)
                    key = prompt + "\0" + "\0".join(sorted(golds))
                    question_id = hashlib.sha256(key.encode()).hexdigest()[:16]
                    questions.setdefault(question_id, {
                        "item_id": question_id, "parent_item_id": "", "split": "hop_control",
                        "hops": 1, "parent_hops": 10, "bucket": "", "pv_geomean": 0.0,
                        "popularity_scope": "see_hop_map", "source_item": "", "native": True,
                        "label": "hop", "question": question_for(item, label), "prompt": prompt,
                        "golds": golds})
                    rows.append({"parent_item_id": row.item_id, "chain": split,
                                 "bucket": row.bucket, "source_item": row.source_item,
                                 "pv_geomean": float(row.pv_geomean), "hop": hop, "label": label,
                                 "question_id": question_id})
    assert len(rows) == 9 * (len(survivors) + len(fill))
    pd.DataFrame(rows).to_csv(HOPS / "hop_map.csv", index=False)
    prompts = [questions[q] for q in sorted(questions)]
    for i, prompt in enumerate(prompts):
        prompt["shard"] = i % SHARDS[HOPS]
    freeze(HOPS, prompts, parents=len(survivors) + len(fill), hops=list(range(2, 11)),
           parent_hop_rows=len(rows), distinct_questions=len(prompts),
           prompting="The same prompt and sampling as the ladder's depth 1",
           dedup="One answer per (prompt, golds, effort); hop_map.csv maps it to every chain")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--prepare-fill", action="store_true")
    group.add_argument("--prepare-hops", action="store_true")
    group.add_argument("--fill", action="store_true", help="run the replacement chains")
    group.add_argument("--hops", action="store_true", help="run the single hops")
    parser.add_argument("--shard", type=int,
                        default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.prepare_fill:
        prepare_fill()
    elif args.prepare_hops:
        prepare_hops()
    else:
        out = FILL if args.fill else HOPS if args.hops else FIRST
        run(out, args.shard, order=lambda r: (r["hops"], r["bucket"], r["parent_item_id"]),
            extra=lambda r: {"parent_item_id": r["parent_item_id"], "parent_hops": 10,
                             "depth": r["hops"], "label": r["label"],
                             "source_item": r["source_item"],
                             "popularity_scope": r.get("popularity_scope", "parent_10hop")})


if __name__ == "__main__":
    main()
