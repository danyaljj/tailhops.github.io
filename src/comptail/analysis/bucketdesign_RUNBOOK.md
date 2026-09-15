# Decade-bucketed eval design — runbook

This file lives at `src/comptail/analysis/bucketdesign_RUNBOOK.md`, and a copy is written into
every design bundle as `RUNBOOK.md`. It is written so that a person **or a Claude Code session on
a different HPC cluster** can run a model over a frozen design with nothing but this file, the
bundle and a comptail checkout. `CLAUDE.md` and `docs/` are gitignored, so do not assume either
exists on the cluster you are on.

The code is `src/comptail/analysis/bucketdesign.py` (three subcommands: `design`, `check`,
`report`) and `scripts/run_bucket_sweep.slurm`.

## 1. The sampling method

Buckets are **fixed powers of ten** (`d2` = 10^2..10^3 views, `d3` = 10^3..10^4, ...), the same
labels across every hop, plus a `zero` bucket for a head the closed pageview window never counted
— not `popdesign.py`'s decade scheme (which this reuses directly, `head_column`/`ZERO`) applied
per hop rather than per model-vs-effort sweep. The bucket set is **data-driven, not fixed by a
CLI flag**: `decade_strata` scans every chosen split's `pv_geomean` across every hop once and
takes `zero` plus every whole decade actually present, lowest to highest — measured on the
2026-09-12 corpus this comes to 9 buckets (`zero, d0..d7`, i.e. 1..10^8 views), so every hop reads
the same absolute popularity scale rather than a hop-relative one.

Per hop count, independently:

1. Pool every chosen split's `pv_geomean` (the geometric-mean pageview axis, `freq/pvtable.py`)
   and tag each item with its fixed bucket (`assign_stratum`).
2. Budget `B = items_per_hop // n_buckets` (measured: `500 // 9 = 55`) items per bucket.
3. Inside each bucket, split `B` as evenly as possible across the splits that have any items in
   that bucket (`popdesign.allocate`'s surplus-passing scheme) and draw that many item_ids
   uniformly at random from each — so a bucket's `B` items are spread across splits rather than
   drawn from whichever split happens to be biggest.

A bucket a hop has too few items for is simply short — the design does not top it up from a
neighboring bucket or borrow across hops, so a hop's total item count varies (measured: 289-457
of a nominal 495 across the 11 hops) and the **low end is real sparsity, not a bug**: `d0`/`d1`
(views in the tens to hundreds) are near-empty past ~6 hops, because a deep chain's bridge
entities are rarely that obscure — see `deep-chains-collapse-on-answers-not-pool` and the
ancestor-ladder popularity notes in `CLAUDE.md`.

Splits are selected the same way `popdesign.py` does (`select_splits`, reused directly): every
eligible split (freq table present, ≥`--min-items` frozen items) when there are at most
`--splits-per-hop` (default 50) of them — a census — else a seeded uniform draw of 50.

## 2. Build the design (home cluster only — needs the freq tables)

```bash
python -m comptail.analysis.bucketdesign design --seed 0
# -> data/eval_runs/designs/decadebucket/seed0/
```

Flags: `--items-per-hop` (500), `--splits-per-hop` (50), `--min-items` (100), `--root`, `--force`
(redraw, refuses if a `results/` dir already exists beside the design). There is no `--n-buckets`
flag — the bucket set is measured off the corpus, not chosen.

Writes `manifest.json`, `design.json` (params, git commit, the measured bucket set, per-hop
per-bucket counts), `items.csv` (one row per sampled item — `item_id, split, hops, bucket,
pv_geomean, n_bucket_split, k_bucket_split, pi_item, pi_split`), `splits_all.txt`, `item_ids/`,
and a `data/` bundle holding only the sampled item lines (see `write_bundle`, reused from
`popdesign.py`) — the
whole thing is portable to another cluster with no freq tables, pageview cache or QLever.

## 3. Verify the bundle on the cluster you'll run it from

```bash
python -m comptail.analysis.bucketdesign check --design-dir /path/to/decadebucket/seed0
```

Confirms every split's frozen items still load under this checkout's code and match the design
exactly, and prints the sbatch array range to submit.

## 4. Run the sweep

```bash
sbatch -A <account> -p <gpu-partition> --array=0-<N-1> \
  --export=ALL,DESIGN_DIR=/path/to/decadebucket/seed0,MODEL=Qwen/Qwen3.5-9B \
  scripts/run_bucket_sweep.slurm
```

Same shape as `run_popstrat_sweep.slurm`: one array task = `PER_TASK` (default 8) consecutive
splits from `splits_all.txt`, one `comptail.eval.runner` process per effort rung per task
(closed-book, rungs `none:low:medium:high` by default), resumable via `run_meta.json` presence.
The last task to finish writes the weighted report.

For Qwen3.8-27B on 48 GB GPUs, use two GPUs per task and its native rungs:

```bash
sbatch -A ia1 -p debug --gres=gpu:2 --array=0-27 \
  --export=ALL,DESIGN_DIR=/path/to/decadebucket/seed0,MODEL=Qwen/Qwen3.8-27B,EFFORTS=none:low:medium:xhigh,TENSOR_PARALLEL_SIZE=2 \
  scripts/run_bucket_sweep.slurm
```

The Qwen3.8 path passes the model's native `reasoning_effort` through its chat template; it
does not set an episode thinking-token budget.

## 5. Read the results

```bash
python -m comptail.analysis.bucketdesign report --design-dir /path/to/decadebucket/seed0 \
  --model Qwen/Qwen3.5-9B
```

Prints, per rung and hop: raw accuracy, split-balanced accuracy (`popdesign.split_balanced`,
reused directly — each split weighted equally, then within a split each item weighted by
`1/pi_item`), and a hop × bucket grid of split-balanced accuracy (bucket 0 = rarest). Writes
`reports/summary__{model_tag}__{condition}.csv` and `cells__{model_tag}__{condition}.csv`.
