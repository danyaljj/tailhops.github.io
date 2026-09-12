# Percentile-bucketed eval design — runbook

This file lives at `src/comptail/analysis/bucketdesign_RUNBOOK.md`, and a copy is written into
every design bundle as `RUNBOOK.md`. It is written so that a person **or a Claude Code session on
a different HPC cluster** can run a model over a frozen design with nothing but this file, the
bundle and a comptail checkout. `CLAUDE.md` and `docs/` are gitignored, so do not assume either
exists on the cluster you are on.

The code is `src/comptail/analysis/bucketdesign.py` (three subcommands: `design`, `check`,
`report`) and `scripts/run_bucket_sweep.slurm`.

## 1. The sampling method

Per hop count, independently:

1. Pool every chosen split's `pv_geomean` (the geometric-mean pageview axis, `freq/pvtable.py`)
   into one distribution — "the total data" for that hop.
2. Take its 2nd and 98th percentile in log10 space as `[lo, hi]`, trimming the extreme 4% as
   outliers, and split `[lo, hi]` into `n` (default 5) uniform log-space buckets.
3. Budget `B = items_per_hop // n` (default `500 // 5 = 100`) items per bucket.
4. Inside each bucket, split `B` as evenly as possible across the splits that have any items in
   that bucket (`popdesign.allocate`'s surplus-passing scheme) and draw that many item_ids
   uniformly at random from each — so a bucket's `B` items are spread across splits rather than
   drawn from whichever split happens to be biggest.

This is a different axis than `popdesign.py`'s fixed decades-of-`pv_geomean` stratification: the
bucket edges are **relative to each hop's own trimmed range**, not fixed log10 decades, so every
hop gets exactly `n` buckets covering its own tail-to-head spread regardless of where that spread
sits in absolute pageview terms.

Splits are selected the same way `popdesign.py` does (`select_splits`, reused directly): every
eligible split (freq table present, ≥`--min-items` frozen items) when there are at most
`--splits-per-hop` (default 50) of them — a census — else a seeded uniform draw of 50.

## 2. Build the design (home cluster only — needs the freq tables)

```bash
python -m comptail.analysis.bucketdesign design --seed 0
# -> data/eval_designs/bucket/sample_sweep_seed0/
```

Flags: `--items-per-hop` (500), `--n-buckets` (5), `--lo-pct`/`--hi-pct` (2/98),
`--splits-per-hop` (50), `--min-items` (100), `--root`, `--force` (redraw, refuses if a
`results/` dir already exists beside the design).

Writes `manifest.json`, `design.json` (params, git commit, per-hop bucket edges and counts),
`items.csv` (one row per sampled item — `item_id, split, hops, bucket, pv_geomean, log_pv,
n_bucket_split, k_bucket_split, pi_item, pi_split`), `splits_all.txt`, `item_ids/`, and a `data/`
bundle holding only the sampled item lines (see `write_bundle`, reused from `popdesign.py`) — the
whole thing is portable to another cluster with no freq tables, pageview cache or QLever.

## 3. Verify the bundle on the cluster you'll run it from

```bash
python -m comptail.analysis.bucketdesign check --design-dir /path/to/sample_sweep_seed0
```

Confirms every split's frozen items still load under this checkout's code and match the design
exactly, and prints the sbatch array range to submit.

## 4. Run the sweep

```bash
sbatch -A <account> -p <gpu-partition> --array=0-<N-1> \
  --export=ALL,DESIGN_DIR=/path/to/sample_sweep_seed0,MODEL=Qwen/Qwen3.5-9B \
  scripts/run_bucket_sweep.slurm
```

Same shape as `run_popstrat_sweep.slurm`: one array task = `PER_TASK` (default 8) consecutive
splits from `splits_all.txt`, one `comptail.eval.runner` process per effort rung per task
(closed-book, rungs `none:low:medium:high` by default), resumable via `run_meta.json` presence.
The last task to finish writes the weighted report.

## 5. Read the results

```bash
python -m comptail.analysis.bucketdesign report --design-dir /path/to/sample_sweep_seed0 \
  --model Qwen/Qwen3.5-9B
```

Prints, per rung and hop: raw accuracy, split-balanced accuracy (`popdesign.split_balanced`,
reused directly — each split weighted equally, then within a split each item weighted by
`1/pi_item`), and a hop × bucket grid of split-balanced accuracy (bucket 0 = rarest). Writes
`reports/summary__{model_tag}__{condition}.csv` and `cells__{model_tag}__{condition}.csv`.
