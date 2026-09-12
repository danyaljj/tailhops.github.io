# Popularity-stratified eval design — runbook

This file lives at `src/comptail/analysis/popdesign_RUNBOOK.md`, and a copy is written into every
design bundle as `RUNBOOK.md`. It is written so that a person **or a Claude Code session on a
different HPC cluster** can run a model over a frozen design with nothing but this file, the
bundle and a comptail checkout. `CLAUDE.md` and `docs/` are gitignored, so do not assume either
exists on the cluster you are on.

The code is `src/comptail/analysis/popdesign.py` (three subcommands: `design`, `check`, `report`)
and `scripts/run_popstrat_sweep.slurm`.

---

## 1. What this design is, and why it replaced the uniform sample

The earlier `comptail.eval.sample_design` sweep drew 10 random splits per hop count, then 500
items from each split uniformly at random. The finished seed-0 sweep (Qwen3.5-9B, closed-book,
54,142 items, measured 2026-09-10) showed three problems:

1. **Uniform sampling spends almost nothing on the rare tail.** Pageviews in each pool are roughly
   log-normal, so a uniform draw is a bell curve on the log axis, centred on 10^4–10^6 views. Only
   302 of 54,142 items fell below 10^3 views, almost all of them at 2–3 hops. The study's question
   (compositional failure on *rare* entities) lives in exactly the range that got no budget.
2. **Depth was confounded with popularity.** Accuracy rises steeply with popularity (at 2 hops,
   0.006 at 10^3 views → 0.31 at 10^6), and deep splits sit almost entirely at 10^5–10^6. So a raw
   per-hop mean compares different popularity mixes, not just different depths.
3. **Which split an item came from dominated the variance.** Items in one split succeed or fail
   together. Measured intraclass correlation gave design effects of 9–164: each hop's ~5,000 items
   were worth only **30–543 independent items**. At 5 hops, split accuracies ranged 0.00–0.54,
   so the answer depended on which 10 splits were drawn.

The popularity-stratified design fixes all three:

- **Stage 1: more splits, fewer items each.** Per hop, every eligible split when there are at
  most `--splits-per-hop` (default 50) — a *census* — otherwise a seeded uniform draw of 50.
  "Eligible" means a linear pool with at least `--min-items` (default 100) frozen items and a
  freq table. The per-hop item budget (`--items-per-hop`, default 2,000 — see "Why 2,000 items per
  hop" below) is spread as evenly as possible over the chosen splits; a split too small for its share passes the surplus to the
  others. At ICC ≈ 0.1, 50 splits × 100 items is worth ~460 independent items, against ~100 for
  10 × 500.
- **Stage 2: flat over log-popularity.** Within each split, items are binned by the decade of
  `pv_geomean` (stratum `d3` = 10^3–10^4 views, floored at 1 view as everywhere else). A split's
  budget is spread as evenly as possible over its decades, so the sample's popularity histogram
  has roughly flat bars instead of a bell. Items whose **head** has zero pageviews (the article
  postdates the 2022-01..2024-12 window) are their own stratum, `zero`, with their own quota —
  never mixed into the tail (see CLAUDE.md "The popularity axis is `pv_geomean`").
- **Every item records its inclusion probability** (`pi_item` = drawn / pool count within its
  split × stratum), so any estimate can be weighted back to the population.

Some things this design does not do:

- It does **not** select on the outcome. It selects on `pv_geomean`, the *independent* variable,
  which leaves `E[accuracy | popularity]` unbiased. The architectural rule (freq/ and eval/ never
  meet outside `analysis/`) is kept: the design lives in `analysis/`, and the runner never reads
  a pageview.
- It cannot create a tail that does not exist. Past ~9 hops no pool has items below ~10^3 views,
  so cross-hop comparisons at matched popularity only work over the decades every hop shares.
  `report` computes that overlap itself.

### The estimand: split-balanced

Within a hop, **every split weighs the same**, and within a split, items are weighted back to
that split's own popularity distribution. The alternative (weighting by pool size) would let one
100k-item pool outvote fifty 2k-item ones, and pool size measures Wikidata coverage, not
importance. This is recorded in `design.json` under `estimand`.

---

## 2. Bundle layout

`design` writes one self-contained directory (default
`data/eval_designs/popstrat/sample_sweep_seed{SEED}/`). The `sample_sweep_seed{SEED}` name is
kept so the existing readers (`analysis.sample_sweep`, `analysis.compgap`, `analysis.bridges`)
work unchanged with `--design-root data/eval_designs/popstrat`.

```
sample_sweep_seed0/
  RUNBOOK.md             this file
  design.json            parameters, code commit + dirty flag, per-hop and per-split strata counts
  items.csv              one row per sampled item: item_id, split, hops, stratum, decade,
                         pv_geomean, pool_n, n_stratum, k_stratum, pi_item, pi_split
  manifest.json          the SweepManifest (same schema as eval.sample_design)
  splits_all.txt         one split per line, in array order; splits_{n}hop.txt per hop
  item_ids/{split}.json  the sampled item_ids per split
  data/{n}-hop/{split}/items.jsonl   ONLY the sampled items, byte-identical lines from the pool
  results/...            written by the sweep (absent until a sweep runs)
  reports/...            written by `report`
```

The bundle carries **no freq tables and no pageview cache**. The sweep does not need them, and
`report` reads popularity from `items.csv`. Only the figure scripts in §6 need the home cluster's
freq tables.

### The seed-0 design as built (redrawn 2026-09-11, defaults)

**223 splits, 22,000 items (2,000 per hop), 13 MB, `PER_TASK=8` → `--array=0-27`.** No hop has
more than 48 splits with ≥100 items, so **every hop is a census**: 10/10/10/12/10/48/34/11/25/22/31
splits at 2..12 hops, with only pools under 100 items excluded. Stage 1 therefore helps only
where many splits exist (48 splits at 7 hops against the old 10). At 2–6 and 9 hops the between-split
variance is a limit of the corpus itself, and the fix there is building more splits, not sampling.

Items per stratum (compare the uniform sweep's 302 items below 10^3 in total):

```
hops   d0   d1   d2   d3   d4   d5   d6   d7  zero
2      24  182  289  292  296  292  288   48   289
3       1    7  178  386  426  365  269    4   364
4       0    1   68  355  440  440  273   64   359
5       0    2   42  208  453  475  367  118   335
6       0    0    2  122  460  770  339   64   243
7       0    0    2  246  482  629  263   29   349
8       0    0    0   90  420  749  389   14   338
9       0    0    1  192  528  592  286   44   357
10      0    0    0   43  249  601  674   16   417
11      5   14   14   39  238  693  577   13   407
12      0    0    0   31  211  653  536   96   473
```

Decades a hop simply lacks stay empty. Past ~6 hops almost nothing exists below 10^3 views, so
the shared support for `standardized` is roughly d3–d6.

### Why 2,000 items per hop (not the first draw's 5,000)

The first seed-0 draw used 5,000 per hop (55,000 items) and was redrawn before any results
existed. With every hop a census, a hop's headline error is set mostly by its **split count**,
not its item count. The standard error is SE = √(σ²_between/k + σ²_within/B), for k splits and
B items per hop. The variance components came from the uniform seed-0 sweep (Qwen3.5-9B,
closed-book). Medium-rung SE in percentage points, at 1,000 / 2,000 / 5,000 / unlimited items
per hop:

| hop (k) | 1,000 | 2,000 | 5,000 | ∞ |
|---|---|---|---|---|
| 2 (10) | 1.26 | 1.18 | 1.13 | 1.10 |
| 5 (12) | 4.94 | 4.91 | 4.89 | 4.88 |
| 7 (48) | 0.47 | 0.40 | 0.35 | 0.32 |
| 10 (25) | 1.90 | 1.80 | 1.73 | 1.69 |
| 12 (31) | 0.46 | 0.38 | 0.32 | 0.27 |

Going from 5,000 to 2,000 costs ≤0.1 pp at every hop, and the high rung is the same. Effort
contrasts are paired on identical items, so they are tighter still. What the extra items would
buy is tail cells, and deep hops run out of tail items regardless: the d3 cell at 10/11/12 hops
is 43/39/31 items at *any* budget ≥ 3,000. At **1,000** per hop the headlines hold, but deep
tail cells fall to ~25–35 items, which gives useless bands on near-zero accuracies. That is
why 2,000 and not 1,000. More precision at 2–6 and 9 hops (10–12 splits each) needs **more
splits built**, not more items.

---

## 3. On the home cluster: freeze and ship a design

```bash
conda activate comptail
python -m comptail.analysis.popdesign design --seed 0          # defaults: 50 splits/hop, 2,000 items/hop
python -m comptail.analysis.popdesign check \
    --design-dir data/eval_designs/popstrat/sample_sweep_seed0 --per-task 8
tar -C data/eval_designs/popstrat -czf popstrat_seed0.tgz sample_sweep_seed0 --exclude='*/results' --exclude='*/reports'
```

- `design` refuses to overwrite a frozen design. `--force` redraws it, but only if no `results/`
  sits beside it; a design that has been swept is never redrawn in place — use a new `--seed` or
  `--root` instead.
- `design.json` records the git commit and whether the tree was dirty. **If `dirty` is true, the
  target cluster needs this exact source tree** (rsync `src/`, `scripts/`, `pyproject.toml`,
  `environment.yml`), not a clone of the last pushed commit.

---

## 4. On the target cluster: run a model

### 4a. One-time setup

```bash
git clone git@github.com:mattbrownrigg/comptail.git && cd comptail   # or rsync the exact tree, see §3
git checkout <design.json code.commit>                               # when it was not dirty
conda env create -f environment.yml && conda activate comptail
uv pip install -e '.[dev]'           # uv pip only — never uv sync/uv run (they bypass conda)
pytest -q tests/test_popdesign.py    # offline, should pass in seconds
```

- vLLM is Linux + CUDA only. If the build needs it, export `CUDA_HOME` to the cluster's CUDA
  before `uv pip install`.
- **Model weights:** compute nodes often have no internet. Download on a login node first:
  `huggingface-cli download Qwen/Qwen3.5-9B`, with `HF_HOME` on a filesystem the compute nodes
  can see. Then run jobs with `HF_HOME` set (and `HF_HUB_OFFLINE=1` if the nodes are offline)
  — `--export=ALL` carries both through.

### 4b. Unpack and verify the bundle

```bash
mkdir -p /scratch/$USER/popstrat && tar -C /scratch/$USER/popstrat -xzf popstrat_seed0.tgz
export DESIGN_DIR=/scratch/$USER/popstrat/sample_sweep_seed0
python -m comptail.analysis.popdesign check --design-dir "$DESIGN_DIR" --per-task 8
```

`check` must end in `OK`. It re-loads every split's bundled items with *this* checkout's code
and confirms three things:
- each split files under the same `{n}-hop` directory it was designed under (a code drift in
  `naming.n_hops` would silently misfile results);
- the item ids match `manifest.json` exactly;
- `splits_all.txt` is in manifest order.

It also prints the array range to submit. **Do not submit on a `BAD` line.** Fix the code
version first.

### 4c. Submit

```bash
sbatch -A <account> -p <gpu-partition> --array=0-<N-1> \
  --export=ALL,DESIGN_DIR="$DESIGN_DIR",MODEL=Qwen/Qwen3.5-9B,PER_TASK=8 \
  scripts/run_popstrat_sweep.slurm
```

- One array task handles `PER_TASK` consecutive splits. Each effort rung is a single
  `comptail.eval.runner` process over all of that task's pending splits, so the model loads once
  per rung per task (`--split` takes several splits for exactly this).
- Knobs (all `--export`): `MODEL`, `EFFORTS` (`:`-joined, default `none:low:medium:high`),
  `PER_TASK`, `DECODE_SEED`, `GPU_MEM`, `CONDA_ENV`, `REPO_DIR`. The `#SBATCH` header deliberately
  names no account or partition. Add `--time`, `--qos`, `--gres` on the command line if the
  cluster's defaults differ. For a model larger than one GPU, raise `--gres`; the runner is single-process vLLM.
- The slurm exports `COMPTAIL_DATA_DIR=$DESIGN_DIR/data`, so the runner reads only the bundle.
  Results land in `$DESIGN_DIR/results/{model_tag}/{n}-hop/{split}/closed-book/{effort}/`.
- **Resumable.** A `(split, rung)` with a `run_meta.json` for this model is skipped. After a
  walltime kill, node failure or preemption, resubmit the identical command. Several models can
  share one bundle, since results are keyed by model tag.
- The last task to finish runs `report` automatically.

### 4d. Monitor

```bash
squeue -u $USER
ls $DESIGN_DIR/results/*/*/*/closed-book/*/run_meta.json | wc -l    # target: n_splits x n_rungs
python -m comptail.analysis.popdesign report --design-dir "$DESIGN_DIR" --model Qwen/Qwen3.5-9B
```

`report` works on a partial sweep and reports only what has been scored.

### Things that will go wrong

- **A non-Qwen thinking model.** The effort ladder is a vLLM `thinking_token_budget`, which vLLM
  ignores **silently** unless a reasoning parser is set. `eval/model.py` defaults the parser to
  `qwen3` (verified for the Qwen3 and Qwen3.5 families only), and the runner exposes no flag to
  change it. For any other family, first run
  `COMPTAIL_DATA_DIR=$DESIGN_DIR/data python -m comptail.eval.budget_check --model <id> --split <a split from splits_all.txt>`
  on a GPU node. If it does not exit 0, the rungs are not an effort contrast: stop and fix the
  parser in code.
- **Forgetting `COMPTAIL_DATA_DIR`** when running the runner by hand. It then reads the checkout's
  own `data/`, which on a fresh clone is empty, so every split is an unknown `--split` choice.
- **Editing the bundle after a sweep started.** Items, `items.csv` and the manifest are a frozen
  design; if they change, the recorded weights no longer describe what was run.
- **Gateway (OpenAI-API) models** are not what this slurm file drives. Run
  `python -m comptail.eval.runner --backend openai --split <splits...> --reasoning-effort <e> --out-root "$DESIGN_DIR"`
  with `COMPTAIL_DATA_DIR` set as above. See CLAUDE.md "Retrieval condition" for the gateway's
  concessions.
- **Transient vLLM "free memory is less than desired"** errors on a GPU still tearing down the
  previous job. The slurm retries each rung up to 4 times with a 30 s backoff.

---

## 5. Bring results home

```bash
# from the home cluster
rsync -av <target>:/scratch/$USER/popstrat/sample_sweep_seed0/results/ \
    data/eval_designs/popstrat/sample_sweep_seed0/results/
```

Copy only `results/` back. The rest of the home design directory is already the same frozen
design.

---

## 6. Reading the results

```bash
python -m comptail.analysis.popdesign report \
    --design-dir data/eval_designs/popstrat/sample_sweep_seed0 --model Qwen/Qwen3.5-9B
# pooled acc-vs-pv_geomean figures (home cluster: needs the freq tables)
python -m comptail.analysis.sample_sweep --seed 0 --design-root data/eval_designs/popstrat \
    --results-root data/eval_designs/popstrat/sample_sweep_seed0 --model Qwen/Qwen3.5-9B
```

`report` prints, and writes `reports/summary__{model_tag}__{condition}.csv` and `cells__…csv`:

| column | what it is | use it for |
|---|---|---|
| `raw` | unweighted mean over the sampled items | nothing: the flat draw over-weights the tail on purpose |
| `balanced` ± `balanced_se` | each split's inverse-probability-weighted accuracy, averaged with equal weight per split; SE = sd across splits / √k | the headline "accuracy at n hops" |
| `standardized` | per-decade accuracy re-weighted to ONE reference popularity mix (the design-wide split-balanced distribution) over the decades every hop shares (≥ `--min-cell` items, default 30) | comparing hops at matched popularity: the depth effect with popularity held fixed |
| cells `acc` | split-balanced accuracy in one (hop, decade) cell; `zero` is the uncounted-head stratum | the accuracy-vs-popularity curve per hop |

- `balanced_se` treats a hop's splits as draws from the space of possible question types. It is
  kept even for a census hop, where every split was taken, because the question is about question
  types in general and not only these 10.
- The Wilson bands in the cells file ignore weights and clustering. Read them as rough.
- **Regressions on `log10(pv_geomean)` need no weights.** Selection was on the covariate, so run
  them unweighted and cluster standard errors by `split`.
- The figures from `analysis.sample_sweep` pool items unweighted per popularity bin, which is fine
  for a curve over popularity. Their headline `n` counts items, not independent items.
