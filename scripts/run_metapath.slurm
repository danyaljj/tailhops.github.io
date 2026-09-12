#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=3-00:00:00
#SBATCH --job-name=comptail-metapath
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err
#
# comptail metapath mining: what paths REAL entities have, counted by walking a stratified sample of
# heads through the local index. This is the inverse of `relgraph`, which proposes 3.3M skeletons
# from the schema and then spends its whole budget testing which of them exist; here existence is
# observed first and the schema only names what was seen.
#
# Queue, in order — each stage reads the one before it:
#   ENDPOINT=http://localhost:7001 PHASE=sample sbatch scripts/run_metapath.slurm
#   ENDPOINT=http://localhost:7001 PHASE=walk   sbatch --array=0-7 scripts/run_metapath.slurm
#   ENDPOINT=http://localhost:7001 PHASE=walk HOPS=8 sbatch --array=0-7 scripts/run_metapath.slurm
#   PHASE=count sbatch scripts/run_metapath.slurm            # offline, no endpoint
#   python -m comptail.data.metapath top --limit 30          # read the board back
#
# WHY 8 WORKERS AND NOT 32. These are unbound-predicate multi-joins over a VALUES batch, not the
# light per-chain counts `run_measure_pools.slurm` issues — measured at ~20 s each against ~0.13 s
# for an intersect pair. A heavy scan 502s what is queued behind it, so the concurrency here is
# deliberately a quarter of the fleet budget the other jobs use.
#
# STRATIFICATION IS BY CLASS, NOT BY PAGEVIEWS, and that is the default rather than a preference:
# equal counts per head `P31` class is free of `freq/` entirely and attacks the failure CLAUDE.md
# names directly ("one skeleton is several pools" — `P61` is 82.3% asteroids). THE LOAD-BEARING
# CAVEAT: the walk selects the SKELETON, never the ITEMS. A promoted metapath is enumerated in full
# by `chains.py` and stratified off the whole pool, so the design stays a design; if sampled heads
# ever leaked into a built pool the popularity axis would be selected on and the analysis circular.
#
# DEPTH. `HOPS=8` is not the 2-hop walk run four more times: an unbound walk dies at 4 hops, so
# past `--free-hops` a level BINDS the paths the level below observed (a `VALUES (?p1 .. ?pk)`
# block) and the search becomes a per-class beam of `--beam` paths, split `--prefix-chunk` at a
# time. Past `--strict-hops` the query also asks only its TERMINAL for an enwiki article — the
# join count, not the traversal, is what the planner chokes on (measured: 120.6 s against 3.3 s
# on the same depth-5 query) — so a deep count is optimistic about its intermediate nodes and
# says so in the row's `sitelinks` column. `RESUME=1` carries on from the deepest level already
# in the part file, which is what makes a depth-8 run resumable across allocations.
#
# SCALE. 100 classes x 500 heads = 50,000 heads. The sample is one extent count plus 8 spread
# offsets per class (~800 queries, threaded); the walk is one query per (class batch, depth,
# entity-or-literal terminal), i.e. ~800 at 2 hops, ~20 s each, so ~5 endpoint-hours and ~40 min
# across an 8-way array. `count` is offline arithmetic over the part files and takes seconds.
#
# SHARDING is by CLASS, not by head, so every shard walks whole strata and a batch never spans two
# classes — the head class is read off the batch rather than grouped on, which is what keeps the
# query one GROUP BY over the path alone.

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

PHASE="${PHASE:-walk}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
OF="${SLURM_ARRAY_TASK_COUNT:-1}"
export COMPTAIL_WDQS_ENUM_TIMEOUT="${QUERY_TIMEOUT:-300}"

# The fleet budget divided by the array width, so widening the array never raises the load; see
# run_measure_pools.slurm for the 1,024-concurrent-query trap this default exists to close.
WALK_CONCURRENCY="${WALK_CONCURRENCY:-8}"
if [ -n "${ENDPOINT:-}" ]; then
  export COMPTAIL_WDQS_ENUM_URL="$ENDPOINT"
  WORKERS="${WORKERS:-$(( WALK_CONCURRENCY / OF > 0 ? WALK_CONCURRENCY / OF : 1 ))}"
else
  WORKERS="${WORKERS:-1}"
fi
export COMPTAIL_QLEVER_MIN_INTERVAL_S="${INTERVAL:-0}"

# Setup Environment
echo "Loading environment..."
# Conda activation scripts can reference optional unset vars, so disable nounset
# during activation only.
set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u

echo ">>> metapath $PHASE  shard=$((SHARD + 1))/$OF  workers=$WORKERS"
echo ">>> endpoint=${COMPTAIL_WDQS_ENUM_URL:-<default public>}  timeout=${COMPTAIL_WDQS_ENUM_TIMEOUT}s"

case "$PHASE" in
  sample)
    python -u -m comptail.data.metapath sample \
      --n "${HEADS:-50000}" \
      --classes "${CLASSES:-100}" \
      --stratify "${STRATIFY:-class}" \
      --workers "$WORKERS"
    echo ">>> heads -> data/relgraph/metapath_heads.csv"
    ;;
  walk)
    # Stop 30 minutes short of the allocation, so an in-flight batch finishes and the count prints.
    python -u -m comptail.data.metapath walk \
      --hops "${HOPS:-2}" \
      --free-hops "${FREE_HOPS:-2}" \
      --beam "${BEAM:-25}" \
      ${RESUME:+--resume} \
      --shard "$SHARD" \
      --of "$OF" \
      --workers "$WORKERS" \
      --max-seconds "${MAX_SECONDS:-257400}"
    echo ">>> observed paths -> data/relgraph/metapath_edges.part-${SHARD}.csv"
    ;;
  count)
    python -u -m comptail.data.metapath count \
      --min-support "${MIN_SUPPORT:-100}" \
      --max-fanout "${MAX_FANOUT:-4.0}" \
      --min-answer-rate "${MIN_ANSWER_RATE:-0.1}"
    echo ">>> metapaths -> data/relgraph/metapaths.csv"
    echo ">>> read the board back with: python -m comptail.data.metapath top --limit 30"
    ;;
  *)
    echo "unknown PHASE=$PHASE (want sample|walk|count)" >&2
    exit 1
    ;;
esac
