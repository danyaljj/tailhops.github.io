#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --job-name=comptail-measure
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err
#
# comptail bulk pool measurement: run the screener's four STRUCTURAL QLever queries for every
# viable chain skeleton in data/relgraph/, so the webapp can rank candidates by a real pool size
# instead of by `est_pool`, the ranking heuristic that runs 3.6x-75x low and is never displayed.
# No pageviews, no GPU, no model — the popularity pass stays a per-chain button in the app, since
# it costs ~8 minutes cold against these ~15 seconds.
#
# Queue:
#   sbatch scripts/run_measure_pools.slurm                    # every viable 2-hop skeleton
#   HOPS=3 sbatch scripts/run_measure_pools.slurm             # the 3-hop extensions instead
#   HOPS=0 TOP=5000 sbatch scripts/run_measure_pools.slurm    # the 5,000 best of any length
#   RETRY_ERRORS=1 sbatch scripts/run_measure_pools.slurm     # re-measure the rows that failed
#   sbatch --array=0-7 scripts/run_measure_pools.slurm        # 8 shards instead of 4
#
# SCALE, and why the default is 2-hop. The built skeleton file holds 19,277 viable 2-hop and
# 235,282 viable 3-hop skeletons, and a chain costs ~9-15 s measured (3-31 s over the chains already
# in measured.csv). So the 2-hop cross product is ~48-80 h of endpoint time and the 3-hop one is
# ~1,000 h. Across the default 4-way array that is ~12-20 h of walltime for 2-hop — over the 12 h
# limit on purpose, because the run is resumable and resubmitting is cheaper than asking for a
# longer allocation. Raise --array before raising --time. For contrast, the screener's PAGEVIEW
# pass at ~8 min cold would be ~4 years over the same 19,277, which is why it stays a per-chain
# button in the webapp and nothing here fetches a pageview.
#
# RESUMABLE, and that is what makes the arithmetic above survivable. Each chain's row is appended
# to its shard's part file and flushed the moment it lands, so a walltime kill loses at most the
# in-flight chain; a resubmit re-reads every part file plus measured.csv and skips whatever any
# shard already did. A chain the endpoint could not answer for is recorded as a row carrying the
# exception rather than aborting the run, and is NOT retried by default — over a cross product this
# size a pathological skeleton would otherwise eat the budget on every resubmit. RETRY_ERRORS=1
# when the endpoint itself was the problem.
#
# SHARDING. Each array task strides the ranking (`rows[shard::of]`), so every shard draws the same
# mix of big and small chains and they finish together. Shards write
# data/relgraph/measured.part-<i>.csv rather than contending for one file, because concurrent
# appends to a shared-FS csv are not safe; nothing needs merging afterwards, since both the webapp
# and this CLI read every part file as one view.
#
# CONCURRENCY is the real limit, not the CPU. QLever is a shared endpoint that has been seen to
# answer 502 for the next few queries behind a heavy scan, so each task runs ONE query at a time
# (--workers 1) and the array width is the only concurrency knob. 4 concurrent scans has been the
# working ceiling; if the logs fill with 502s, drop the array rather than adding retries.
# QUERY_TIMEOUT caps a single query at 90 s instead of the 300 s default, since over 19k skeletons
# a handful of pathological scans would otherwise dominate the run — they land as error rows.

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

HOPS="${HOPS:-2}"
TOP="${TOP:-0}"
SKIP="${SKIP:-0}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
OF="${SLURM_ARRAY_TASK_COUNT:-1}"
export COMPTAIL_WDQS_ENUM_TIMEOUT="${QUERY_TIMEOUT:-90}"

# ENDPOINT swaps the shared endpoint's per-IP rate limit for the local index's concurrency, the
# same switch run_closure.slurm makes; without it the old public-endpoint defaults apply.
#
# WORKERS IS PER TASK AND THE ARRAY MULTIPLIES IT, which is the trap. The local index answers ~32
# concurrent queries and returns its own 429 past that, so a 32-way array at 32 workers each is
# 1,024 in flight and burns a quarter of its chains into error rows — measured. The default is
# therefore the FLEET budget divided by the array width, so widening the array never raises the
# load; set WORKERS explicitly only to go under it.
LOCAL_CONCURRENCY="${LOCAL_CONCURRENCY:-32}"
if [ -n "${ENDPOINT:-}" ]; then
  export COMPTAIL_WDQS_ENUM_URL="$ENDPOINT"
  WORKERS="${WORKERS:-$(( LOCAL_CONCURRENCY / OF > 0 ? LOCAL_CONCURRENCY / OF : 1 ))}"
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

EXTRA_FLAGS=()
[ "${RETRY_ERRORS:-0}" = "1" ] && EXTRA_FLAGS+=(--retry-errors)
# BACKFILL inverts the todo set: rows that ARE measured and are missing a newer column, topped up
# with the one query that column needs instead of a whole re-measurement.
[ "${BACKFILL:-0}" = "1" ] && EXTRA_FLAGS+=(--backfill)
[ -n "${MIN_POOL:-}" ] && EXTRA_FLAGS+=(--min-pool "$MIN_POOL")
[ -n "${MIN_TOP1:-}" ] && EXTRA_FLAGS+=(--min-top1 "$MIN_TOP1")

N_DONE=$(cat data/relgraph/measured*.csv 2>/dev/null | grep -cv '^relations,' || true)
echo ">>> measure  hops=$HOPS  top=$TOP  shard=$((SHARD + 1))/$OF  workers=$WORKERS"
echo ">>> endpoint=${COMPTAIL_WDQS_ENUM_URL:-<default public>}  backfill=${BACKFILL:-0}"
echo ">>> query timeout=${COMPTAIL_WDQS_ENUM_TIMEOUT}s  rows_already_done=$N_DONE"
echo ">>> resumable: resubmit this exact command to continue after a timeout"

# Stop 30 minutes short of the 12h allocation, so the run finishes its in-flight chain and prints
# its summary instead of being killed mid-query.
python -u -m comptail.data.measure \
  --hops "$HOPS" \
  --top "$TOP" \
  --skip "$SKIP" \
  --shard "$SHARD" \
  --of "$OF" \
  --workers "$WORKERS" \
  --max-seconds "${MAX_SECONDS:-41400}" \
  "${EXTRA_FLAGS[@]}"

echo ">>> measurements -> data/relgraph/measured.part-${SHARD}.csv"
echo ">>> the webapp reads every part file, so the ranking updates with no merge step:"
echo "      python -m webapp.server"
