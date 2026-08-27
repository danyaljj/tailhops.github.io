#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --array=0-11
#SBATCH --job-name=comptail-measure3
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err
#
# comptail 3-hop POOL measurement, over the extensions of every 2-hop chain already measured at
# MIN_POOL items or more. Four structural QLever queries per chain — pool, bridges, answers, head
# collisions — and NO PAGEVIEW PASS: this answers "how big is it and is it concentrated?", not
# "will it fill a factorial?". The popularity half stays where run_measure_pools.slurm left it, a
# per-chain button in the webapp and the screener's own job, because at ~8 min cold it costs ~30x
# what the whole structural measurement does.
#
# The candidate set is the point. `est_pool` is a ranking heuristic that runs 3.6x-75x low, so a
# 3-hop chain qualifies here by its PARENT: its first two relations must be a row in
# data/relgraph/measured*.csv with a real pool of MIN_POOL or more, which is also an upper bound on
# what the third hop can leave. Measured 2026-08-12 at MIN_POOL=20000: 551 qualifying 2-hop parents,
# 424 of them with viable extensions, and 38,959 extensions in all — against the 235,282 viable
# 3-hop skeletons `HOPS=3 sbatch scripts/run_measure_pools.slurm` would work through in est_pool
# order.
#
# Queue:
#   sbatch scripts/run_measure_3hop.slurm                  # every extension of a >=20k parent
#   MIN_POOL=50000 sbatch scripts/run_measure_3hop.slurm   # a stricter parent floor
#   TOP=2000 sbatch scripts/run_measure_3hop.slurm         # only the 2,000 best-projecting of them
#   RETRY_ERRORS=1 sbatch scripts/run_measure_3hop.slurm   # re-measure the rows that failed
#   sbatch --array=0-7 scripts/run_measure_3hop.slurm      # 8 shards instead of 4
#
# SCALE. A chain costs ~9-15 s measured (3-31 s over the chains already in measured.csv), so 38,959
# extensions are ~97-162 h of endpoint time, or ~24-40 h of walltime across the default 4-way array
# — two to four resubmits of this 12 h allocation. That is deliberate, exactly as in
# run_measure_pools.slurm: the run is resumable, so resubmitting is cheaper than asking for a longer
# allocation, and --array should go up before --time does. For contrast, screening these same
# chains WITH pageviews would be ~2,600-5,200 h, which is what this script exists to avoid paying
# before the pool sizes are known.
#
# RESUMABLE and SHARDED, identically to run_measure_pools.slurm and into the same files. Each row
# is appended to this shard's data/relgraph/measured.part-<i>.csv and flushed the moment it lands;
# a resubmit re-reads every part file plus measured.csv and skips whatever any shard already did.
# Each task strides the ranking (`rows[shard::of]`), so every shard draws the same mix of big and
# small chains. A chain the endpoint could not answer for is recorded as a row carrying the
# exception and is NOT retried by default; RETRY_ERRORS=1 when the endpoint itself was the problem.
#
# ONE ORDERING NOTE. The parent filter decides WHICH chains are measured; within them the order is
# still `est_pool`, so under TOP=N the band is est_pool's head — hub relations (P1792 category of
# associated people, P5137 item for this sense, P460 said to be the same as) that project big pools
# and concentrate on a handful of bridges. That does not matter when TOP=0 and every extension is
# measured anyway, which is why it is the default here.
#
# THE PARENT SET IS READ ONCE, AT STARTUP, before this run appends anything, so all four shards
# filter on the same measured.csv and a 3-hop row landing mid-run cannot change the candidate set
# underneath another shard. Re-running after a batch of new 2-hop measurements is what picks up
# newly-qualifying parents.
#
# CONCURRENCY is the limit, not the CPU: QLever answers 502 for the queries behind a heavy scan, so
# each task runs ONE query at a time and the array width is the only knob. 4 concurrent scans has
# been the working ceiling; if the logs fill with 502s, drop the array rather than adding retries.
# QUERY_TIMEOUT caps a single query at 90 s instead of the 300 s default, and a 3-hop scan is the
# shape that needs it — a pathological chain lands as an error row instead of eating the budget.

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

MIN_POOL="${MIN_POOL:-20000}"
HOPS="${HOPS:-3}"
TOP="${TOP:-0}"
SKIP="${SKIP:-0}"
WORKERS="${WORKERS:-1}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
OF="${SLURM_ARRAY_TASK_COUNT:-1}"
export COMPTAIL_WDQS_ENUM_TIMEOUT="${QUERY_TIMEOUT:-90}"

# Setup Environment
echo "Loading environment..."
# Conda activation scripts can reference optional unset vars, so disable nounset
# during activation only.
set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u

RETRY_FLAG=()
[ "${RETRY_ERRORS:-0}" = "1" ] && RETRY_FLAG=(--retry-errors)

N_DONE=$(cat data/relgraph/measured*.csv 2>/dev/null | grep -cv '^relations,' || true)
echo ">>> measure  hops=$HOPS  min_parent_pool=$MIN_POOL  top=$TOP  shard=$((SHARD + 1))/$OF"
echo ">>> query timeout=${COMPTAIL_WDQS_ENUM_TIMEOUT}s  rows_already_done=$N_DONE  (no pageviews)"
echo ">>> resumable: resubmit this exact command to continue after a timeout"

# Stop 30 minutes short of the 12h allocation, so the run finishes its in-flight chain and prints
# its summary instead of being killed mid-query.
python -u -m comptail.data.measure \
  --hops "$HOPS" \
  --extends-measured "$MIN_POOL" \
  --top "$TOP" \
  --skip "$SKIP" \
  --shard "$SHARD" \
  --of "$OF" \
  --workers "$WORKERS" \
  --max-seconds "${MAX_SECONDS:-41400}" \
  "${RETRY_FLAG[@]}"

echo ">>> measurements -> data/relgraph/measured.part-${SHARD}.csv"
echo ">>> the webapp reads every part file, so the ranking updates with no merge step:"
echo "      python -m webapp.server"
echo ">>> then screen the survivors WITH pageviews, which is the stage this one does not do:"
echo "      python -m comptail.data.screen --from-skeletons --hops 3 \\"
echo "          --extends-measured $MIN_POOL --top 40 --no-registry"
