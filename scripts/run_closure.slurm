#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --job-name=comptail-closure
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err
#
# comptail MEASUREMENT CLOSURE: every chain from 2 hops to N whose parent pool clears MIN_POOL,
# measured without an error row. This is the same four structural QLever queries per chain as
# run_measure_pools.slurm and NO PAGEVIEW PASS; what it adds is the closure discipline — a level is
# not enumerated until the level below it has a real measurement for every candidate.
#
# WHY THAT DISCIPLINE IS LOAD-BEARING, and not just tidiness. `measure.extends_measured` reads an
# errored row as pool 0, so a chain the endpoint refused to answer for proposes NO extensions at
# all — its entire subtree is silently pruned from every longer level. Measured 2026-08-15 there
# were 23,734 error rows on disk (6,879 at 2 hops, 13,940 at 3, 2,915 at 4), so the 3-hop and 4-hop
# candidate sets already on disk are missing the descendants of roughly 1,400 and 3,000 qualifying
# parents. Those rows are NOT pathological chains: 99.8% of them are `WDQS returned 429 after 5
# retries`, which is nginx rate-limiting the institutional egress IP, and a retry of four of them
# recovered three real pools on the first attempt.
#
# WHICH IS WHY THIS JOB RATE-LIMITS ITSELF ACROSS SHARDS. The 429 is a per-IP allowance every task
# of an array spends out of one bucket, so `measure.py`'s five-retry backoff can never win it back
# while eleven siblings keep the bucket empty — a 12-way array was measured burning 23% of its
# chains into error rows it would have to pay for again. COMPTAIL_QLEVER_MIN_INTERVAL_S puts a
# file-locked token bucket in front of every chain start on this host (comptail/data/qlimit.py), so
# the fleet's query rate is set by INTERVAL and not by the array width, and one 429 backs every
# process off at once. Raise the array only after INTERVAL is comfortable; the two knobs fight.
#
# Queue, in the order the plan reports them:
#   python -m comptail.data.closure status --min-pool 1000 --to-hops 4
#   python -m comptail.data.closure plan   --min-pool 1000 --to-hops 4 --shards 8
#   ENDPOINT=http://localhost:7001 PHASE=retry   HOPS=2 sbatch scripts/run_closure.slurm
#   python -m comptail.data.closure extend --hops 3 --min-pool 1000 --gzip   # LOGIN NODE, see below
#   ENDPOINT=http://localhost:7001 PHASE=measure HOPS=3 sbatch scripts/run_closure.slurm
#   ENDPOINT=http://localhost:7001 PHASE=retry   HOPS=3 sbatch scripts/run_closure.slurm
#
# Setting ENDPOINT switches the job from the shared endpoint's rate limit to the local endpoint's
# concurrency: WORKERS defaults to 64 and INTERVAL to 0. Without it the old public-endpoint
# defaults apply (1 worker, 4 s between chain starts).
#
# `extend` IS A LOGIN-NODE STEP, NEVER AN ARRAY TASK, for the same reason run_measure_4hop.slurm
# records: eight tasks would race to write one skeleton file. It also refuses to run while the
# level below it still has errors or unmeasured candidates, which is the check that keeps a pruned
# subtree from being baked into the next level's candidate set. It writes a
# skeletons-{n}hop.meta.json recording the floor it used, because the skeleton file itself does not
# say — an unrecorded floor reads as stale and gets re-enumerated rather than trusted.
#
# SCALE. Against the PUBLIC endpoint at MIN_POOL=1000 this was ~404 wall-h for hop 3 and ~11
# months for hop 4, which is what motivated the self-hosted index. Against the LOCAL one, measured
# 2026-08-16: 2-hop runs 12.4 chains/s at 32 workers with zero failures, 3-hop about 8.8/s on a
# mixed set. Real counts now that hops 2 and 3 are enumerated at the 1,000 floor:
#   hop 2  CLOSED   19,277 candidates, 3,223 at >=1k     (the retry recovered 6,876 rows)
#   hop 3  287,539 candidates, 248,580 still to measure  (~8-30 wall-h at 64 workers)
#   hop 4  not yet enumerated; projected ~5-6M chains from hop 3's 21.9% pass rate
# Read the hop-4 projection as provisional until hop 3 finishes — `plan` prices a level off the
# pass rate of whatever fraction of its parent is measured, so it moves as hop 3 fills in.
#
# RESUMABLE AND SHARDED like every other measure pass. Each task writes its own
# data/relgraph/measured.closure.{HOPS}hop.part-<i>.csv, which `measure.PART_GLOB` already reads as
# part of one view, so nothing needs merging and a resubmit skips whatever any shard finished. Each
# row is flushed as it lands, so a walltime kill loses at most the in-flight chain.

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

PHASE="${PHASE:-retry}"
HOPS="${HOPS:-2}"
MIN_POOL="${MIN_POOL:-1000}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
OF="${SLURM_ARRAY_TASK_COUNT:-1}"
OUT="data/relgraph/measured.closure.${HOPS}hop.part-${SHARD}.csv"

# A self-hosted endpoint has no shared allowance, so it takes concurrency instead of an interval;
# the two knobs are alternatives, never both — see scripts/qlever_build.sh.
ENDPOINT="${ENDPOINT:-}"
if [ -n "$ENDPOINT" ]; then
  export COMPTAIL_WDQS_ENUM_URL="$ENDPOINT"
  WORKERS="${WORKERS:-64}"
  INTERVAL="${INTERVAL:-0}"
  QUERY_TIMEOUT="${QUERY_TIMEOUT:-300}"
else
  WORKERS="${WORKERS:-1}"
  INTERVAL="${INTERVAL:-4.0}"
  QUERY_TIMEOUT="${QUERY_TIMEOUT:-90}"
fi
# Seconds between chain starts across EVERY process on this host, which is the shared endpoint's
# real budget and is left at 0 against a local one.
export COMPTAIL_QLEVER_MIN_INTERVAL_S="$INTERVAL"
export COMPTAIL_QLEVER_PENALTY_S="${PENALTY:-30}"
export COMPTAIL_WDQS_ENUM_TIMEOUT="$QUERY_TIMEOUT"

case "$PHASE" in
  retry|measure) ;;
  *) echo "ERROR: PHASE must be retry or measure, not '$PHASE'" >&2; exit 1 ;;
esac

# Setup Environment
echo "Loading environment..."
# Conda activation scripts can reference optional unset vars, so disable nounset
# during activation only.
set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u

echo ">>> closure  phase=$PHASE  hops=$HOPS  min_pool=$MIN_POOL  shard=$((SHARD + 1))/$OF"
echo ">>> endpoint=${COMPTAIL_WDQS_ENUM_URL:-<default public>}  workers=$WORKERS"
echo ">>> fleet interval=${COMPTAIL_QLEVER_MIN_INTERVAL_S}s  timeout=${COMPTAIL_WDQS_ENUM_TIMEOUT}s"
echo ">>> resumable: resubmit this exact command to continue after a timeout"

# Stop 30 minutes short of the 12h allocation, so the run finishes its in-flight chain and prints
# its summary instead of being killed mid-query.
python -u -m comptail.data.closure "$PHASE" \
  --hops "$HOPS" \
  --min-pool "$MIN_POOL" \
  --shard "$SHARD" \
  --of "$OF" \
  --workers "$WORKERS" \
  --out "$OUT" \
  --max-seconds "${MAX_SECONDS:-41400}"

echo ">>> measurements -> $OUT"
echo ">>> where the closure now stands:"
echo "      python -m comptail.data.closure status --min-pool $MIN_POOL --to-hops 4"
