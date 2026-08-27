#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --array=0-7
#SBATCH --job-name=comptail-shapes
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err
#
# comptail INTERSECT track: what two MULTI-VALUED relations actually share, measured rather than
# estimated. This is the shape the pipeline has been structurally blind to, not a shape it ranked
# badly — `relgraph.reject_hop` drops any property with single_frac < 0.5 from the linear cross
# product outright, so all 46,412 measured entity-terminal chains are single-valued and an
# intersection, which needs a multi-valued rendezvous, has never had a single candidate.
#
# WHY IT IS MEASURED AND NOT ESTIMATED. An intersection's true size is `sum_m d_A(m).d_B(m)`, a
# second moment dominated by high-degree rendezvous nodes, where `pargraph.class_overlap` is a
# first-moment class dot product that assumes independence — which is why the shipped parallel file
# ranks `P2860` cites work (313M triples) at the top of every intersect board. At 98 askable
# multi-valued relations the whole cross product is only 4,753 pairs, so measuring costs less than
# making the estimator right would. `class_overlap` stays for the webapp's live composer, where
# nothing is measured.
#
# Queue:
#   ENDPOINT=http://localhost:7001 sbatch scripts/run_shapes.slurm          # all 4,753 pairs
#   ENDPOINT=http://localhost:7001 LIMIT=200 sbatch scripts/run_shapes.slurm
#   ENDPOINT=http://localhost:7001 RETRY_ERRORS=1 sbatch scripts/run_shapes.slurm
#   python -m comptail.data.shapes --list --limit 30                        # read the board back
#
# SCALE. Measured 2026-08-17 against the local index, one query per pair returning the rendezvous
# count and both head counts: 0.6-0.8 s for a narrow pair, 19 s for `P2860 x P921`, and 62 s for
# `P101 x P106` — the cost is NOT monotone in property size, it is QLever's planner, so a per-pair
# timeout with recorded error rows is the only workable bound. Budget ~15 s/pair on average, i.e.
# ~20 endpoint-hours, ~40 minutes across this 8-way array.
#
# CONCURRENCY IS THE FLEET BUDGET, not the array width. The local index answers about 32 concurrent
# queries and returns its own 429 past that; a 32-way array at 32 workers each is 1,024 in flight
# and burns a quarter of its chains into error rows, measured. WORKERS therefore defaults to
# LOCAL_CONCURRENCY / array width, so widening the array never raises the load.
#
# RESUMABLE. Each pair is appended to its shard's part file the moment it lands, and a resubmit
# reads every part file and skips whatever any shard already did. An endpoint failure is a recorded
# row and is not retried unless RETRY_ERRORS=1.

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

SHARD="${SLURM_ARRAY_TASK_ID:-0}"
OF="${SLURM_ARRAY_TASK_COUNT:-1}"
LOCAL_CONCURRENCY="${LOCAL_CONCURRENCY:-32}"
export COMPTAIL_WDQS_ENUM_TIMEOUT="${QUERY_TIMEOUT:-90}"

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
[ -n "${LIMIT:-}" ] && EXTRA_FLAGS+=(--limit "$LIMIT")

echo ">>> shapes --intersect  shard=$((SHARD + 1))/$OF  workers=$WORKERS"
echo ">>> endpoint=${COMPTAIL_WDQS_ENUM_URL:-<default public>}  timeout=${COMPTAIL_WDQS_ENUM_TIMEOUT}s"
echo ">>> resumable: resubmit this exact command to continue after a timeout"

# Stop 30 minutes short of the 12h allocation, so the run finishes its in-flight pair and prints
# its summary instead of being killed mid-query.
python -u -m comptail.data.shapes \
  --intersect \
  --shard "$SHARD" \
  --of "$OF" \
  --workers "$WORKERS" \
  --max-seconds "${MAX_SECONDS:-41400}" \
  "${EXTRA_FLAGS[@]}"

echo ">>> intersections -> data/relgraph/intersect.part-${SHARD}.csv"
echo ">>> read the board back with: python -m comptail.data.shapes --list --limit 30"
