#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=72:00:00
#SBATCH --array=0-11
#SBATCH --job-name=comptail-measure4
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err
#
# comptail 4-hop POOL measurement, over the extensions of every 3-hop chain already measured at
# MIN_POOL items or more. Four structural QLever queries per chain — pool, bridges, answers, head
# collisions — and NO PAGEVIEW PASS, exactly as in run_measure_3hop.slurm: this answers "how big is
# it and is it concentrated?", not "will it fill a factorial?".
#
# THE CANDIDATE SET COMES FROM A FILE THIS SCRIPT DOES NOT BUILD, which is the one way this job
# differs from its 2-hop and 3-hop predecessors. data/relgraph/skeletons.csv.gz stops at 3 hops —
# `relgraph.build_skeletons` enumerates the ordered pair cross product and extends its head once —
# so a 4-hop candidate has to be enumerated first, by the parent rule rather than by est_pool:
#
#   python -m comptail.data.relgraph extend --extends-measured 20000 --prefix-hops 3 --gzip
#
# That is a ~2.5 min single-process step on the login node and it must NOT run inside this array,
# where 12 tasks would race to write one file. Measured 2026-08-14 at MIN_POOL=20000: 1,516 of the
# 25,019 measured 3-hop chains qualify as parents, and extending each by every usable property
# gives 2,798,536 skeletons (48.9 MB gzipped) of which 135,302 are VIABLE, spread over 1,325
# parents. Reject shares: thin_property 41.3%, low_diversity 30.7%, nonentity_middle 12.6%,
# no_composition 5.6%, multi_valued 4.7%, same_property 0.16%, not_measured 0.14%, inverse_pair
# 0.02% — the whole cross product is written out with its reason, so the file is the complete
# record rather than a shortlist.
#
# Queue:
#   sbatch scripts/run_measure_4hop.slurm                  # every extension of a >=20k parent
#   MIN_POOL=50000 sbatch scripts/run_measure_4hop.slurm   # a stricter parent floor, see below
#   TOP=5000 sbatch scripts/run_measure_4hop.slurm         # only the 5,000 best-projecting of them
#   RETRY_ERRORS=1 sbatch scripts/run_measure_4hop.slurm   # re-measure the rows that failed
#   sbatch --array=0-23 scripts/run_measure_4hop.slurm     # 24 shards instead of 12
#
# MIN_POOL IS READ HERE ONLY TO PICK THE SKELETON FILE'S NAME AND TO RE-ASSERT THE PARENT FLOOR.
# The floor that actually chose the candidates was the one passed to `extend`; raising MIN_POOL on
# this job narrows an already-enumerated set, and lowering it cannot widen it — re-run `extend`
# for that. The --extends-measured flag is passed anyway so a mismatched pair fails loudly rather
# than measuring parents the operator thought were excluded.
#
# SCALE, and it is the largest pass in the repo. A 4-hop chain costs ~2-25 s measured (an empty
# chain answers in 2-3 s, a live one took 23 s on the first three sampled), so 135,302 extensions
# are ~340-560 h of endpoint time, or ~28-47 h of walltime across the default 12-way array — three
# to four resubmits of this 12 h allocation. That is deliberate, exactly as in the 2-hop and 3-hop
# files: the run is resumable, so resubmitting is cheaper than asking for a longer allocation, and
# --array should go up before --time does. Screening these same chains WITH pageviews would be
# ~9,000-18,000 h, which is what this script exists to avoid paying before the pool sizes are known.
#
# RESUMABLE and SHARDED like its predecessors, but INTO ITS OWN PART FILES. This job writes
# data/relgraph/measured.4hop.part-<i>.csv rather than measured.part-<i>.csv, because those are the
# 3-hop pass' and two processes appending to one csv on a shared FS is exactly the corruption the
# per-shard scheme exists to prevent — a 3-hop resubmit and this job would otherwise collide shard
# for shard. Nothing needs merging: `measure.PART_GLOB` is `measured*.csv`, so both CLIs and the
# webapp already read every part file as one view, and a resubmit re-reads all of them and skips
# whatever any shard already did. Each row is flushed the moment it lands, so a walltime kill loses
# at most the in-flight chain. A chain the endpoint could not answer for is recorded as a row
# carrying the exception and is NOT retried by default; RETRY_ERRORS=1 when the endpoint itself was
# the problem.
#
# THE ORDERING NOTE MATTERS MORE HERE THAN AT 3 HOPS. The parent filter decides WHICH chains are
# measured, but within them the order is still `est_pool`, whose 4-hop head is hub relations —
# P5137 item for this sense, P407 language of work or name, P735 given name, P1792 category of
# associated people — that project big pools onto a handful of bridges. At 3 hops that was harmless
# because TOP=0 finished the set inside one or two resubmits; here the set needs three or four, so
# the FIRST allocation is spent almost entirely on hub chains and an early read of the results will
# look worse than the set really is. Judge the pass on the completed set, or raise MIN_POOL and
# re-run `extend` to shrink it, rather than reading the head of the ranking as a verdict.
#
# CONCURRENCY is the limit, not the CPU: QLever answers 502 for the queries behind a heavy scan, so
# each task runs ONE query at a time and the array width is the only knob. 12 shards is what the
# 3-hop pass sustained; if the logs fill with 502s, drop the array rather than adding retries.
# QUERY_TIMEOUT caps a single query at 90 s instead of the 300 s default, and a 4-hop scan is the
# shape that most needs it — a pathological chain lands as an error row instead of eating the
# budget.

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

MIN_POOL="${MIN_POOL:-20000}"
HOPS="${HOPS:-4}"
TOP="${TOP:-0}"
SKIP="${SKIP:-0}"
WORKERS="${WORKERS:-1}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
OF="${SLURM_ARRAY_TASK_COUNT:-1}"
OUT="data/relgraph/measured.4hop.part-${SHARD}.csv"
export COMPTAIL_WDQS_ENUM_TIMEOUT="${QUERY_TIMEOUT:-90}"

# Setup Environment
echo "Loading environment..."
# Conda activation scripts can reference optional unset vars, so disable nounset
# during activation only.
set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u

SKELETONS=$(python -c "from comptail.data import relgraph; print(relgraph.skeleton_path_for($HOPS))")
if [ ! -f "$SKELETONS" ]; then
  echo "ERROR: no ${HOPS}-hop skeleton file at $SKELETONS" >&2
  echo "       build it once on the login node, NOT inside this array:" >&2
  echo "       python -m comptail.data.relgraph extend \\" >&2
  echo "           --extends-measured $MIN_POOL --prefix-hops $((HOPS - 1)) --gzip" >&2
  exit 1
fi

RETRY_FLAG=()
[ "${RETRY_ERRORS:-0}" = "1" ] && RETRY_FLAG=(--retry-errors)

N_DONE=$(cat data/relgraph/measured*.csv 2>/dev/null | grep -cv '^relations,' || true)
echo ">>> measure  hops=$HOPS  min_parent_pool=$MIN_POOL  top=$TOP  shard=$((SHARD + 1))/$OF"
echo ">>> skeletons=$SKELETONS"
echo ">>> query timeout=${COMPTAIL_WDQS_ENUM_TIMEOUT}s  rows_already_done=$N_DONE  (no pageviews)"
echo ">>> resumable: resubmit this exact command to continue after a timeout"

# Stop 30 minutes short of the 12h allocation, so the run finishes its in-flight chain and prints
# its summary instead of being killed mid-query.
python -u -m comptail.data.measure \
  --hops "$HOPS" \
  --extends-measured "$MIN_POOL" \
  --prefix-hops "$((HOPS - 1))" \
  --top "$TOP" \
  --skip "$SKIP" \
  --shard "$SHARD" \
  --of "$OF" \
  --workers "$WORKERS" \
  --out "$OUT" \
  --max-seconds "${MAX_SECONDS:-41400}" \
  "${RETRY_FLAG[@]}"

echo ">>> measurements -> $OUT"
echo ">>> the webapp reads every part file, so the ranking updates with no merge step:"
echo "      python -m webapp.server"
echo ">>> then screen the survivors WITH pageviews, which is the stage this one does not do:"
echo "      python -m comptail.data.screen --from-skeletons --hops 4 \\"
echo "          --extends-measured $MIN_POOL --prefix-hops 3 --top 40 --no-registry"
