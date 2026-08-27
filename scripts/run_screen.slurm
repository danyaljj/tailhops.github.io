#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --time=12:00:00
#SBATCH --job-name=comptail-screen
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%j.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%j.err
#
# comptail candidate screen: rank every chain skeleton in SCREEN_CANDIDATES by the
# per-cell yield it would give a balanced factorial, BEFORE any pageview pass or
# GPU sweep is paid for. Writes data/screen_report.csv.
#
# No GPU and no model — this is a handful of QLever queries per candidate plus a
# pageview subsample, so 2 CPUs is plenty.
#
# Queue:
#   sbatch scripts/run_screen.slurm                          # whole registry
#   sbatch scripts/run_screen.slurm film_director_school_year  # one candidate
#   SAMPLE_N=800 sbatch scripts/run_screen.slurm             # tighter projection CI
#   FRESH=1 sbatch scripts/run_screen.slurm                  # rescreen everything
#   FROM_SKELETONS=12 sbatch scripts/run_screen.slurm        # + the 12 best relgraph skeletons
#   FROM_SKELETONS=70 SKIP_RANKS=59 sbatch scripts/run_screen.slurm   # ranks 60-129 instead
#
# FROM_SKELETONS=N appends the N best-projecting skeletons from data/relgraph/ to the hand-written
# registry. Their templates are GENERATED and provisional, which is safe here because screening
# uses ChainSpec.where_lines and never renders one — but review the wording before building a pool.
#
# SKIP_RANKS matters more than it looks. `est_pool` ranks by projected SIZE, and measured on the
# built file the very top is geography and naming hubs (country > anthem, given name > language of
# work) that fail on bridge concentration or a flat popularity axis. Every pool that has actually
# screened well sits at rank 71-279 of 19,277 viable 2-hop skeletons, so the band below the head is
# where the real candidates are — screening ranks 1-12 measured twelve chains and passed none.
#
# RESUMABLE. Each candidate's row is appended to the csv and flushed the moment it
# finishes, and a rerun skips candidates already in the report, so a walltime kill
# loses at most the in-flight candidate. Every pageview response is cached in
# data/cache/pageviews.sqlite, so even a rescreen re-fetches almost nothing. Use
# FRESH=1 only when a candidate's DEFINITION changed; a stale row is otherwise kept.
#
# NO JOB ARRAY, deliberately, for the same reason build_pageviews.slurm has none:
# the candidates would contend for one per-IP allowance against both QLever and the
# pageviews endpoint, and the latter enforces a SUSTAINED cap far below its burst
# allowance (measured: 8 unthrottled workers collapsed to ~6 req/s, slower than
# serial's ~4 req/s). Screening candidates in parallel would make every one slower.
#
# Scale: ~4 QLever queries plus SAMPLE_N*~2.2 pageview calls per candidate, so
# roughly 15-20 min for an uncached candidate at SAMPLE_N=400 and ~3h for the ten
# in the registry. --time=12:00:00 is headroom for an overnight run.
#
# Reading the output: `per-cell` is the projected size of the binding all-tail cell
# and PASS/FAIL is gated on TARGET_PER_CELL. The work_author_birthplace row is marked CALIB
# rather than judged — it is there because a projection only means something read
# against a pool whose realised per-cell count (2,170) is already known.

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

CANDIDATES=("${@:-all}")
SAMPLE_N="${SAMPLE_N:-400}"
REPORT="${REPORT:-data/screen_report.csv}"

# Setup Environment
echo "Loading environment..."
# Conda activation scripts can reference optional unset vars, so disable nounset
# during activation only.
set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u

FRESH_FLAG=()
[ "${FRESH:-0}" = "1" ] && FRESH_FLAG=(--fresh)

N_DONE=0
[ -f "$REPORT" ] && N_DONE=$(( $(wc -l < "$REPORT") - 1 ))
echo ">>> screen  candidates=${CANDIDATES[*]}  sample_n=$SAMPLE_N  rows_already_done=$N_DONE"
echo ">>> resumable: resubmit this exact command to continue after a timeout"

SKELETON_FLAGS=()
[ -n "${FROM_SKELETONS:-}" ] && SKELETON_FLAGS=(--from-skeletons --top "$FROM_SKELETONS"
                                                --skip "${SKIP_RANKS:-0}")

python -u -m comptail.data.screen \
  --candidates "${CANDIDATES[@]}" \
  --sample-n "$SAMPLE_N" \
  "${SKELETON_FLAGS[@]}" \
  --out "$REPORT" \
  "${FRESH_FLAG[@]}"

echo ">>> screen report -> $REPORT"
echo ">>> a PASS row can be promoted into CHAIN_SPECS unchanged, then:"
echo "      sbatch scripts/run_pipeline.slurm <candidate>"
