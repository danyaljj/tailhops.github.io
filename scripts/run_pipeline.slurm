#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --time=24:00:00
#SBATCH --job-name=comptail-pipeline
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%j.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%j.err
#
# comptail DATA half: screen -> build -> validate -> pageviews -> stratify.
# No GPU and no model — this is SPARQL plus one serial HTTP loop against the
# Wikimedia REST API, so 2 CPUs is plenty. It stops before any eval stage on
# purpose: the design's per-cell counts should be reviewed before ~200h of GPU
# and search budget is committed to sweeping it.
#
# Queue:
#   sbatch scripts/run_pipeline.slurm film_director_birthplace
#   sbatch scripts/run_pipeline.slurm film_director_birthplace Qwen/Qwen3.5-9B 0
#   PER_CELL=1000 sbatch scripts/run_pipeline.slurm film_director_birthplace
#   FROM=pageviews sbatch scripts/run_pipeline.slurm film_director_birthplace
#
# RESUMABLE. Every stage is gated on its own output, so resubmitting the SAME
# command skips what already finished and continues where it stopped. The
# pageview stage streams rows to CSV and caches every API response in
# data/cache/pageviews.sqlite, so a resumed job re-fetches nothing.
#
# NO JOB ARRAY, deliberately, for the same reason build_pageviews.slurm has
# none: the pageviews endpoint enforces a SUSTAINED cap far below its burst
# allowance. Measured on this pool — 8 unthrottled workers hit 120 req/s for a
# couple hundred titles, then every request came back 429 (Retry-After: 11) and
# the effective rate COLLAPSED to ~6 req/s, slower than serial. Even 4 workers
# capped at 10 req/s degraded to 4.3 req/s. Serial sustains ~4 req/s, which is
# the endpoint's real ceiling. Leave it serial.
#
# Scale for film_director_birthplace (112,717 items):
#   ~143k distinct entities @ ~4 req/s ~= 10h, hence --time=24:00:00. The
#   screen and build stages are minutes; stratify is seconds.
#
# The per-cell contract is enforced, not hoped for: the pipeline passes
# --min-cell equal to --per-cell, so a pool that cannot fill the design exits
# non-zero here instead of silently shipping a thin one (which is what left
# work_author_school_year_stratified at 528/cell).

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

DATASET="${1:-film_director_birthplace}"
MODEL="${2:-Qwen/Qwen3.5-9B}"
SEED="${3:-0}"
PER_CELL="${PER_CELL:-2000}"
FROM="${FROM:-screen}"
TO="${TO:-stratify}"

# Setup Environment
echo "Loading environment..."
# Conda activation scripts can reference optional unset vars, so disable nounset
# during activation only.
set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u

echo ">>> pipeline  dataset=$DATASET  per_cell=$PER_CELL  stages=$FROM..$TO"
python -u -m comptail.pipeline \
  --dataset "$DATASET" \
  --model "$MODEL" \
  --per-cell "$PER_CELL" \
  --seed "$SEED" \
  --from "$FROM" \
  --to "$TO"

DESIGN="$(python -m comptail.data.paths items "${DATASET}_stratified" --relative)"
if [ -f "$DESIGN" ]; then
  echo ">>> design: $(wc -l < "$DESIGN") items -> $DESIGN"
  echo ">>> rendering the popularity histogram and the cell occupancy chart"
  python -m comptail.analysis.plots freq-hist-compare --dataset "$DATASET" || true
  python -m comptail.analysis.plots cell-occupancy --dataset "$DATASET" || true
fi

cat <<EOF

>>> data half complete. Review the per-cell counts above, then commit GPU time:
      sbatch scripts/run_reasoning_sweep.slurm ${DATASET}_stratified $MODEL $SEED
      sbatch scripts/run_search_sweep.slurm    ${DATASET}_stratified $MODEL $SEED
    and once both ladders finish:
      python -m comptail.analysis.report --dataset ${DATASET}_stratified --model $MODEL
EOF
