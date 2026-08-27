#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --time=24:00:00
#SBATCH --job-name=comptail-pageviews
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%j.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%j.err
#
# comptail freq stage: Wikipedia pageviews for the templated dataset.
# Builds data/freq_table_{dataset}.{csv,parquet} — the popularity axis (the
# INDEPENDENT variable). No GPU, no model: this is one serial HTTP loop against
# the Wikimedia REST API, so 2 CPUs is plenty.
#
# Queue:
#   sbatch scripts/build_pageviews.slurm
#   sbatch scripts/build_pageviews.slurm work_author_birthplace     # explicit dataset
#
# RESUMABLE — this is the whole point. Rows stream to CSV as they complete and
# every API response is cached in data/cache/pageviews.sqlite, so if the job dies
# or hits the wall clock, resubmitting the SAME command picks up where it left off
# and re-fetches nothing. Reruns after a completed build make zero network calls.
#
# NO JOB ARRAY, deliberately. Unlike the eval sweeps, parallel tasks would not
# help: the pageviews endpoint rate-limits per client and enforces a SUSTAINED cap
# far below its burst allowance. Measured on this pool — 8 unthrottled workers hit
# 120 req/s for a couple hundred titles, then every request came back 429
# (Retry-After: 11) and the effective rate COLLAPSED to ~6 req/s, slower than
# serial. Even 4 workers capped at 10 req/s degraded to 4.3 req/s. The serial path
# sustains ~4 req/s, which is the endpoint's real ceiling; reactive backoff cannot
# ride out a sustained cap, it only exhausts retries. Fanning this across array
# tasks would just 429 every task (and hammer a public API). Leave it serial.
#
# Scale for work_author_birthplace (all-works pool, 71,468 items):
#   104,601 distinct entities @ ~4 req/s ~= 7h. Hence --time=24:00:00.
#   Already-cached entities are free, so a resumed job is much faster.

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

DATASET="${1:-work_author_birthplace}"

# Setup Environment
echo "Loading environment..."
# Conda activation scripts can reference optional unset vars, so disable nounset
# during activation only.
set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u

ITEMS="$(python -m comptail.data.paths items "$DATASET" --relative)"
TABLE="$(python -m comptail.data.paths freq "$DATASET" --relative)"

if [ ! -f "$ITEMS" ]; then
  echo "ERROR: $ITEMS not found — run python -m comptail.data.templated first." >&2
  exit 1
fi

# Stale-table guard. build_pageview_table.py resumes by item_id, so a table built
# against a DIFFERENT item pool would be silently blended into this one (keeping
# rows for items that no longer exist, and rows whose entities have changed). An
# items file newer than the table means the pool was rebuilt, so the table is
# stale: archive it and start clean. The pageviews CACHE is never touched — it is
# keyed by page title, not item, so every entity already fetched stays free.
if [ -f "$TABLE" ] && [ "$ITEMS" -nt "$TABLE" ]; then
  STAMP=$(date +%Y%m%d-%H%M%S)
  echo ">>> $ITEMS is newer than $TABLE -> table is stale (pool was rebuilt)"
  echo ">>> archiving to ${TABLE}.stale-${STAMP} and rebuilding from scratch"
  mv "$TABLE" "${TABLE}.stale-${STAMP}"
  rm -f "$(python -m comptail.data.paths freq-parquet "$DATASET" --relative)"
fi

N_ITEMS=$(wc -l < "$ITEMS")
N_DONE=0
[ -f "$TABLE" ] && N_DONE=$(( $(wc -l < "$TABLE") - 1 ))  # minus the header
echo ">>> pageviews  dataset=$DATASET  items=$N_ITEMS  rows_already_done=$N_DONE"
echo ">>> resumable: resubmit this exact command to continue after a timeout"

python -u -m comptail.freq.pvtable --dataset "$DATASET"

# Completion check. The build is only trustworthy at full coverage — a partial
# table silently biases the popularity axis, which is exactly the class of bug
# this dataset was rebuilt to fix.
N_ROWS=$(( $(wc -l < "$TABLE") - 1 ))
echo ">>> wrote $N_ROWS / $N_ITEMS rows"
if [ "$N_ROWS" -lt "$N_ITEMS" ]; then
  echo ">>> INCOMPLETE — resubmit to resume:  sbatch scripts/build_pageviews.slurm $DATASET"
  exit 1
fi

echo ">>> complete -> rendering the popularity histogram"
python -m comptail.analysis.plots freq-hist-compare --dataset "$DATASET"
echo ">>> done. the plot command above printed the path it wrote under figures/{n}-hop/{pool}/"
