#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=2:00:00
#SBATCH --job-name=comptail-megahop30-sol-recover
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err
#SBATCH --array=0-311%4
#
# Recovery pass for the gpt-5.6-sol megahop30 sweep: run_megahop30_sol_sweep.slurm's rate limit
# (~29,900 HTTP 429s, see CLAUDE.md) left 1,228 of 1,320 items with an empty completion on at
# least one hop, silently recorded as wrong by the fail-soft gateway wrapper rather than retried.
#
# This patches ONLY the composed question's empty completions (`comptail.eval.recover`), never
# the per-hop single-fact controls or the intermediate prefixes — one gateway request per item
# instead of up to n_hops + n_prefixes + 1 (as many as 19 for a 12-hop item). Each item's
# `correct_full` / the trace's `full` hop entry are patched in place; every other field on disk
# (per-hop correct_hops, other trace hops) is left exactly as it was.
#
# One array task per (hop, split, effort) combo that still has >=1 empty full-hop completion, in
# `comptail.eval.recover.find_combos`'s stable sorted order (re-derived from disk each run, so an
# already-fixed combo is simply skipped rather than indexed differently). 312 is the count as of
# 2026-09-11 (this same day's earlier partial rerun already fixed some); the array is padded past
# that on purpose since a combo count only ever shrinks as fixes land — an out-of-range index is a
# harmless no-op, not a failure.
#
# Queue everything:
#   sbatch scripts/run_megahop30_sol_recover_full.slurm
# One combo only (for testing):
#   sbatch --array=0 scripts/run_megahop30_sol_recover_full.slurm

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

if [ ! -f "$REPO_DIR/.env" ]; then
  echo "ERROR: $REPO_DIR/.env not found (needs WSE_API_KEY + COMPTAIL_GATEWAY_BASE_URL)" >&2
  exit 1
fi
if ! grep -q '^WSE_API_KEY=' "$REPO_DIR/.env"; then
  echo "ERROR: WSE_API_KEY not set in $REPO_DIR/.env" >&2
  exit 1
fi

echo "Loading environment..."
set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u

MODEL="gpt-5.6-sol"
RESULTS_ROOT="$REPO_DIR/data/eval_runs/results/megahopjoint_sol/results/$MODEL"

IDX="${SLURM_ARRAY_TASK_ID:-0}"
echo ">>> recovery task idx=$IDX model=$MODEL"

python -m comptail.eval.recover \
  --results-root "$RESULTS_ROOT" \
  --model "$MODEL" \
  --index "$IDX" \
  --concurrency 4

echo ">>> done idx=$IDX"
