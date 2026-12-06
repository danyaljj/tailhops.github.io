#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --job-name=comptail-prefix-census
#SBATCH --output=logs/slurm-prefix-%A_%a.out
#SBATCH --error=logs/slurm-prefix-%A_%a.err
#
# The prefix question census: how many questions each chain depth offers once every deeper chain's
# leading-d-hop prefix is counted as a question of its own.
#
#   sbatch --array=0-15 scripts/prefix_census.slurm            # the shards
#   sbatch --dependency=afterok:<jobid> REDUCE=1 scripts/prefix_census.slurm
#
#   OUT      census directory      default data/eval_runs/prefix_census
#   REDUCE   1 to deduplicate every shard instead of counting one
#
# NO PAGEVIEW COLLECTION HAPPENS HERE. Every node's pageviews are already columns of the frozen
# freq_table.csv, so a prefix's axis is arithmetic over an artifact already paid for; what the
# shards are actually spending is the read of ~27 GB of items.jsonl for each pool's frozen ids.
#
# THE STRIDE COMES BEFORE ANY SKIP, so the shards partition the pool list whatever is on disk.

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO_DIR"

OUT="${OUT:-data/eval_runs/prefix_census}"

set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u

if [ "${REDUCE:-0}" = "1" ]; then
  python -u -m comptail.analysis.prefixcensus reduce --out "$OUT"
else
  python -u -m comptail.analysis.prefixcensus shard \
    --shard "${SLURM_ARRAY_TASK_ID:?submit this with --array}" \
    --of "$((SLURM_ARRAY_TASK_COUNT))" --out "$OUT"
fi
