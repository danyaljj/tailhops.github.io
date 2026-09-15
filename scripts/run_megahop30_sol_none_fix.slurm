#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=4:00:00
#SBATCH --job-name=comptail-megahop30-sol-none-fix
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err
#SBATCH --array=0-81%8
#
# One-off fix-up for run_megahop30_sol_sweep.slurm's first pass: that run swept
# EFFORTS=(minimal low medium high), but gpt-5.6-sol rejects "minimal" (400
# unsupported_value; supported: none/low/medium/high/xhigh/max). The 400 was swallowed by
# OpenAIChatBackend's fail-soft wrapper into a 0-token empty completion per item, so every
# "minimal" result silently read as wrong. low/medium/high were valid and are untouched here.
#
# This re-runs ONLY the model's real lowest rung, "none", over the same 82 (hop, split)
# combos and the same item_ids samples, writing into the same
# data/eval_runs/results/megahopjoint_sol/results/gpt-5.6-sol/{n}-hop/{split}/closed-book/none/ tree the
# stale closed-book/minimal/ dirs were deleted from.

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
DESIGN_DIR="$REPO_DIR/data/eval_runs/designs/megahopjoint_sol/seed0"
COMBOS="$DESIGN_DIR/combos.tsv"
OUT_ROOT="$REPO_DIR/data/eval_runs/results/megahopjoint_sol"

IDX="${SLURM_ARRAY_TASK_ID:-0}"
LINE=$(awk -F'\t' -v i="$IDX" '$1==i {print; found=1} END{if(!found) exit 1}' "$COMBOS") \
  || { echo "ERROR: no combo at index $IDX in $COMBOS" >&2; exit 1; }
HOP=$(echo "$LINE" | cut -f2)
SPLIT=$(echo "$LINE" | cut -f3)
ITEM_IDS_FILE=$(echo "$LINE" | cut -f4)

echo ">>> combo idx=$IDX hop=$HOP split=$SPLIT model=$MODEL reasoning_effort=none"
python -m comptail.eval.runner \
  --split "$SPLIT" \
  --backend openai \
  --model "$MODEL" \
  --reasoning-effort none \
  --item-ids-file "$ITEM_IDS_FILE" \
  --out-root "$OUT_ROOT"

echo ">>> done combo idx=$IDX hop=$HOP split=$SPLIT"
