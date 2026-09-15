#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --job-name=comptail-megahop30-sol-mini
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err
#SBATCH --array=0-81%8
#
# gpt-5-mini-2025-08-07 run over the SAME joint sample as run_megahop30_sol_sweep.slurm
# (data/eval_runs/designs/megahopjoint_sol/seed0, seed 0: 30 items per hop depth 2..12 drawn
# randomly from the joint of every split at that depth), so gpt-5-mini and gpt-5.6-sol are
# scored on identical items for a fair comparison. Results land under the same OUT_ROOT as the
# sol sweep, keyed by model_tag, so nothing collides:
#   data/eval_runs/results/megahopjoint_sol/results/gpt-5-mini-2025-08-07/{n}-hop/{split}/closed-book/{effort}/
#
# Unlike gpt-5.6-sol, gpt-5-mini accepts "minimal" as its lowest reasoning-effort rung (this is
# the same ladder the original single-split-per-hop gpt-5-mini megahop30 sweep used), so the
# effort list here is NOT the sol sweep's (none low medium high) — do not copy that fix over.
#
# One array task per (hop, split) combo (82 total; %8 throttles to 8 concurrent gateway
# clients). Each task runs all four reasoning efforts sequentially for its combo's item subset.
#
# Queue everything:
#   sbatch scripts/run_megahop30_sol_mini_sweep.slurm
# One combo only (for testing):
#   sbatch --array=0 scripts/run_megahop30_sol_mini_sweep.slurm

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

MODEL="gpt-5-mini-2025-08-07"
DESIGN_DIR="$REPO_DIR/data/eval_runs/designs/megahopjoint_sol/seed0"
COMBOS="$DESIGN_DIR/combos.tsv"
OUT_ROOT="$REPO_DIR/data/eval_runs/results/megahopjoint_sol"
EFFORTS=(minimal low medium high)

IDX="${SLURM_ARRAY_TASK_ID:-0}"
LINE=$(awk -F'\t' -v i="$IDX" '$1==i {print; found=1} END{if(!found) exit 1}' "$COMBOS") \
  || { echo "ERROR: no combo at index $IDX in $COMBOS" >&2; exit 1; }
HOP=$(echo "$LINE" | cut -f2)
SPLIT=$(echo "$LINE" | cut -f3)
ITEM_IDS_FILE=$(echo "$LINE" | cut -f4)

echo ">>> combo idx=$IDX hop=$HOP split=$SPLIT model=$MODEL item_ids_file=$ITEM_IDS_FILE"

for EFFORT in "${EFFORTS[@]}"; do
  echo ">>> [$SPLIT] reasoning_effort=$EFFORT"
  python -m comptail.eval.runner \
    --split "$SPLIT" \
    --backend openai \
    --model "$MODEL" \
    --reasoning-effort "$EFFORT" \
    --item-ids-file "$ITEM_IDS_FILE" \
    --out-root "$OUT_ROOT"
done

echo ">>> done combo idx=$IDX hop=$HOP split=$SPLIT"
