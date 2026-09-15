#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --job-name=comptail-megahop30-sol
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err
#SBATCH --array=0-81%8
#
# The gpt-5.6-sol megahop30 sweep, re-run of the gpt-5-mini one but with the sampling
# fixed: 30 items per hop depth (2..12, 11 depths) drawn RANDOMLY from the JOINT of every split
# at that depth, not from one split per hop. The sample was built by
# scratchpad/build_joint_sample.py (seed 0) into
#   data/eval_runs/designs/megahopjoint_sol/seed0/{h}hop__{split}.json   (item_ids, one file per
#     (hop, split) pair actually touched by that hop's draw)
#   data/eval_runs/designs/megahopjoint_sol/seed0/combos.tsv             (idx, hop, split, path)
#   data/eval_runs/designs/megahopjoint_sol/seed0/manifest.json          (pool sizes, full sample)
#
# One array task per (hop, split) combo (82 total; %8 throttles to 8 concurrent gateway
# clients). Each task runs all four reasoning efforts sequentially for its combo's item subset.
#
# NOTE (2026-09-10): the first run of this script used EFFORTS=(minimal low medium high),
# mirroring the gpt-5-mini sweep's rung names. gpt-5.6-sol rejects "minimal" with a 400
# ("Unsupported value: 'minimal' ... Supported values are: 'none', 'low', 'medium', 'high',
# 'xhigh', 'max'"), which OpenAIChatBackend's fail-soft wrapper swallowed into a 0-token empty
# completion per item — every "minimal" result silently read as wrong rather than erroring.
# The lowest rung is "none" for this model; low/medium/high were already valid and are
# unaffected. The stale closed-book/minimal/ dirs under data/eval_runs/results/megahopjoint_sol were deleted.
#
# Results land under a dedicated root so this never collides with a full-split run:
#   data/eval_runs/results/megahopjoint_sol/results/{model_tag}/{n}-hop/{split}/closed-book/{effort}/
#
# Queue everything:
#   sbatch scripts/run_megahop30_sol_sweep.slurm
# One combo only (for testing):
#   sbatch --array=0 scripts/run_megahop30_sol_sweep.slurm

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
EFFORTS=(none low medium high)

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
