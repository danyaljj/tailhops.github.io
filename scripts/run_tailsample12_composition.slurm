#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-task=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=144:00:00
#SBATCH --job-name=comptail-tail12
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err
#SBATCH --array=0-3

# The 12-hop composition test: the 500-item tail-sampled `hop12` layer of the frozen
# data/eval_runs/designs/tailsample/seed0 design (percentile-trimmed [2,98], inverse-log10-decade-size
# multinomial draw over the 18 real 12-hop splits — see analysis/tailsample.py), evaluated at every
# prefix depth 1..12 by running the ordinary eval/runner.py ladder, which already asks every
# prefix_question for an N-hop item (correct_hops / correct_prefixes / correct_full), so no
# separate depth job is needed.
#
# One INDEPENDENT array task per reasoning-effort rung (none/low/medium/high — xhigh omitted by
# request), each on its own GPU with its own model load, restricted to the frozen item_ids via
# --item-ids-file. Results land under
#   data/eval_runs/designs/tailsample/seed0/results/{model_tag}/{n}-hop/{split}/closed-book/{effort}/
#     results_{split}.jsonl (+ traces + run_meta.json)
# --out-root keeps this subsampled run out of the standard data/results/ tree so it can never
# collide with (or be mistaken for) a full-split sweep of the same splits.
#
# Queue (all four rungs):
#   sbatch scripts/run_tailsample12_composition.slurm
# A subset of rungs:
#   sbatch --array=2,3 scripts/run_tailsample12_composition.slurm

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

DESIGN_DIR=data/eval_runs/designs/tailsample/seed0
ITEM_IDS_FILE="$DESIGN_DIR/item_ids/hop12.json"
SPLITS_FILE="$DESIGN_DIR/splits/hop12.txt"
OUT_ROOT="$DESIGN_DIR/results"

[ -f "$ITEM_IDS_FILE" ] || { echo "missing $ITEM_IDS_FILE -- build the design first:" >&2
  echo "  python -m comptail.analysis.tailsample design --seed 0" >&2; exit 1; }

# Setup Environment
echo "Loading environment..."
set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u

# See run_reasoning_sweep.slurm for why these two exports are needed on this cluster.
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"

nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader || true

EFFORTS=(none low medium high)
IDX="${SLURM_ARRAY_TASK_ID:-0}"
EFFORT="${EFFORTS[$IDX]}"

MODEL="${1:-Qwen/Qwen3.5-9B}"
SEED="${2:-0}"

mapfile -t SPLITS < "$SPLITS_FILE"
echo ">>> tailsample-12 composition eval  model=$MODEL  effort=$EFFORT  seed=$SEED  " \
     "n_items=$(python3 -c "import json; print(len(json.load(open('$ITEM_IDS_FILE'))))")  " \
     "splits=${#SPLITS[@]}"

python -m comptail.eval.runner \
  --split "${SPLITS[@]}" \
  --model "$MODEL" \
  --effort "$EFFORT" \
  --backend vllm \
  --gpu-mem 0.90 \
  --seed "$SEED" \
  --item-ids-file "$ITEM_IDS_FILE" \
  --out-root "$OUT_ROOT"

echo ">>> done (effort=$EFFORT). results under $OUT_ROOT/*/12-hop/*/closed-book/$EFFORT/"
