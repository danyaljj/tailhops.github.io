#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --job-name=bucket-q38-gateway
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err

set -euo pipefail
REPO_DIR=/home/mbrownr1/comptail
DESIGN_DIR="${DESIGN_DIR:-$REPO_DIR/data/eval_runs/designs/decadebucket/seed0}"
MODEL="${MODEL:-@cf/qwen/qwen3.8-27b}"
EFFORTS="${EFFORTS:-none:low:medium:xhigh}"
PER_TASK="${PER_TASK:-8}"
cd "$REPO_DIR"

set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u
export COMPTAIL_DATA_DIR="$DESIGN_DIR/data"
export COMPTAIL_GATEWAY_CONCURRENCY=1
export COMPTAIL_WORKERS_MIN_INTERVAL="${COMPTAIL_WORKERS_MIN_INTERVAL:-2}"

# The @cf model tag keeps Workers AI results apart from the native-vLLM model tag,
# while the design's report command can read this standard results/ tree.
OUT_ROOT="$DESIGN_DIR"
mapfile -t ALL < "$DESIGN_DIR/splits_all.txt"
IDX="${SLURM_ARRAY_TASK_ID:-0}"
MINE=("${ALL[@]:IDX*PER_TASK:PER_TASK}")
[ "${#MINE[@]}" -gt 0 ] || exit 0
TAG="$(python -c 'import sys; from comptail.config import model_tag; print(model_tag(sys.argv[1]))' "$MODEL")"
IFS=: read -r -a RUNGS <<< "$EFFORTS"

for EFFORT in "${RUNGS[@]}"; do
  TODO=()
  for SPLIT in "${MINE[@]}"; do
    if ! ls "$OUT_ROOT/results/$TAG"/*/"$SPLIT"/closed-book/"$EFFORT"/run_meta.json >/dev/null 2>&1; then
      TODO+=("$SPLIT")
    fi
  done
  [ "${#TODO[@]}" -gt 0 ] || continue

  echo "task $IDX effort=$EFFORT pending=${#TODO[@]} model=$MODEL"
  python -m comptail.eval.composed --split "${TODO[@]}" --model "$MODEL" \
    --effort "$EFFORT" \
    --out-root "$OUT_ROOT"
done

echo "task $IDX complete; gateway results: $OUT_ROOT/results/$TAG"

for SPLIT in "${ALL[@]}"; do
  for EFFORT in "${RUNGS[@]}"; do
    ls "$OUT_ROOT/results/$TAG"/*/"$SPLIT"/closed-book/"$EFFORT"/run_meta.json >/dev/null 2>&1 \
      || exit 0
  done
done
python -m comptail.analysis.bucketdesign report --design-dir "$DESIGN_DIR" \
  --model "$MODEL" --efforts "${RUNGS[@]}"
