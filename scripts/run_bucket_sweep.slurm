#!/bin/bash
#SBATCH --job-name=comptail-bucket
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=slurm-bucket-%A_%a.out
#SBATCH --error=slurm-bucket-%A_%a.err
#
# The PORTABLE percentile-bucketed closed-book sweep over a bundle frozen by
#   python -m comptail.analysis.bucketdesign design
# Read src/comptail/analysis/bucketdesign_RUNBOOK.md (also copied into every bundle as
# RUNBOOK.md) before submitting. Nothing in this file names a cluster: account, partition and
# qos go on the sbatch command line, and every other knob is an env var passed with --export.
#
# One array task = PER_TASK consecutive lines of the bundle's splits_all.txt. Each effort rung is
# ONE `comptail.eval.runner` process (one vLLM load) over all of that task's pending splits, so a
# rung pays its model load once per task rather than once per split.
#
#   DESIGN_DIR   (required) the unpacked bundle dir, the one holding manifest.json
#   MODEL        HF model id                       default Qwen/Qwen3.5-9B
#   EFFORTS      ':'-joined rungs                  default none:low:medium:high
#   PER_TASK     splits per array task             default 8, must match the `check` array range
#   DECODE_SEED  vLLM decoding seed                default 0
#   GPU_MEM      vLLM gpu_memory_utilization       default 0.90
#   TENSOR_PARALLEL_SIZE  GPUs per model            default 1
#   CONDA_ENV    conda env holding comptail+vllm   default comptail
#   REPO_DIR     the comptail checkout             default the sbatch submit dir
#
# Submit from the checkout root:
#   python -m comptail.analysis.bucketdesign check --design-dir "$DESIGN_DIR" --per-task 8
#   sbatch -A <account> -p <gpu-partition> --array=0-<N-1> \
#     --export=ALL,DESIGN_DIR="$DESIGN_DIR",MODEL=Qwen/Qwen3.5-9B scripts/run_bucket_sweep.slurm
#
# Resumable: a (split, rung) with a run_meta.json for THIS model is skipped, so resubmitting the
# same array after a walltime kill or a node failure redoes only what is missing.

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

: "${DESIGN_DIR:?set DESIGN_DIR to the unpacked bundle (see bucketdesign_RUNBOOK.md)}"
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
MODEL="${MODEL:-Qwen/Qwen3.5-9B}"
EFFORTS="${EFFORTS:-none:low:medium:high}"
PER_TASK="${PER_TASK:-8}"
DECODE_SEED="${DECODE_SEED:-0}"
GPU_MEM="${GPU_MEM:-0.90}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
CONDA_ENV="${CONDA_ENV:-comptail}"
CONDITION=closed-book

cd "$REPO_DIR"
DESIGN_DIR="$(cd "$DESIGN_DIR" && pwd)"

echo "Loading environment..."
set +u
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"
set -u
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.2}"
export PATH="$CUDA_HOME/bin:$PATH"
export HF_HUB_OFFLINE=1

# Every item read resolves inside the bundle, never the checkout's own (probably empty) data tree.
export COMPTAIL_DATA_DIR="$DESIGN_DIR/data"
export COMPTAIL_FIGURES_DIR="$DESIGN_DIR/figures"

nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader || true

mapfile -t ALL < "$DESIGN_DIR/splits_all.txt"
IDX="${SLURM_ARRAY_TASK_ID:-0}"
START=$((IDX * PER_TASK))
MINE=("${ALL[@]:START:PER_TASK}")
if [ "${#MINE[@]}" -eq 0 ]; then
  echo ">>> task $IDX has no splits (${#ALL[@]} splits at PER_TASK=$PER_TASK); nothing to do"
  exit 0
fi
TAG="$(python -c "import sys; from comptail.config import model_tag; print(model_tag(sys.argv[1]))" "$MODEL")"
IFS=: read -r -a RUNGS <<< "$EFFORTS"
echo ">>> task $IDX: ${#MINE[@]} splits [${MINE[0]} .. ${MINE[-1]}]  model=$MODEL ($TAG)  rungs=${RUNGS[*]}"

# The splits of this task still missing a run_meta.json for rung $1, which run_one writes last.
pending() {
  local s
  for s in "${MINE[@]}"; do
    ls "$DESIGN_DIR"/results/"$TAG"/*/"$s"/"$CONDITION"/"$1"/run_meta.json >/dev/null 2>&1 || echo "$s"
  done
}

for EFFORT in "${RUNGS[@]}"; do
  # A GPU still tearing down the previous task's vLLM reads as out of memory, which is transient,
  # so each rung retries with a backoff; `pending` is recomputed so a finished split is never redone.
  attempt=1
  while :; do
    mapfile -t TODO < <(pending "$EFFORT")
    if [ "${#TODO[@]}" -eq 0 ]; then
      echo ">>> $EFFORT: all ${#MINE[@]} splits complete"
      break
    fi
    echo ">>> $EFFORT attempt $attempt: ${#TODO[@]} splits pending"
    if python -m comptail.eval.runner \
        --split "${TODO[@]}" \
        --model "$MODEL" \
        --effort "$EFFORT" \
        --backend vllm \
        --gpu-mem "$GPU_MEM" \
        --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
        --seed "$DECODE_SEED" \
        --out-root "$DESIGN_DIR"; then
      rc=0
    else
      rc=$?
    fi
    # Counted on success too, so a clean exit that still leaves a split pending cannot loop forever.
    if [ "$attempt" -ge 4 ]; then
      echo "ERROR: rung $EFFORT still pending after $attempt attempts (last rc=$rc) -> giving up" >&2
      exit 1
    fi
    attempt=$((attempt + 1))
    if [ "$rc" -ne 0 ]; then
      sleep 30
    fi
  done
done

echo ">>> task $IDX done. results under $DESIGN_DIR/results/$TAG/*/<split>/$CONDITION/<effort>/"

# Whichever task finishes last writes the weighted report; it reads items.csv, not freq tables.
for s in "${ALL[@]}"; do
  for e in "${RUNGS[@]}"; do
    ls "$DESIGN_DIR"/results/"$TAG"/*/"$s"/"$CONDITION"/"$e"/run_meta.json >/dev/null 2>&1 \
      || { echo ">>> sweep still in flight -> skipping the report"; exit 0; }
  done
done
echo ">>> every split x rung present -> writing the weighted report"
python -m comptail.analysis.bucketdesign report \
  --design-dir "$DESIGN_DIR" --model "$MODEL" --efforts "${RUNGS[@]}"
