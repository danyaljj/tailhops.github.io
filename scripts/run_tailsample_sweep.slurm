#!/bin/bash
#SBATCH --job-name=comptail-tailsample
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=slurm-tailsample-%A_%a.out
#SBATCH --error=slurm-tailsample-%A_%a.err
#
# The composed-question-only, percentile-trimmed, inverse-bucket-size popularity sample built by
#   python -m comptail.analysis.tailsample design
# One array task = one layer (hop2, hop3, ..., joint), read straight out of $DESIGN_DIR/layers.txt.
# Each task loops over EFFORTS, one comptail.eval.fullonly process (one vLLM load) per rung over
# every split the layer touches, asking each item's composed question ONLY (no single-hop or
# prefix controls). Unlike run_popstrat_sweep.slurm's bundle, this design copies no items.jsonl —
# it reads this checkout's own data tree, so it is reproducible on THIS cluster only.
#
#   DESIGN_DIR   (required) e.g. data/eval_runs/designs/tailsample/seed0
#   MODEL        HF model id                       default Qwen/Qwen3.5-9B
#   EFFORTS      ':'-joined rungs                   default none:low:medium:high
#   DECODE_SEED  vLLM decoding seed                 default 0
#   GPU_MEM      vLLM gpu_memory_utilization        default 0.90
#   CONDA_ENV    conda env holding comptail+vllm    default comptail
#   REPO_DIR     the comptail checkout              default the sbatch submit dir
#
# Submit from the checkout root, one array index per layer:
#   python -m comptail.analysis.tailsample design --seed 0
#   N=$(wc -l < data/eval_runs/designs/tailsample/seed0/layers.txt)
#   sbatch -A <account> -p <gpu-partition> --array=0-$((N - 1)) \
#     --export=ALL,DESIGN_DIR=data/eval_runs/designs/tailsample/seed0,MODEL=Qwen/Qwen3.5-9B \
#     scripts/run_tailsample_sweep.slurm
#
# Resumable: a (layer, rung) with a run_meta_full.json for THIS model is skipped, so resubmitting
# the same array after a walltime kill or a node failure redoes only what is missing.

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

: "${DESIGN_DIR:?set DESIGN_DIR to a tailsample design dir (holding layers.txt)}"
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
MODEL="${MODEL:-Qwen/Qwen3.5-9B}"
EFFORTS="${EFFORTS:-none:low:medium:high}"
DECODE_SEED="${DECODE_SEED:-0}"
GPU_MEM="${GPU_MEM:-0.90}"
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

# vLLM's FlashInfer sampler JIT-compiles a CUDA kernel at startup using the nvcc on PATH. Compute
# nodes default to /usr/bin/nvcc (CUDA 11.5), but torch is built for CUDA 13, so that compile fails
# ("CUDA versions below 12 are not supported") and the engine dies during profiling — every task of
# 2026-09-12's first tailsample run failed here before sending a single prompt. Point the build at
# the matching CUDA 13.2 toolkit instead (see run_reasoning_sweep.slurm, which hit this first).
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"

nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader || true

mapfile -t LAYERS < "$DESIGN_DIR/layers.txt"
IDX="${SLURM_ARRAY_TASK_ID:-0}"
LAYER="${LAYERS[$IDX]:-}"
if [ -z "$LAYER" ]; then
  echo ">>> task $IDX has no layer (${#LAYERS[@]} layers total); nothing to do"
  exit 0
fi
mapfile -t SPLITS < "$DESIGN_DIR/splits/$LAYER.txt"
IDS_FILE="$DESIGN_DIR/item_ids/$LAYER.json"
TAG="$(python -c "import sys; from comptail.config import model_tag; print(model_tag(sys.argv[1]))" "$MODEL")"
IFS=: read -r -a RUNGS <<< "$EFFORTS"
echo ">>> task $IDX: layer=$LAYER  ${#SPLITS[@]} splits  model=$MODEL ($TAG)  rungs=${RUNGS[*]}"

# results_full_*.jsonl lands in the checkout's ordinary data/results tree (fullonly.py takes no
# --out-root), one dir per split under whichever hop dir it sits in.
pending() {
  local s
  for s in "${SPLITS[@]}"; do
    ls data/results/"$TAG"/*/"$s"/"$CONDITION"/"$1"/run_meta_full.json >/dev/null 2>&1 || echo "$s"
  done
}

for EFFORT in "${RUNGS[@]}"; do
  # A GPU still tearing down the previous task's vLLM reads as out of memory, which is transient,
  # so each rung retries with a backoff; `pending` is recomputed so a finished split is never redone.
  attempt=1
  while :; do
    mapfile -t TODO < <(pending "$EFFORT")
    if [ "${#TODO[@]}" -eq 0 ]; then
      echo ">>> $EFFORT: all ${#SPLITS[@]} splits complete"
      break
    fi
    echo ">>> $EFFORT attempt $attempt: ${#TODO[@]} splits pending"
    if python -m comptail.eval.fullonly \
        --split "${TODO[@]}" \
        --item-ids-file "$IDS_FILE" \
        --model "$MODEL" \
        --effort "$EFFORT" \
        --backend vllm \
        --gpu-mem "$GPU_MEM" \
        --seed "$DECODE_SEED"; then
      rc=0
    else
      rc=$?
    fi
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

echo ">>> task $IDX ($LAYER) done. results under data/results/$TAG/*/<split>/$CONDITION/<effort>/"

# Whichever task finishes last writes the report; it reads items.csv, not freq tables.
for LAYER_CHECK in "${LAYERS[@]}"; do
  mapfile -t LSPLITS < "$DESIGN_DIR/splits/$LAYER_CHECK.txt"
  for s in "${LSPLITS[@]}"; do
    for e in "${RUNGS[@]}"; do
      ls data/results/"$TAG"/*/"$s"/"$CONDITION"/"$e"/run_meta_full.json >/dev/null 2>&1 \
        || { echo ">>> sweep still in flight -> skipping the report"; exit 0; }
    done
  done
done
echo ">>> every layer x split x rung present -> writing the report"
python -m comptail.analysis.tailsample report \
  --design-dir "$DESIGN_DIR" --model "$MODEL" --efforts "${RUNGS[@]}"
