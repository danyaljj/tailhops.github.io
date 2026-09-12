#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-task=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=24:00:00
#SBATCH --job-name=comptail-hopscreen
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err
#SBATCH --array=0-7

# Stage-1 hop screen (comptail.eval.hopscreen): every unique single-hop sub-question in the corpus
# asked once at the `none` rung, one stride shard per array task, then the last task to finish maps
# the answers back onto every item as a per-hop known vector under data/hopscreen/{model_tag}/known/.
#
# One-time setup on the login node (no GPU, a few minutes):
#   python -m comptail.eval.hopscreen plan
# Queue the whole array (the array size MUST equal SHARDS):
#   sbatch scripts/run_hopscreen.slurm
# Progress, from anywhere:
#   python -m comptail.eval.hopscreen status
#
# Every shard appends per chunk and skips what its own part file already holds, so a cancelled or
# walltime-killed task is resumed by resubmitting the same array index.

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

echo "Loading environment..."
set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"

nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader || true

MODEL="${MODEL:-Qwen/Qwen3.5-9B}"
SEED="${SEED:-0}"
SHARDS="${SHARDS:-8}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"

# vLLM can land on a GPU still tearing down the previous task's engine and refuse to start, which
# is transient, so retry with a backoff; a resumed attempt skips everything already answered.
attempt=1
while :; do
  set +e
  python -m comptail.eval.hopscreen screen \
    --model "$MODEL" --shard "$SHARD" --shards "$SHARDS" --seed "$SEED" --gpu-mem 0.90
  rc=$?
  set -e
  [ "$rc" -eq 0 ] && break
  if [ "$attempt" -ge 4 ]; then
    echo "ERROR: shard $SHARD still failing after $attempt attempts -> giving up" >&2
    exit "$rc"
  fi
  attempt=$((attempt + 1))
  sleep 30
done

# Last shard standing scores every item; `known` itself refuses while any shard is unfinished.
if python -m comptail.eval.hopscreen known --model "$MODEL" --shards "$SHARDS"; then
  echo ">>> every shard done -> known vectors written"
else
  echo ">>> other shards still running -> leaving the known vectors to the last one"
fi
