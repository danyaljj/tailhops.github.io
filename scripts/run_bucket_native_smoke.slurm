#!/bin/bash
#SBATCH --job-name=comptail-q38-smoke
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=slurm-q38-smoke-%j.out
#SBATCH --error=slurm-q38-smoke-%j.err

set -euo pipefail

: "${DESIGN_DIR:?set DESIGN_DIR to the frozen bucket design}"
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_DIR"
DESIGN_DIR="$(cd "$DESIGN_DIR" && pwd)"

set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.2}"
export PATH="$CUDA_HOME/bin:$PATH"
export COMPTAIL_DATA_DIR="$DESIGN_DIR/data"
export HF_HUB_OFFLINE=1

mapfile -t SPLITS < "$DESIGN_DIR/splits_all.txt"
echo "smoke split=${SPLITS[0]} model=Qwen/Qwen3.8-27B"
python -m comptail.eval.runner \
  --split "${SPLITS[0]}" \
  --model Qwen/Qwen3.8-27B \
  --effort low \
  --backend vllm \
  --tensor-parallel-size 2 \
  --gpu-mem 0.90 \
  --seed 0 \
  --limit 1 \
  --out-root "$DESIGN_DIR/native_smoke"
