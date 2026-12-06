#!/bin/bash
# Qwen3.8-27B on the prefix ladder; pass --fill (array 0-4) or --hops (array 0-2) for the
# replacement chains or the single hops, e.g. sbatch --array=0-4 scripts/ladder.slurm --fill
#SBATCH --partition=debug
#SBATCH --job-name=ladder
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=6-23:00:00
#SBATCH --array=0-2%3
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/ladder-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1
export HF_HOME="$PWD/.hf-prefix10"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_HOME=/usr/local/cuda
export PATH="$PWD/.venv-prefix10-py312/bin:$CUDA_HOME/bin:$PATH"
exec python -u -m comptail.eval.ladder_sweep "$@"
