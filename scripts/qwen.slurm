#!/bin/bash
#SBATCH --partition=debug
#SBATCH --job-name=q38-c250-clean
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=6-23:00:00
#SBATCH --array=0-3%4
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/c250-clean-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1
export HF_HOME="$PWD/.hf-prefix10"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_HOME=/usr/local/cuda
export PATH="$PWD/.venv-prefix10-py312/bin:$CUDA_HOME/bin:$PATH"
exec python -u -m comptail.eval.qwen_sweep "$@"
