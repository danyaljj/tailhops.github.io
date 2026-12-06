#!/bin/bash
#SBATCH --partition=debug
#SBATCH --job-name=q38-c250-ddgs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=6-23:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/c250-ddgs-%j.log
# Open-book extension on ddgs Yahoo (wt-wt, the reused `none` rows' backend): K=23..128 per cell,
# claimed round robin (`--claim-order item`) so a search ban leaves rungs and cells balanced; resumable.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1
export HF_HOME="$PWD/.hf-prefix10"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_HOME=/usr/local/cuda
# One request per 2 s, well under the ~2.5/s that preceded the 2026-11-04 block.
export COMPTAIL_SEARCH_MIN_INTERVAL="${COMPTAIL_SEARCH_MIN_INTERVAL:-2.0}"
export PATH="$PWD/.venv-prefix10-py312/bin:$CUDA_HOME/bin:$PATH"
exec python -u -m comptail.agent.asyncrun run --out-name "${OUT_NAME:-open_book_ddgs_ext}" --gpus 2
