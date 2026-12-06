#!/bin/bash
#SBATCH --partition=debug
#SBATCH --job-name=q38-c250-open
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=6-23:00:00
#SBATCH --array=0-3
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/c250-open-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1
export HF_HOME="$PWD/.hf-prefix10"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_HOME=/usr/local/cuda
# Four workers at this interval stay under the ~2.5 requests a second that preceded the Bing block.
export COMPTAIL_SEARCH_MIN_INTERVAL="${COMPTAIL_SEARCH_MIN_INTERVAL:-2}"
export PATH="$PWD/.venv-prefix10-py312/bin:$CUDA_HOME/bin:$PATH"
exec python -u -m comptail.agent.asyncrun run --out-name "${OUT_NAME:-open_book_allsources}" --gpus 1
