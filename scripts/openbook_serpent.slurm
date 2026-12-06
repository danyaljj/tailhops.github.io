#!/bin/bash
#SBATCH --partition=debug
#SBATCH --job-name=q38-c250-serpent
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=6-23:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/c250-serpent-%j.log
# Budget-sized open-book sweep on Serpent API: 18 questions per hop x decade cell (1,314) at
# low/medium/xhigh, prepared with `asyncrun prepare --item-ids ... --claim-order unit`; resumable.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1
export HF_HOME="$PWD/.hf-prefix10"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_HOME=/usr/local/cuda
export API_SERPENT_KEY="$(sed -n 's/^API_SERPENT_KEY=//p' .env)"
# 100 requests a minute is the documented example allocation; 429s are waited out, not failed.
export COMPTAIL_SEARCH_MIN_INTERVAL="${COMPTAIL_SEARCH_MIN_INTERVAL:-0.6}"
export PATH="$PWD/.venv-prefix10-py312/bin:$CUDA_HOME/bin:$PATH"
exec python -u -m comptail.agent.asyncrun run --out-name "${OUT_NAME:-open_book_serpent}" --gpus 2
