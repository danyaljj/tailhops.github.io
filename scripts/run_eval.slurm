#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=24:00:00
#SBATCH --job-name=comptail-eval
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%j.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%j.err

# comptail eval: run OLMo-2 base over the whole data (2-hop + both single-hop
# controls, DIRECT condition), freeze per-item correctness to
# data/results_{2wiki,musique}.jsonl, then join to the frequency tables and
# render the accuracy-vs-frequency figures. Queue with:
#   sbatch scripts/run_eval.slurm

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

# Setup Environment
echo "Loading environment..."
# Conda activation scripts can reference optional unset vars, so disable nounset
# during activation only.
set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u

# Compute nodes inherit an LD_LIBRARY_PATH (CUDA module / node .bashrc) whose
# system libstdc++.so.6 is older than the env's and lacks CXXABI_1.3.15, which
# scipy's compiled _highspy extension requires. LD_LIBRARY_PATH overrides the
# .so's RPATH, so put the env's newer libstdc++ first.
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

# vLLM's FlashInfer sampler JIT-compiles a CUDA kernel at startup using the nvcc
# on PATH. Compute nodes default to /usr/bin/nvcc (CUDA 11.5), but torch is built
# for CUDA 13, so that compile fails ("CUDA versions below 12 are not supported")
# and the engine dies during profiling. Point the build at the matching CUDA 13.2
# toolkit (major version matches torch's cu130) so FlashInfer compiles cleanly.
# The compiled kernel is cached under ~/.cache/flashinfer/<ver>/<arch>/, so this
# only builds once per arch; subsequent runs reuse the cached .so.
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"

nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader || true

# Dataset to eval; defaults to the natural-language benchmarks. Pass a name to
# target one: sbatch scripts/run_eval.slurm wd_advisor_stratified
DATASET="${1:-all}"

# 1) Eval: batched vLLM pass -> data/results_{ds}.jsonl
echo ">>> running eval (OLMo-2 base, DIRECT, vLLM) on: $DATASET"
python scripts/run_eval.py --dataset "$DATASET" --backend vllm --gpu-mem 0.90

# 2) Figures: the templated wd_* datasets use the popularity figure; the
# natural-language benchmarks use the four frequency figures. Skip both when
# the two families' figure scripts don't cover $DATASET.
echo ">>> rendering figures"
case "$DATASET" in
  wd_*)
    python scripts/plot_acc_vs_popularity.py --dataset "$DATASET"
    ;;
  2wiki|musique|all)
    python scripts/plot_acc_longtail_vs_dense.py --dataset all
    python scripts/plot_acc_vs_fanswer.py --dataset all
    python scripts/plot_acc_vs_freq_3panel.py --dataset all
    python scripts/plot_acc_heatmap_fbridge_fanswer.py --dataset all
    ;;
  *)
    echo "no figure script for dataset '$DATASET'; skipping figures"
    ;;
esac

echo ">>> done. results in data/results_*.jsonl, figures in figures/"
