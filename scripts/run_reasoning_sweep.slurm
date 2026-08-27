#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-task=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# 48h timed out the xhigh rung on work_author_birthplace_stratified at 94%; the partition max is 7 days.
#SBATCH --time=144:00:00
#SBATCH --job-name=comptail-reason
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err
#SBATCH --array=0-4

# comptail reasoning-effort sweep, one INDEPENDENT job per effort level.
# The job array runs the 5 levels [none low medium high xhigh] in parallel, each
# on its own GPU with its own model load, freezing
#   data/results/{model_tag}/{n}-hop/{dataset}/closed-book/{effort}/results_{dataset}.jsonl
#   (+ traces + run_meta.json)
# The array index selects the effort, so every level is isolated (a failure or
# OOM on one does not touch the others). Plot after all tasks finish (see bottom).
#
# Queue (all five levels):
#   sbatch scripts/run_reasoning_sweep.slurm
# One dataset / model (positional args):
#   sbatch scripts/run_reasoning_sweep.slurm work_author_birthplace Qwen/Qwen3-8B
# Any in-process thinking model uses the same rungs, each an ENFORCED thinking-token
# budget (vLLM forces </think> at the rung's budget — see EFFORT_LEVELS in
# src/comptail/eval/runner.py):
#   sbatch scripts/run_reasoning_sweep.slurm work_author_birthplace Qwen/Qwen3.5-9B
# A subset of levels (e.g. only high + xhigh):
#   sbatch --array=3,4 scripts/run_reasoning_sweep.slurm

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

# Effort ladder — the array index picks one level (default 0 when run outside an
# array). Rung names come from EFFORT_LEVELS in src/comptail/eval/runner.py, each an
# enforced thinking-token budget; keep this list in sync with it.
EFFORTS=(none low medium high xhigh)
IDX="${SLURM_ARRAY_TASK_ID:-0}"
EFFORT="${EFFORTS[$IDX]}"

# Dataset + model are positional (defaults chosen for this study).
DATASET="${1:-work_author_birthplace}"
MODEL="${2:-Qwen/Qwen3.5-9B}"
SEED="${3:-0}"  # fixed seed -> reproducible sampled decoding

# Optional smoke-test cap: `SMOKE_LIMIT=16 sbatch --array=3 ...` runs a handful of
# items end-to-end to validate a new model/backend before committing a full sweep.
# Unset (the default) runs the whole dataset.
LIMIT_ARG=()
[ -n "${SMOKE_LIMIT:-}" ] && LIMIT_ARG=(--limit "$SMOKE_LIMIT")

echo ">>> reasoning eval  dataset=$DATASET  model=$MODEL  effort=$EFFORT  seed=$SEED  limit=${SMOKE_LIMIT:-<none>}"
python -m comptail.eval.runner \
  --dataset "$DATASET" \
  --model "$MODEL" \
  --effort "$EFFORT" \
  --backend vllm \
  --gpu-mem 0.90 \
  --seed "$SEED" \
  "${LIMIT_ARG[@]}"

echo ">>> done (effort=$EFFORT). result under data/results/*/${DATASET}/closed-book/${EFFORT}/results_${DATASET}.jsonl"

# Auto-plot once the whole sweep has finished. Plotting needs all five per-effort
# result files, so each array task, after writing its own, checks whether the full
# set now exists; the last level to finish sees all five and renders the figure in
# this already-activated conda env. Plotting is idempotent (it overwrites the same
# PNG), so a rare double-render from two tasks finishing together is harmless.
# Gate on run_meta.json — run_one writes it strictly last (after the results +
# traces), so it is the reliable per-level completion marker. The glob on */ spans
# the model_tag dir so this works whether or not MODEL was passed; the $DATASET
# component scopes the check to the dataset this sweep is building.
all_done=1
for e in "${EFFORTS[@]}"; do
  ls $(python -m comptail.data.paths run-glob "$DATASET" --condition closed-book --effort "$e" --relative)/run_meta.json >/dev/null 2>&1 || { all_done=0; break; }
done
if [ "$all_done" -eq 1 ]; then
  echo ">>> all effort levels present -> rendering figures"
  python -m comptail.analysis.plots acc-vs-reasoning --dataset "$DATASET" --model "$MODEL"
  python -m comptail.analysis.plots acc-vs-geomean --dataset "$DATASET" --model "$MODEL"
  python -m comptail.analysis.plots grouped-acc-reasoning --dataset "$DATASET" --model "$MODEL"
  # Diagnostic for a flat accuracy-vs-effort curve: run_eval caches the raw <think>
  # traces (traces_*.jsonl, on by default), so summarize how many tokens the model
  # actually spends per level + render the token-usage histogram.
  python -m comptail.analysis.traces --dataset "$DATASET" --model "$MODEL"

  # The open-book ladder is what the closed-book one is read against, so the
  # cross-condition figures render here only once that ladder has all five rungs too.
  open_done=1
  for e in "${EFFORTS[@]}"; do
    ls $(python -m comptail.data.paths run-glob "$DATASET" --condition open-book --effort "$e" --relative)/run_meta.json >/dev/null 2>&1 \
      || { open_done=0; break; }
  done
  if [ "$open_done" -eq 1 ]; then
    # The geomean axis is a freq-table column, so this one needs no factorial design.
    python -m comptail.analysis.plots acc-vs-geomean-conditions --dataset "$DATASET" --model "$MODEL"
  else
    echo ">>> open-book ladder incomplete -> skipping the cross-condition figures"
  fi

  # The factorial figures read the `scenario` column, which only a stratified freq table
  # carries -- a sweep over an unstratified pool has no 2^k design to render.
  if head -1 "$(python -m comptail.data.paths freq "$DATASET" --relative)" | grep -q scenario; then
    python -m comptail.analysis.plots factorial-all --dataset "$DATASET" --model "$MODEL"
    if [ "$open_done" -eq 1 ]; then
      python -m comptail.analysis.plots factorial-compare --dataset "$DATASET" --model "$MODEL"
    fi
  else
    echo ">>> $DATASET carries no scenario column -> skipping the factorial figures"
  fi
else
  echo ">>> other effort levels still pending -> skipping plot (last task will render)"
fi
