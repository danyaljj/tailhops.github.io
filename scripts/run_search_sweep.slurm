#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-task=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=144:00:00
#SBATCH --job-name=comptail-search
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err
#SBATCH --array=0-4%1

# comptail AGENTIC RETRIEVAL sweep (H3): the same effort ladder as
# run_reasoning_sweep.slurm, but the model may call a web-search tool mid-reasoning.
# Freezes, per rung,
#   data/results/{model_tag}/{n}-hop/{dataset}/open-book/{effort}/results_{dataset}.jsonl
#   (+ traces_{dataset}.jsonl, which carries every query, its snippets and the
#    gold_in_snippets leakage flag, + run_meta.json)
# The `open-book` dir keeps these off the closed-book ladder's files, so the rescue
# curve can be read against it. Items are written the moment their three hops finish,
# so a job killed at the walltime keeps everything it already paid for.
#
# One INDEPENDENT job per rung, but the `%1` on --array runs them ONE AT A TIME. The
# throttle is the point: search is ~93% of wall time here and the engines rate-limit
# per IP, so concurrent tasks would split one search allowance and finish no sooner
# while idling five GPUs. Serialized, each rung also reuses the search cache the
# earlier ones filled. Splitting into array tasks (rather than one long job) means a
# failure, OOM or walltime kill costs only its own rung, and each rung gets the full
# 72h rather than sharing one budget.
#
# Queue (all 17360 stratified items, Qwen3.5-9B — see the ITEMS note before committing):
#   sbatch scripts/run_search_sweep.slurm
# A subsample / another dataset+model (positional args):
#   ITEMS=1000 sbatch scripts/run_search_sweep.slurm work_author_birthplace Qwen/Qwen3-8B
# A subset of levels (indices into EFFORTS below):
#   sbatch --array=3,4%1 scripts/run_search_sweep.slurm
# Smoke-test end-to-end before committing the full sweep:
#   SMOKE_LIMIT=50 sbatch --array=1 scripts/run_search_sweep.slurm
#
# comptail.agent.sweep still drives all five rungs in one process; it is the
# interactive/non-slurm path, and this file no longer calls it.
#
# UNLIKE the other sweeps this one needs OUTBOUND HTTPS from the compute node. If
# the node is air-gapped the loop would treat every failed query as an empty result
# set and finish a "retrieval" run that never retrieved, so run_search_eval.py does a
# preflight search BEFORE loading the model and exits non-zero if it cannot reach the
# web. Check it works on a compute node once (see PREFLIGHT ONLY at the bottom)
# before queueing all five levels.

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

# Effort ladder — the array index picks one level (default 0 when run outside an array).
# Rung names come from EFFORT_LEVELS in src/comptail/eval/runner.py; the rung's budget is
# spent across the WHOLE episode rather than per turn, so a level costs the same thinking
# tokens whether or not the model searched (verified: 0/150 episodes exceeded the `low`
# budget on the smoke run). Keep this list FIXED and in ladder order — the array index
# means nothing otherwise, and the completion gate at the bottom checks the same five.
EFFORTS=(none low medium high xhigh)
IDX="${SLURM_ARRAY_TASK_ID:-0}"
EFFORT="${EFFORTS[$IDX]}"

# Dataset + model are positional (defaults chosen for this study).
DATASET="${1:-work_author_birthplace_stratified}"
MODEL="${2:-Qwen/Qwen3.5-9B}"
SEED="${3:-0}"  # fixed seed -> reproducible sampled decoding

# Search is the bottleneck, so fan out hard: measured 0.29 q/s at 4 threads vs 0.98 q/s
# at 16 on this host. The ceiling is the engines blocking this institution's egress IP,
# not request rate, so raising this further buys little (see CLAUDE.md).
SEARCH_CONCURRENCY="${SEARCH_CONCURRENCY:-16}"

# ITEMS=0 means no cap: the whole dataset, which for work_author_birthplace_stratified is all 17360
# items since the tail/dense re-cut (it was 10000 under the retired median split). Budget, from
# the 50-item smoke run (~3.6 live queries/item/rung, ~1 q/s, ~1.6s of generation/item): the
# FIRST rung pays ~62k live queries -> ~17h search + ~8h generation ~= 25h, and later rungs run
# ~17h each off the cache it filled, so ~90h for the array with every task inside its own 72h.
# Cap it (ITEMS=10000, or re-stratify with --per-cell) if that is too much. NOTE this default
# is a *dataset* size, not a fixed number — passing work_author_birthplace runs 71468 and does NOT fit.
ITEMS="${ITEMS:-0}"
LIMIT="${SMOKE_LIMIT:-$ITEMS}"
LIMIT_ARG=()
[ "$LIMIT" != "0" ] && LIMIT_ARG=(--limit "$LIMIT")

echo ">>> search eval  dataset=$DATASET  model=$MODEL  effort=$EFFORT  seed=$SEED  limit=${LIMIT}"
python -m comptail.agent.runner \
  --dataset "$DATASET" \
  --model "$MODEL" \
  --effort "$EFFORT" \
  --search-concurrency "$SEARCH_CONCURRENCY" \
  --gpu-mem 0.90 \
  --seed "$SEED" \
  "${LIMIT_ARG[@]}"

echo ">>> done (effort=$EFFORT). result under data/results/*/${DATASET}/open-book/${EFFORT}/results_${DATASET}.jsonl"

# Each task, having written its own rung, checks whether the full set now exists; the last
# rung to finish sees all five and renders. Gate on run_meta.json — run_search_eval writes
# it strictly last, so it marks a finished rung. Plotting is idempotent, and under `%1`
# only one task runs at a time, so there is no double-render race.
all_done=1
for e in "${EFFORTS[@]}"; do
  ls $(python -m comptail.data.paths run-glob "$DATASET" --condition open-book --effort "$e" --relative)/run_meta.json >/dev/null 2>&1 || { all_done=0; break; }
done
if [ "$all_done" -eq 1 ]; then
  echo ">>> all search levels present -> rendering figures"
  # --condition open-book is REQUIRED: without it both tools read the closed-book ladder's
  # subdirs and would render the wrong condition under this sweep's name. It also puts
  # `open-book` in the figure filenames so these don't overwrite the closed-book PNGs.
  python -m comptail.analysis.plots acc-vs-reasoning \
    --dataset "$DATASET" --model "$MODEL" --condition open-book
  python -m comptail.analysis.plots acc-vs-geomean \
    --dataset "$DATASET" --model "$MODEL" --condition open-book
  python -m comptail.analysis.plots grouped-acc-reasoning \
    --dataset "$DATASET" --model "$MODEL" --condition open-book
  python -m comptail.analysis.traces \
    --dataset "$DATASET" --model "$MODEL" --condition open-book

  # The rescue curve is only readable against the closed-book ladder, so the
  # cross-condition figures render here only once that ladder has all five rungs too.
  closed_done=1
  for e in "${EFFORTS[@]}"; do
    ls $(python -m comptail.data.paths run-glob "$DATASET" --condition closed-book --effort "$e" --relative)/run_meta.json >/dev/null 2>&1 \
      || { closed_done=0; break; }
  done
  if [ "$closed_done" -eq 1 ]; then
    # The geomean axis is a freq-table column, so this one needs no factorial design.
    python -m comptail.analysis.plots acc-vs-geomean-conditions --dataset "$DATASET" --model "$MODEL"
  else
    echo ">>> closed-book ladder incomplete -> skipping the cross-condition figures"
  fi

  # The factorial figures read the `scenario` column, which only a stratified freq table
  # carries -- a sweep over an unstratified pool has no 2^k design to render.
  if head -1 "$(python -m comptail.data.paths freq "$DATASET" --relative)" | grep -q scenario; then
    python -m comptail.analysis.plots factorial-all \
      --dataset "$DATASET" --model "$MODEL" --condition open-book
    if [ "$closed_done" -eq 1 ]; then
      python -m comptail.analysis.plots factorial-compare --dataset "$DATASET" --model "$MODEL"
    fi
  else
    echo ">>> $DATASET carries no scenario column -> skipping the factorial figures"
  fi
else
  echo ">>> other effort levels still pending -> skipping plot (last task will render)"
fi

# PREFLIGHT ONLY — prove a compute node can reach the web before queueing a sweep that
# would otherwise silently retrieve nothing. Every task also preflights itself before
# loading the model. Loads no model, needs no GPU, takes seconds:
#   srun -A ia1 -p debug --qos=normal --time=00:05:00 \
#     bash -lc 'eval "$(conda shell.bash hook)"; conda activate comptail; \
#               cd /home/mbrownr1/comptail; \
#               python -m comptail.agent.runner --preflight-only'
# If that fails the node has no egress: export HTTPS_PROXY above, or run elsewhere.
