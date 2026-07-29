#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-task=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=72:00:00
#SBATCH --job-name=comptail-bcomp
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err
#SBATCH --array=0-4

# comptail BROWSECOMP sweep, one INDEPENDENT job per effort rung. Unlike the other
# sweeps this file drives BOTH conditions; CONDITION picks which per-rung module runs:
#   CONDITION=closed-book -> comptail.browsecomp.runner        (no search tool)
#   CONDITION=open-book   -> comptail.browsecomp.search_runner (agentic web search)
# Each rung freezes
#   data/results/{model_tag}/{dataset}/{condition}/{effort}/results_{dataset}.jsonl
#   (+ traces_{dataset}.jsonl + run_meta.json)
# Items are written the moment they finish, so a job killed at the walltime keeps
# everything it already paid for.
#
# BrowseComp is the H3 stress test: 1266 single questions built to be unanswerable
# without browsing, so closed-book accuracy should sit near zero and the open-book
# ladder is where the rescue (if any) shows up. Read every open-book claim against the
# `leaked` column — these questions are exactly the ones a search engine may answer
# outright (see CLAUDE.md).
#
# Queue the open-book ladder on the 200-item sample (the default):
#   sbatch scripts/run_browsecomp_sweep.slurm
# The closed-book ladder. It does no searching, so drop the %1 throttle and run the
# five rungs in PARALLEL — nothing is shared between them but the GPU pool:
#   CONDITION=closed-book sbatch --array=0-4 scripts/run_browsecomp_sweep.slurm
# Another dataset / model / seed (positional args):
#   sbatch scripts/run_browsecomp_sweep.slurm browsecomp Qwen/Qwen3-8B 0
# A subset of rungs (indices into EFFORTS below):
#   sbatch --array=3,4%1 scripts/run_browsecomp_sweep.slurm
# Smoke-test end-to-end before committing the full sweep:
#   SMOKE_LIMIT=5 sbatch --array=1 scripts/run_browsecomp_sweep.slurm
#
# The `%1` on --array is REQUIRED for open-book and pointless for closed-book: search
# is the bottleneck and the engines rate-limit this institution's egress IP, so
# concurrent rungs would split one allowance, finish no sooner, and idle five GPUs.
# Serialized, each rung also reuses the search cache the earlier ones filled — the
# first rung pays for nearly every query and the rest are close to free.
#
# SIZING (open-book, from the wd_birthplace measurements in CLAUDE.md): BrowseComp
# episodes search far more than the templated 2-hop items do. The 200-item sample is
# roughly 1600 unique queries at the observed ~1 q/s ceiling, so expect the first rung
# to be search-bound for well under an hour and later rungs to be much faster. The full
# 1266-item `browsecomp` slug is ~6x that on rung one — run the sample first and only
# move to the full set once its ladder shape is settled.
#
# comptail.browsecomp.sweep drives all five rungs in ONE process; it is the
# interactive/non-slurm path, and this file does not call it.
#
# open-book needs OUTBOUND HTTPS from the compute node. If the node is air-gapped the
# loop treats every failed query as an empty result set and finishes a "retrieval" run
# that never retrieved, so run_browsecomp_search_eval.py preflights a live search
# BEFORE loading the model and exits non-zero if it cannot reach the web. Check it once
# on a compute node (see PREFLIGHT ONLY at the bottom) before queueing all five rungs.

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

# Effort ladder — the array index picks one rung (default 0 when run outside an array).
# Rung names come from BROWSECOMP_EFFORT_LEVELS in src/comptail/browsecomp/prompt.py,
# which reuses EFFORT_LEVELS' enforced thinking budgets and swaps only the instruction.
# Keep this list FIXED and in ladder order — the array index means nothing otherwise,
# and the completion gate at the bottom checks the same five.
EFFORTS=(none low medium high xhigh)
IDX="${SLURM_ARRAY_TASK_ID:-0}"
EFFORT="${EFFORTS[$IDX]}"

CONDITION="${CONDITION:-open-book}"
case "$CONDITION" in
  open-book)   EVAL_MODULE=comptail.browsecomp.search_runner ;;
  closed-book) EVAL_MODULE=comptail.browsecomp.runner ;;
  *) echo "ERROR: CONDITION must be open-book or closed-book, got '$CONDITION'" >&2; exit 2 ;;
esac

# Dataset + model are positional (defaults chosen for this study).
DATASET="${1:-browsecomp_sample}"
MODEL="${2:-Qwen/Qwen3.5-9B}"
SEED="${3:-0}"  # fixed seed -> reproducible sampled decoding

# The decrypted items are gitignored (benchmark-contamination rule, see CLAUDE.md), so a
# fresh checkout has none. Fail here rather than after a multi-minute model load. Build
# on a LOGIN node: it needs outbound HTTPS, which compute nodes often lack.
ITEMS_FILE="data/items_${DATASET}.jsonl"
if [ ! -s "$ITEMS_FILE" ]; then
  echo "ERROR: $ITEMS_FILE is missing or empty." >&2
  echo "       BrowseComp plaintext is never committed; rebuild it on a login node:" >&2
  echo "         python -m comptail.browsecomp.build --sample-n 200 --seed 0" >&2
  exit 3
fi

# Search is the bottleneck in open-book, so fan out hard: measured 0.29 q/s at 4 threads
# vs 0.98 q/s at 16 on this host. The ceiling is the engines blocking this institution's
# egress IP, not request rate, so raising this further buys little (see CLAUDE.md).
SEARCH_CONCURRENCY="${SEARCH_CONCURRENCY:-16}"

# Optional smoke-test cap: `SMOKE_LIMIT=5 sbatch --array=1 ...` runs a handful of items
# end-to-end to validate a new model/dataset before committing a full sweep. Unset (the
# default) runs the whole dataset.
LIMIT_ARG=()
[ -n "${SMOKE_LIMIT:-}" ] && LIMIT_ARG=(--limit "$SMOKE_LIMIT")

# Only the search path takes the search knobs.
COND_ARGS=()
[ "$CONDITION" = "open-book" ] && COND_ARGS=(--search-concurrency "$SEARCH_CONCURRENCY")

echo ">>> browsecomp $CONDITION  dataset=$DATASET  model=$MODEL  effort=$EFFORT  seed=$SEED  limit=${SMOKE_LIMIT:-<none>}"
python -m "$EVAL_MODULE" \
  --dataset "$DATASET" \
  --model "$MODEL" \
  --effort "$EFFORT" \
  --gpu-mem 0.90 \
  --seed "$SEED" \
  "${COND_ARGS[@]}" \
  "${LIMIT_ARG[@]}"

echo ">>> done (effort=$EFFORT). result under data/results/*/${DATASET}/${CONDITION}/${EFFORT}/results_${DATASET}.jsonl"

# Each task, having written its own rung, checks whether the full set now exists; the last
# rung to finish sees all five and renders. Gate on run_meta.json — both eval scripts write
# it strictly last, so it marks a finished rung. Both summaries are idempotent.
all_done=1
for e in "${EFFORTS[@]}"; do
  ls data/results/*/"$DATASET"/"$CONDITION"/"$e"/run_meta.json >/dev/null 2>&1 || { all_done=0; break; }
done
if [ "$all_done" -eq 1 ]; then
  echo ">>> all effort rungs present -> summarizing"
  # NOT `comptail.analysis.plots acc-vs-reasoning`: it loads results through eval.io, whose
  # schema is the 3-hop correct_2hop/a/b, and BrowseComp results carry correct_match instead.
  python -m comptail.browsecomp.summary \
    --dataset "$DATASET" --model "$MODEL" --condition "$CONDITION"
  # Traces ARE the shared ItemTrace schema (one hop, labelled "2hop"), so this works as-is
  # and is the diagnostic for a flat ladder: it reports thinking tokens actually spent.
  python -m comptail.analysis.traces \
    --dataset "$DATASET" --model "$MODEL" --condition "$CONDITION"
else
  echo ">>> other effort rungs still pending -> skipping summary (last task will render)"
fi

# The judge is a SEPARATE, off-GPU pass over these frozen files; do not run it here. It
# needs the gateway, not a GPU, and re-running it must not require re-running the sweep:
#   python -m comptail.browsecomp.judge --dataset "$DATASET" --model "$MODEL" \
#     --condition "$CONDITION"
#
# PREFLIGHT ONLY (open-book) — prove a compute node can reach the web before queueing a
# sweep that would otherwise silently retrieve nothing. Every open-book task also
# preflights itself before loading the model. Loads no model, needs no GPU, takes seconds:
#   srun -A ia1 -p debug --qos=normal --time=00:05:00 \
#     bash -lc 'eval "$(conda shell.bash hook)"; conda activate comptail; \
#               cd /home/mbrownr1/comptail; \
#               python -m comptail.browsecomp.search_runner --preflight-only'
# If that fails the node has no egress: export HTTPS_PROXY above, or run elsewhere.
