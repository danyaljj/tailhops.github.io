#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-task=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=48:00:00
#SBATCH --job-name=comptail-samplesweep
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err
#SBATCH --array=0-109

# The random-sample reasoning-effort sweep: comptail.eval.sample_design already froze a manifest
# of 10 splits per hop count 2..12 (110 total; 6-hop and 9-hop top up with their largest sub-500
# pools since fewer than 10 clear a flat 500-item floor there), 500 items each (fewer for a
# topped-up split, capped at its own pool size), under
# data/eval_runs/designs/uniform/seed${SEED}/. One array task = one split, run through the
# closed-book [none low medium high] ladder via eval.sweep (xhigh is not part of this design;
# it lands later). Results and traces land under the manifest's own root, never
# data/results/, so this never collides with a full-split sweep of the same pool:
#   data/eval_runs/designs/uniform/seed${SEED}/results/{model_tag}/{n}-hop/{split}/closed-book/{effort}/
#
# UNTHROTTLED by decision: this cluster's one debug node has 10 GPUs and another sweep (job 18564
# at submission time) already holds 8 of them. This array requests 1 GPU/task with no `%N` cap, so
# slurm queues every task not yet running and grabs a GPU the moment one frees up -- including all
# 10 once that job drains -- rather than sitting capped at 2 for the sweep's whole duration.
#
# One-time setup (regenerate only if the seed/per-hop/n-items design should change):
#   python -m comptail.eval.sample_design --seed 0 --per-hop 10 --n-items 500
# Queue the whole array:
#   sbatch scripts/run_sample_sweep.slurm
# One split only (smoke test):
#   sbatch --array=0 scripts/run_sample_sweep.slurm

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

echo "Loading environment..."
set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"

nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader || true

SEED="${1:-0}"
MODEL="${2:-Qwen/Qwen3.5-9B}"
DESIGN_ROOT="data/eval_runs/designs/uniform"
DESIGN_DIR="$DESIGN_ROOT/seed${SEED}"
# NOT $DESIGN_DIR/results: `out_path_for`/`results_dir` already append a "results/" segment
# under whatever root they are given, so this root is the design dir itself.
RESULTS_ROOT="$DESIGN_DIR"

if [ ! -f "$DESIGN_DIR/manifest.json" ]; then
  echo "no manifest at $DESIGN_DIR/manifest.json -- run comptail.eval.sample_design first" >&2
  exit 1
fi

mapfile -t SPLITS < "$DESIGN_DIR/splits_all.txt"
IDX="${SLURM_ARRAY_TASK_ID:-0}"
SPLIT="${SPLITS[$IDX]}"
ITEM_IDS_FILE="$DESIGN_DIR/item_ids/${SPLIT}.json"

echo ">>> sample sweep  seed=$SEED  split=$SPLIT (task $IDX)  model=$MODEL  n_items=$(python -c "import json;print(len(json.load(open('$ITEM_IDS_FILE'))))")"

# A cancelled+resubmitted array must not redo a rung this split already finished: `run_meta.json`
# is written strictly last by run_one, so its presence is the reliable per-rung completion marker.
pending_efforts() {
  local e
  for e in none low medium high; do
    ls "$RESULTS_ROOT"/results/*/*/"$SPLIT"/closed-book/"$e"/run_meta.json >/dev/null 2>&1 || echo "$e"
  done
}

# Landing on a GPU mid-teardown from the previous task reads its residual memory as unavailable
# and vLLM raises rather than waiting (measured: "Free memory ... less than desired GPU memory
# utilization" on an untherottled array where tasks turn over fast) -- transient, not a code bug,
# so retry a few times with a backoff before giving up. `pending_efforts` is recomputed each
# attempt so a rung that DID finish before a later rung's failure is never redone.
attempt=1
while :; do
  mapfile -t TODO_EFFORTS < <(pending_efforts)
  if [ "${#TODO_EFFORTS[@]}" -eq 0 ]; then
    echo ">>> $SPLIT: every rung already complete"
    break
  fi
  echo ">>> $SPLIT attempt $attempt: running efforts ${TODO_EFFORTS[*]}"
  set +e
  python -m comptail.eval.sweep \
    --split "$SPLIT" \
    --model "$MODEL" \
    --efforts "${TODO_EFFORTS[@]}" \
    --backend vllm \
    --gpu-mem 0.90 \
    --seed "$SEED" \
    --item-ids-file "$ITEM_IDS_FILE" \
    --out-root "$RESULTS_ROOT"
  rc=$?
  set -e
  if [ "$rc" -eq 0 ]; then
    break
  fi
  if [ "$attempt" -ge 4 ]; then
    echo "ERROR: $SPLIT still failing after $attempt attempts -> giving up" >&2
    exit "$rc"
  fi
  attempt=$((attempt + 1))
  sleep 30
done

echo ">>> done split=$SPLIT. results under $RESULTS_ROOT/results/*/*/$SPLIT/closed-book/*/results_${SPLIT}.jsonl"

# Last task standing renders the per-hop and overall figures: check every split x every effort
# has a run_meta.json under this sweep's own results root before declaring the ladder complete.
all_done=1
for s in "${SPLITS[@]}"; do
  for e in none low medium high; do
    ls "$RESULTS_ROOT"/results/*/*/"$s"/closed-book/"$e"/run_meta.json >/dev/null 2>&1 || { all_done=0; break 2; }
  done
done
if [ "$all_done" -eq 1 ]; then
  echo ">>> every split x effort present -> rendering per-hop + overall figures"
  python -m comptail.analysis.sample_sweep \
    --seed "$SEED" --design-root "$DESIGN_ROOT" --model "$MODEL" \
    --efforts none low medium high --results-root "$RESULTS_ROOT" --hop all
else
  echo ">>> sweep still in flight -> skipping the aggregate figures"
fi
