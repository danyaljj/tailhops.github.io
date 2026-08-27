#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --job-name=comptail-openai
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err
#SBATCH --array=0-3
#
# comptail OpenAI-gateway reasoning sweep, one INDEPENDENT job per reasoning budget.
# Unlike run_reasoning_sweep.slurm (in-process vLLM, one GPU per effort), the gateway
# backend is pure API calls — NO GPU, NO CUDA/vLLM setup. Each request is fanned out
# client-side up to COMPTAIL_GATEWAY_CONCURRENCY, so a handful of CPUs is plenty.
#
# The job array runs the 4 OpenAI budgets [minimal low medium high] in parallel, each
# task calling the gateway with a single --reasoning-effort and freezing
#   data/results/{model_tag}/{n}-hop/{dataset}/{effort}/results_{dataset}.jsonl  (+ run_meta.json)
# The array index selects the budget, so every level is isolated (a failure or gateway
# hiccup on one does not touch the others).
#
# NOTE: 4 array tasks hit the gateway simultaneously (4 x COMPTAIL_GATEWAY_CONCURRENCY
# in-flight requests). If that trips a rate limit, either lower concurrency
#   COMPTAIL_GATEWAY_CONCURRENCY=4 sbatch scripts/run_openai_sweep.slurm
# or serialize the budgets in a single job (see the sequential form at the bottom).
#
# Queue (all four budgets):
#   sbatch scripts/run_openai_sweep.slurm
# One dataset / model (positional args):
#   sbatch scripts/run_openai_sweep.slurm work_author_birthplace openai/gpt-5-nano
# A subset of budgets (e.g. only medium + high):
#   sbatch --array=2,3 scripts/run_openai_sweep.slurm

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

# The gateway key + base URL come from a repo-root .env, which config.py loads via
# python-dotenv at import. Fail early (before spinning up the env) if it's missing or
# doesn't carry the key, so we don't waste an allocation on a run that can't auth.
if [ ! -f "$REPO_DIR/.env" ]; then
  echo "ERROR: $REPO_DIR/.env not found (needs WSE_API_KEY + COMPTAIL_GATEWAY_BASE_URL)" >&2
  exit 1
fi
if ! grep -q '^WSE_API_KEY=' "$REPO_DIR/.env"; then
  echo "ERROR: WSE_API_KEY not set in $REPO_DIR/.env" >&2
  exit 1
fi

# Setup Environment
echo "Loading environment..."
# Conda activation scripts can reference optional unset vars, so disable nounset
# during activation only.
set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u

# OpenAI reasoning budgets exposed by the gpt-5 family over the gateway — the array
# index picks one (default 0 when run outside an array). Keep in sync with
# OPENAI_REASONING_EFFORTS in comptail.eval.runner.
EFFORTS=(minimal low medium high)
IDX="${SLURM_ARRAY_TASK_ID:-0}"
EFFORT="${EFFORTS[$IDX]}"

# Dataset + model are positional. Empty MODEL -> run_eval falls back to config.GATEWAY_MODEL.
DATASET="${1:-work_author_birthplace}"
MODEL="${2:-}"

echo ">>> gateway eval  dataset=$DATASET  model=${MODEL:-<config.GATEWAY_MODEL>}  reasoning_effort=$EFFORT"
python -m comptail.eval.runner \
  --dataset "$DATASET" \
  --backend openai \
  --reasoning-effort "$EFFORT" \
  ${MODEL:+--model "$MODEL"}

echo ">>> done (reasoning_effort=$EFFORT). result under data/results/*/${DATASET}/closed-book/$EFFORT/results_${DATASET}.jsonl"

# Auto-plot once the whole sweep has finished. The acc-vs-reasoning figure with
# --backend openai reads the gateway tree (data/results/{model_tag}/{n}-hop/{dataset}/{effort}/
# results_{dataset}.jsonl) and renders the model-tagged figures. Plotting needs all four budgets, so
# each array task, after writing its own, checks whether the full set now exists; the
# last budget to finish sees all four and renders. The glob on */ spans the model_tag
# dir so the check works whether or not MODEL was passed; the $DATASET component scopes
# it to this sweep's dataset. Plotting is idempotent
# (overwrites the same PNGs), so a rare double-render from two tasks is harmless.
# Gate on run_meta.json, NOT results_*.jsonl: the results file is created at run
# start now (incremental per-item writes for crash-safety), so its existence no
# longer means "budget finished". run_meta.json is written only after run_eval
# returns, so it is the reliable completion marker.
#
# The closed-book/ segment is REQUIRED: config.out_path_for inserts the condition
# for backend == "openai" too, so a glob without it can never match and this
# figure would silently never render (which is what it did until 2026-08-09).
all_done=1
for e in "${EFFORTS[@]}"; do
  ls $(python -m comptail.data.paths run-glob "$DATASET" --condition closed-book --effort "$e" --relative)/run_meta.json >/dev/null 2>&1 \
    || { all_done=0; break; }
done
if [ "$all_done" -eq 1 ]; then
  echo ">>> all reasoning budgets present -> rendering figures"
  # No --model -> the plot resolves config.GATEWAY_MODEL, the same default run_eval
  # used to write the tree, so the model_tag subdir matches.
  python -m comptail.analysis.plots acc-vs-reasoning \
    --dataset "$DATASET" --backend openai ${MODEL:+--model "$MODEL"}
  python -m comptail.analysis.plots acc-vs-geomean \
    --dataset "$DATASET" --backend openai ${MODEL:+--model "$MODEL"}
else
  echo ">>> other reasoning budgets still pending -> skipping plot (last task will render)"
fi

# Sequential alternative (one job, all budgets in order — gentler on gateway rate
# limits; drop `#SBATCH --array` above and replace the python call with):
#   python -m comptail.eval.runner --dataset "$DATASET" --backend openai \
#     --reasoning-effort all ${MODEL:+--model "$MODEL"}
