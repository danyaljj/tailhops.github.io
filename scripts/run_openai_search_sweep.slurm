#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --job-name=comptail-oai-search
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err
#SBATCH --array=0-3%1
#
# comptail OPEN-BOOK (H3) sweep for a GATEWAY model — the agentic search condition run
# through comptail.agent.gateway instead of vLLM. Freezes, per rung,
#   data/results/{model_tag}/{n}-hop/{dataset}/open-book/{effort}/results_{dataset}.jsonl
#   (+ traces_{dataset}.jsonl with every query, its snippets and gold_in_snippets,
#    + run_meta.json)
#
# NO GPU: the backend is pure API calls, so there is no model to load and nothing to
# hold a GPU for. A handful of CPUs covers the client-side fan-out.
#
# One INDEPENDENT job per rung, but the `%1` on --array runs them ONE AT A TIME, the
# same throttle run_search_sweep.slurm uses and for the same reason: the engines
# rate-limit per IP, so concurrent rungs would split one search allowance and finish no
# sooner (CLAUDE.md's search-egress bullet). Serialized, each rung also replays the
# response cache the earlier ones filled, which is most of the speedup. Splitting into
# array tasks rather than one long job means a failure or walltime kill costs only its
# own rung, and each rung gets a full 12h instead of sharing one budget. Items are
# persisted the moment their three hops finish, so even a killed rung keeps what it paid
# for and a resubmit of that index is cheap.
#
# Queue (the 400-item mini set, gpt-5-nano, four rungs — ~$6 at list price):
#   sbatch scripts/run_openai_search_sweep.slurm
# Another dataset / model (positional):
#   sbatch scripts/run_openai_search_sweep.slurm work_author_birthplace_stratified gpt-5-nano-2025-08-07
# A subset of rungs — the ARRAY RANGE is the ladder selector (indices into EFFORTS):
#   sbatch --array=2,3%1 scripts/run_openai_search_sweep.slurm      # medium + high only
#   PLOT_RUNGS="none low medium high xhigh" sbatch --array=0-4%1 \
#     scripts/run_openai_search_sweep.slurm                         # include xhigh
# Smoke-test end-to-end first (~5 items, cents):
#   SMOKE_LIMIT=5 sbatch --array=1 scripts/run_openai_search_sweep.slurm
#
# TWO WAYS TO SPEND REAL MONEY BY ACCIDENT, both guarded below:
#   1. config.GATEWAY_MODEL defaults to openai/gpt-5.2, NOT nano. Omitting --model
#      silently runs a far more expensive model, so MODEL is always passed explicitly.
#   2. `gpt-5-nano` and `gpt-5-nano-2025-08-07` are different model_tag slugs and write
#      to different result trees. The dated id is the default here because it is what
#      the existing closed-book runs used; changing it forks the tree.
#
# xhigh is index 4 and the default array range STOPS AT 3, so it does not run.
# GATEWAY_EFFORT_LADDER maps it and `high` to the same server-side reasoning_effort, so
# it is not an effort contrast — it differs only in its episode output ceiling, while
# costing roughly double `high`. Run --array=0-4%1 only if you want that ceiling.
#
# This job needs OUTBOUND HTTPS from the compute node for search (the gateway alone is
# not enough). comptail.agent.gateway preflights a live query before the first request
# and exits non-zero if it cannot reach the web, so a node without egress fails fast
# instead of completing a "retrieval" run that never retrieved. Prove a node can do it
# once before queueing (see PREFLIGHT ONLY at the bottom).

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

# The gateway key + base URL come from a repo-root .env, which config.py loads via
# python-dotenv at import. Fail before the allocation is spent on a run that can't auth.
if [ ! -f "$REPO_DIR/.env" ]; then
  echo "ERROR: $REPO_DIR/.env not found (needs WSE_API_KEY + COMPTAIL_GATEWAY_BASE_URL)" >&2
  exit 1
fi
if ! grep -q '^WSE_API_KEY=' "$REPO_DIR/.env"; then
  echo "ERROR: WSE_API_KEY not set in $REPO_DIR/.env" >&2
  exit 1
fi

# `auto` reorders the ddgs engine pool to put wikipedia and grokipedia first, which
# would couple retrieval quality to the pageviews axis this study regresses against
# (CLAUDE.md). config.DDGS_BACKEND pins an explicit pool; refuse an override to auto.
if [ "${COMPTAIL_DDGS_BACKEND:-}" = "auto" ]; then
  echo "ERROR: COMPTAIL_DDGS_BACKEND=auto puts wikipedia/grokipedia first — see CLAUDE.md" >&2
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

# Dataset + model are positional; the model is never left to config.GATEWAY_MODEL.
DATASET="${1:-work_author_birthplace_stratified_mini}"
MODEL="${2:-gpt-5-nano-2025-08-07}"

# Effort ladder — the array index picks one rung (default 0 when run outside an array).
# Keep this list FIXED and in ladder order: the array index means nothing otherwise, and
# the default --array=0-3 range deliberately stops before xhigh. Rung names come from
# EFFORT_LEVELS in src/comptail/eval/runner.py, NOT the OpenAI effort names —
# comptail.agent.gateway maps none->minimal itself. The closed-book gateway sweep is the
# one that takes minimal..high directly.
EFFORTS=(none low medium high xhigh)
IDX="${SLURM_ARRAY_TASK_ID:-0}"
EFFORT="${EFFORTS[$IDX]}"

# Which rungs must exist before the last task renders; defaults to the default array
# range, so a --array=0-4%1 run needs PLOT_RUNGS set to include xhigh.
PLOT_RUNGS="${PLOT_RUNGS:-none low medium high}"

# Search is the bottleneck: the engines block this institution's egress IP, so the
# ceiling is ~1 q/s no matter how many threads ask (CLAUDE.md). 16 is where the
# measured rate plateaus. Gateway requests are separate and not the constraint.
SEARCH_CONCURRENCY="${SEARCH_CONCURRENCY:-16}"
GATEWAY_CONCURRENCY="${GATEWAY_CONCURRENCY:-8}"

LIMIT_ARG=()
[ -n "${SMOKE_LIMIT:-}" ] && LIMIT_ARG=(--limit "$SMOKE_LIMIT")

ITEMS="$(python -m comptail.data.paths items "$DATASET" --relative)"
if [ ! -f "$ITEMS" ]; then
  echo "ERROR: $ITEMS not found — draw it with python -m comptail.analysis.stratification" >&2
  exit 1
fi
echo ">>> openai search sweep  dataset=$DATASET ($(wc -l < "$ITEMS") items)  model=$MODEL"
echo ">>> effort=$EFFORT (array idx $IDX)  limit=${SMOKE_LIMIT:-<none>}  search_concurrency=$SEARCH_CONCURRENCY"

# One rung per task; --efforts takes a list but this task owns exactly one.
python -u -m comptail.agent.gateway \
  --dataset "$DATASET" \
  --model "$MODEL" \
  --efforts "$EFFORT" \
  --search-concurrency "$SEARCH_CONCURRENCY" \
  --concurrency "$GATEWAY_CONCURRENCY" \
  "${LIMIT_ARG[@]}"

MODEL_TAG=$(python -c "from comptail.config import model_tag; print(model_tag('$MODEL'))")
echo ">>> done (effort=$EFFORT). result under data/results/${MODEL_TAG}/${DATASET}/open-book/${EFFORT}/"

# Each task, having written its own rung, checks whether the full ladder now exists; the
# last one to finish sees them all and renders. Gate on run_meta.json, which
# run_search_eval writes strictly last, so it marks a finished rung rather than a started
# one. Under `%1` only one task runs at a time, so there is no double-render race.
# A --limit run is a smoke test and never plots: it would overwrite a real figure with
# one drawn from five items.
if [ -n "${SMOKE_LIMIT:-}" ]; then
  echo ">>> smoke run (--limit) -> skipping plots"
  exit 0
fi
all_done=1
for e in $PLOT_RUNGS; do
  ls $(python -m comptail.data.paths run-glob "$DATASET" --condition open-book --effort "$e" --relative)/run_meta.json >/dev/null 2>&1 || { all_done=0; break; }
done
if [ "$all_done" -eq 1 ]; then
  echo ">>> all rungs present ($PLOT_RUNGS) -> rendering figures"
  # --condition open-book is REQUIRED: both tools default to closed-book and would
  # otherwise render the wrong condition under this sweep's name. It also puts
  # `open-book` in the filenames so these don't overwrite the closed-book PNGs.
  python -m comptail.analysis.plots acc-vs-reasoning \
    --dataset "$DATASET" --model "$MODEL" --condition open-book
  python -m comptail.analysis.plots acc-vs-geomean \
    --dataset "$DATASET" --model "$MODEL" --condition open-book
  # No cross-condition figure here: the closed-book gateway runs are filed under OpenAI
  # effort names, so the two ladders share no rung name to intersect on.
  python -m comptail.analysis.traces \
    --dataset "$DATASET" --model "$MODEL" --condition open-book
else
  echo ">>> other rungs still pending -> skipping plots (last task will render)"
fi

# PREFLIGHT ONLY — prove a compute node can reach the search engines before queueing.
# Loads no dataset, spends no gateway tokens, takes seconds:
#   srun -A ia1 -p debug --qos=normal --time=00:05:00 \
#     bash -lc 'eval "$(conda shell.bash hook)"; conda activate comptail; \
#               cd /home/mbrownr1/comptail; \
#               python -m comptail.agent.gateway --preflight-only'
# If that fails the node has no egress: export HTTPS_PROXY above, or run elsewhere.
