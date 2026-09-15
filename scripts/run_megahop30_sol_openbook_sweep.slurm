#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --job-name=comptail-megahop30-sol-openbook
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err
#SBATCH --array=0-81%2
#
# The H3 open-book (agentic web-search) condition for gpt-5.6-sol, over the SAME megahop30 joint
# sample the closed-book sweep used (data/eval_runs/designs/megahopjoint_sol/seed0/combos.tsv — 82
# (hop, split) combos, item_ids fixed by that design).
#
# COMPOSED QUESTION ONLY: `agent.gateway`'s normal path (`run_search_eval`) runs one episode per
# `hops_for(item)` label — the composed question plus every single-hop control and prefix, as
# many as n_hops + n_prefixes + 1 episodes per item. sol is expensive per episode (search rounds,
# reasoning tokens), so this uses `comptail.agent.gateway_full` instead, which asks ONLY the
# composed question — one episode per item. Its results/traces carry no per-hop account
# (correct_hops/correct_prefixes are empty by design; read with plain JSON, not
# `eval.io.load_results`).
#
# CONCURRENCY, deliberately low: the closed-book sweep of this same model burned ~93% of its
# items into empty completions from HTTP 429s at 8 array tasks x 8 in-process concurrency = 64
# simultaneous gateway requests (see CLAUDE.md / the 2026-09-11 recovery). This array throttles to
# 2 concurrent tasks, each holding gateway concurrency=2 and search-concurrency=2 — at most ~4
# simultaneous gateway requests at a time.
#
# Results land under a dedicated root so this never collides with the closed-book tree:
#   data/eval_runs/results/megahopjoint_sol_openbook/results/{model_tag}/{n}-hop/{split}/open-book/{effort}/
#
# Queue everything:
#   sbatch scripts/run_megahop30_sol_openbook_sweep.slurm
# One combo only (for testing):
#   sbatch --array=0 scripts/run_megahop30_sol_openbook_sweep.slurm

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

if [ ! -f "$REPO_DIR/.env" ]; then
  echo "ERROR: $REPO_DIR/.env not found (needs WSE_API_KEY + COMPTAIL_GATEWAY_BASE_URL)" >&2
  exit 1
fi
if ! grep -q '^WSE_API_KEY=' "$REPO_DIR/.env"; then
  echo "ERROR: WSE_API_KEY not set in $REPO_DIR/.env" >&2
  exit 1
fi

echo "Loading environment..."
set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u

MODEL="gpt-5.6-sol"
DESIGN_DIR="$REPO_DIR/data/eval_runs/designs/megahopjoint_sol/seed0"
COMBOS="$DESIGN_DIR/combos.tsv"
OUT_ROOT="$REPO_DIR/data/eval_runs/results/megahopjoint_sol_openbook"
EFFORTS=(none low medium high)

IDX="${SLURM_ARRAY_TASK_ID:-0}"
LINE=$(awk -F'\t' -v i="$IDX" '$1==i {print; found=1} END{if(!found) exit 1}' "$COMBOS") \
  || { echo "ERROR: no combo at index $IDX in $COMBOS" >&2; exit 1; }
HOP=$(echo "$LINE" | cut -f2)
SPLIT=$(echo "$LINE" | cut -f3)
ITEM_IDS_FILE=$(echo "$LINE" | cut -f4)

echo ">>> combo idx=$IDX hop=$HOP split=$SPLIT model=$MODEL item_ids_file=$ITEM_IDS_FILE"

for EFFORT in "${EFFORTS[@]}"; do
  echo ">>> [$SPLIT] reasoning_effort=$EFFORT (open-book, composed-only)"
  python -m comptail.agent.gateway_full \
    --split "$SPLIT" \
    --model "$MODEL" \
    --effort "$EFFORT" \
    --item-ids-file "$ITEM_IDS_FILE" \
    --out-root "$OUT_ROOT" \
    --concurrency 2 \
    --search-concurrency 2
done

echo ">>> done combo idx=$IDX hop=$HOP split=$SPLIT"
