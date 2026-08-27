#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --time=12:00:00
#SBATCH --job-name=comptail-relgraph
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%j.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%j.err
#
# comptail relation graph: measure EVERY Wikidata property, then enumerate every
# ordered relation combination as a chain skeleton and score the pool each would
# project. Writes data/relgraph/{properties,classes,signatures,inverse}.csv and the
# skeleton cross product.
#
# No GPU and no model — this is QLever queries and one offline cross product.
#
# Queue:
#   sbatch scripts/run_relgraph.slurm                 # all four stages
#   STAGE=signatures sbatch scripts/run_relgraph.slurm
#   MIN_ROWS=100 sbatch scripts/run_relgraph.slurm    # measure thinner properties too
#   EXTEND_TOP=5000 sbatch scripts/run_relgraph.slurm # more 3-hop extensions
#
# Two different floors, deliberately. MIN_ROWS is the MEASUREMENT floor: which
# properties get their five per-property queries. ENUM_FLOOR is what enters the cross
# product, and it defaults to 0 — EVERY property Wikidata defines, 1,776 entity-valued
# against 1,846 possible terminals, i.e. 3,278,496 ordered pairs. Measuring below
# MIN_ROWS would be wasted work, since anything under it is rejected as `thin_property`
# whatever its counts turn out to be; it still appears in the file carrying that reason.
#
# RESUMABLE, which matters because the middle stage is ~4h of per-property queries.
# `properties` re-saves its csv every 25 properties and skips anything already
# counted; `signatures` appends one property at a time and skips what the file has.
# Resubmitting this exact command continues where a walltime kill left off. A
# property the endpoint cannot answer for is logged and left as a gap, never an abort
# — one 500 on candidate 8 of 10 killed an earlier overnight screen outright.
#
# NO JOB ARRAY, deliberately, for the same reason run_screen.slurm has none: the
# stages would contend for one per-IP allowance against QLever, and a heavy query
# there measurably destabilizes the endpoint for everything behind it (a whole-graph
# signature scan 502'd the next three queries).
#
# Scale, measured 2026-08-10: the property inventory and the grouped usage scan are
# ~13s together; class sizes ~1s; then ~1,800 properties x 5 queries at ~0.3-17s each
# (P2860 with 314M triples is the slow end) ~= 4h; the cross product itself is offline
# and takes minutes. --time=12:00:00 is headroom for an overnight run.
#
# Reading the output: skeletons.csv holds EVERY ordered combination, rejected ones
# included with the reason in `reject`, so the file is the complete record rather
# than a shortlist. `est_pool` is a PRIOR, not a measurement — it is what ranks
# candidates for run_screen.slurm, which measures the ones worth measuring.

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

STAGE="${STAGE:-all}"
MIN_ROWS="${MIN_ROWS:-1000}"
ENUM_FLOOR="${ENUM_FLOOR:-0}"
EXTEND_TOP="${EXTEND_TOP:-2000}"
TIMEOUT="${TIMEOUT:-60}"

echo "Loading environment..."
# Conda activation scripts can reference optional unset vars, so disable nounset
# during activation only.
set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u

OUT_DIR=data/relgraph
echo ">>> relgraph stage=$STAGE min_rows=$MIN_ROWS enum_floor=$ENUM_FLOOR extend_top=$EXTEND_TOP"
for f in properties signatures classes inverse; do
  [ -f "$OUT_DIR/$f.csv" ] && echo ">>>   $f.csv: $(( $(wc -l < "$OUT_DIR/$f.csv") - 1 )) rows"
done
echo ">>> resumable: resubmit this exact command to continue after a timeout"

python -u -m comptail.data.relgraph "$STAGE" \
  --min-rows "$MIN_ROWS" \
  --enumerate-floor "$ENUM_FLOOR" \
  --extend-top "$EXTEND_TOP" \
  --timeout "$TIMEOUT"

echo
echo ">>> best-projecting 2-hop skeletons"
python -u -m comptail.data.relgraph top --top 30 --hops 2 || true
echo
echo ">>> best-projecting 3-hop skeletons"
python -u -m comptail.data.relgraph top --top 20 --hops 3 || true
echo
echo ">>> next: measure the ranked skeletons rather than trusting the prior"
echo "      sbatch scripts/run_screen.slurm            # then, with --from-skeletons:"
echo "      python -m comptail.data.screen --candidates all --from-skeletons --top 25"
