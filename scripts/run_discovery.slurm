#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --job-name=comptail-discovery
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%j.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%j.err
#
# comptail candidate discovery, end to end: the skeleton migration, the answer-concentration
# backfill, the intersect measurement and the metapath walk, chained with --dependency=afterok so
# the endpoint jobs never contend. This is the same chaining `pipeline.py --submit` already does.
#
#   ENDPOINT=http://localhost:7001 PHASE=all    sbatch scripts/run_discovery.slurm   # submit the DAG
#   ENDPOINT=http://localhost:7001 PHASE=all DRY_RUN=1 sbatch scripts/run_discovery.slurm
#   PHASE=migrate sbatch scripts/run_discovery.slurm     # the skeleton rewrite alone
#
# CONCURRENCY IS THE SHARED BUDGET, NOT THE CPU. Every job below draws on one endpoint, so the
# dependency chain is what keeps them from splitting one allowance three ways; `qlimit`'s
# file-locked token bucket is the backstop if they are ever submitted independently.
#
# WHAT THIS DOES NOT SUBMIT. `cover.py` is a library the screen and the measure CLIs reach through
# --cover, not a stage; and the ridge negative result is ~2 minutes of CPU over a csv. Both are
# login-node work, the same call `run_closure.slurm` makes about its `extend` step.
#
# THE MIGRATION IS RUN BY HAND THE FIRST TIME. It rewrites 285 MB of gzipped skeletons in place,
# and its dry run is the diff worth reading before anything is written — `PHASE=all` includes it
# only so a repeat run is one submission.

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

PHASE="${PHASE:-all}"
ENDPOINT="${ENDPOINT:-}"

set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u

run_migrate() {
  echo ">>> migrate: recompute every skeleton's reject cell against the current UNASKABLE"
  if [ "${DRY_RUN:-0}" = "1" ]; then
    python -u -m comptail.data.reject
  else
    python -u -m comptail.data.reject --apply
  fi
}

submit_all() {
  local dep=""
  local jid
  # The migration is a plain step of this job rather than a submitted one, since it needs no
  # endpoint and nothing downstream can start before it anyway.
  run_migrate

  jid=$(ENDPOINT="$ENDPOINT" BACKFILL=1 MIN_POOL="${MIN_POOL:-1000}" \
        sbatch --parsable --array=0-7 scripts/run_measure_pools.slurm)
  echo ">>> backfill (answer concentration) -> job $jid"
  dep="--dependency=afterok:$jid"

  jid=$(ENDPOINT="$ENDPOINT" sbatch --parsable $dep scripts/run_shapes.slurm)
  echo ">>> intersect measurement -> job $jid"
  dep="--dependency=afterok:$jid"

  jid=$(ENDPOINT="$ENDPOINT" PHASE=sample sbatch --parsable $dep scripts/run_metapath.slurm)
  echo ">>> metapath sample -> job $jid"

  jid=$(ENDPOINT="$ENDPOINT" PHASE=walk HOPS="${HOPS:-2}" BEAM="${BEAM:-25}" \
        sbatch --parsable --dependency=afterok:$jid --array=0-7 scripts/run_metapath.slurm)
  echo ">>> metapath walk -> job $jid"

  jid=$(PHASE=count sbatch --parsable --dependency=afterok:$jid scripts/run_metapath.slurm)
  echo ">>> metapath count -> job $jid"
  echo ">>> watch with: squeue -u \$USER"
}

case "$PHASE" in
  migrate) run_migrate ;;
  all)     submit_all ;;
  *)       echo "unknown PHASE=$PHASE (want all|migrate)" >&2; exit 1 ;;
esac
