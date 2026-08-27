#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --job-name=comptail-pvdump
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%j.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%j.err
#
# comptail freq stage: rebuild the WHOLE enwiki pageview axis from Wikimedia's
# monthly dumps, so no title ever needs a REST call again.
#
# This is the pageviews counterpart to scripts/qlever_build.sh — the same trade
# the self-hosted QLever endpoint makes for SPARQL, made for popularity. The API
# sustains ~2.3 titles/s, which is why a screener candidate costs ~8 minutes cold
# and why the popularity half of the screen is not run over the measured cross
# product. A local table turns every one of those calls into a sqlite lookup.
#
# Queue:
#   sbatch scripts/build_pvdump.slurm
#   sbatch scripts/build_pvdump.slurm /archive/mbrownr1/comptail/pvdump   # explicit root
#
# ALL-AGENTS IS NOT BUILDABLE HERE, which is why AGENTS below is not all three.
# `all-agents` is user + spider + automated, but Wikimedia STOPPED PUBLISHING the
# spider dump after 2023-02 — measured 2026-08-15, 22 of this window's 36 months
# have no spider file, and the user/automated files hold their size across the
# cutoff, so that traffic was dropped rather than folded in. The CLI refuses the
# default agent set in about a second rather than finding out five hours in.
# The two complete alternatives over 202201-202412 are `user` and
# `user automated`; this job takes `user automated`, and the agent set is recorded
# in both the merged filename and the cache key, so the two can never blend.
#
# WHAT IT COSTS at --agents user automated: 72 dumps, ~150 GB compressed (user
# 2.66 GB/month + automated 1.50; spider would have been 5.98). Nothing raw is
# stored — each dump is streamed through bzip2 -> gawk -> sort -> gzip and only
# the filtered part lands on disk (~14 GB for 72). The merged table is ~430 MB.
#
# NEVER FILTER ON page_id. The 2026-08-15 run tested `$3 != "null"` to drop the
# SQL-injection probes the dumps are full of, and that silently deleted 100% of
# mobile-app traffic — every app row carries a null page_id — plus a little
# desktop. It undercounted every title by ~0.5-2% and had to be rebuilt. The junk
# titles it removed were harmless: nothing ever looks them up. Fixed and pinned by
# tests/test_pvdump.py; the corrected filter reproduces the API exactly (16/16
# titles over 202201 and 202412, from 17 views to 456,495).
#
# WHY --jobs 3. dumps.wikimedia.org admits about three concurrent connections at
# ~5 MB/s each and 429s the fourth — the same per-IP shape as the search egress
# and the QLever allowance. So the whole build is DOWNLOAD-bound at ~15 MB/s,
# i.e. ~3-4h at 150 GB, and raising --jobs converts throughput into 429s. Do not
# widen it.
#
# RESUMABLE. Each part is written to a .tmp and renamed only on success, so a
# walltime kill loses at most the three in-flight parts; resubmitting the same
# command skips every part already on disk. `fetch` exits non-zero if any part
# failed, listing them, and a rerun retries only those.
#
# The parts default to data/cache/pvdump, but /home is 98% full, so this job puts
# them on /archive instead.

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

ROOT="${1:-/archive/mbrownr1/comptail/pvdump}"
# See the all-agents note above: `user` and `user automated` are the complete sets.
AGENTS="${2:-user automated}"

echo "Loading environment..."
set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u

mkdir -p "$ROOT"
echo ">>> pvdump  root=$ROOT  agents=$AGENTS  window=$(python -c 'from comptail import config; print(config.PAGEVIEWS_START, config.PAGEVIEWS_END)')"
df -h "$ROOT" | tail -1

python -u -m comptail.freq.pvdump status --root "$ROOT" --agents $AGENTS

# Stage 1: stream every dump into a filtered, sorted part. The bulk of the runtime.
echo ">>> fetch (download-bound, ~2h cold at --agents user, minutes when resumed)"
python -u -m comptail.freq.pvdump fetch --root "$ROOT" --agents $AGENTS --jobs 3 --sort-mem 4G

# Stage 2: sum the parts into one title -> total table with a flat-memory merge.
echo ">>> merge"
python -u -m comptail.freq.pvdump merge --root "$ROOT" --agents $AGENTS --sort-mem 8G

# Stage 3: write the totals into the cache under this agent set's own index.
#
# --overwrite is REQUIRED on a rebuild and is safe only because the agent set is
# part of the cache key. `load` skips titles already present, so a repair run over
# an index that already holds rows would write nothing and silently keep the old
# numbers — which is exactly the case here, the 2026-08-15 run having loaded 53.1M
# rows under `automated+user` with a filter that dropped every mobile-app view.
# The ~294k API-fetched rows live under `all-agents`, a different key, so they are
# untouched and every frozen freq_table*.csv keeps the numbers it was built from.
#
# DO NOT pass --overwrite with the full all-agents set: that index IS the API's,
# and overwriting it would move the axis under finished sweeps. (`fetch` refuses
# all-agents anyway, the spider dump having ended 2023-02.)
OVERWRITE="${3:---overwrite}"
echo ">>> load ($OVERWRITE)"
python -u -m comptail.freq.pvdump load --root "$ROOT" --agents $AGENTS $OVERWRITE

echo ">>> done. every enwiki title is now a cache hit for this agent set — a"
echo ">>> screener pageview pass should drop from ~8 min to seconds."
