#!/bin/bash
# Build the local Wikidata index that QLever serves as comptail's enumeration endpoint, replacing
# the public qlever.dev whose per-IP nginx allowance is the real budget of every measurement pass.
#
# WHY THE TRUTHY DUMP IS NOT ENOUGH ON ITS OWN. latest-truthy.nt.gz carries every wdt: statement,
# but measured 2026-08-15 it has ZERO schema:isPartOf triples and its only schema:about is the
# Special:EntityData self-reference — there are no sitelinks in it at all. Every chain query joins
# on the enwiki sitelink pattern (`?nA schema:about ?n ; schema:isPartOf <enwiki>`), so those
# triples are rebuilt from the wb_items_per_site SQL dump by `python -m comptail.data.localdb`.
# That pairing is what keeps this index at ~1.4B triples instead of the full dump's 6.9B.
#
# WHAT IS KEPT, and why it is exactly enough. The local endpoint only ever answers WDQS_ENUM_URL
# traffic — relgraph, measure and screen — never the label-bearing build queries, which go to the
# real WDQS because QLever has no SERVICE wikibase:label. That traffic reads wdt: statements, the
# enwiki sitelink trio, and `rdfs:label` under FILTER(LANG(?l) = "en") in colliding_head_fraction.
# So: all wdt:, @en labels only, enwiki sitelinks only. Every other language and every other wiki
# is dropped, which is ~80% of the dump.
#
# Stages, each skipped when its output is already there:
#   bash scripts/qlever_build.sh fetch      # ~2.5 h, 71 GB, resumable, 3 parallel connections
#   bash scripts/qlever_build.sh filter     # ~30 min, one decompression pass tee'd into two greps
#   bash scripts/qlever_build.sh sitelinks  # ~15 min, the triples the truthy dump omits
#   bash scripts/qlever_build.sh index      # ~1 h on 128 cores
#   bash scripts/qlever_build.sh serve      # seconds
#   bash scripts/qlever_build.sh all
#
# /archive is mounted NOEXEC and NODEV, so the Singularity image lives on /scratch and only data
# lives on /archive; that is also why this script must be run as `bash scripts/qlever_build.sh`
# rather than executed from the archive tree.

set -euo pipefail
trap 'echo "ERROR: failed at line $LINENO" >&2' ERR

QROOT=/archive/mbrownr1/qlever
DIR=$QROOT/wikidata-truthy
REPO=$(cd "$(dirname "$0")/.." && pwd)
PORT="${PORT:-7001}"
export PATH=/scratch/mbrownr1/qlever/bin:$PATH
export LC_ALL=C

# The sitelink stage runs a package module, so the env has to be active — base python has no
# comptail and the stage fails at the very end of a 2 GB download without this.
set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u

WDT_PRED=' <http://www.wikidata.org/prop/direct/P'
LABEL_PRED=' <http://www.w3.org/2000/01/rdf-schema#label> '
SITE_SQL_URL=https://dumps.wikimedia.org/wikidatawiki/latest/wikidatawiki-latest-wb_items_per_site.sql.gz

STEP="${1:-all}"
mkdir -p "$DIR"
cd "$DIR"

do_fetch() {
  [ -f latest-truthy.nt.gz ] && { echo ">>> [fetch] already have latest-truthy.nt.gz"; return; }
  echo ">>> [fetch] downloading the truthy dump (71 GB, ~2.5 h, resumable)"
  bash "$DIR/fetch.sh"
}

do_filter() {
  [ -s wdt.nt ] && [ -s labels.nt ] && { echo ">>> [filter] already filtered"; return; }
  echo ">>> [filter] one decompression pass, tee'd into two fixed-string greps"
  # awk could do this in one process but runs at 1.4M lines/s against grep -F's 4M, which is the
  # pigz floor, so the dump is decompressed once and fanned out instead.
  pigz -dc latest-truthy.nt.gz \
    | tee >(grep -F -- "$WDT_PRED" > wdt.nt) \
          >(grep -F -- "$LABEL_PRED" | grep -F -- '@en .' > labels.nt) \
    > /dev/null
  wc -l wdt.nt labels.nt
}

do_sitelinks() {
  [ -s sitelinks.nt ] && { echo ">>> [sitelinks] already built"; return; }
  if [ ! -f wb_items_per_site.sql.gz ]; then
    echo ">>> [sitelinks] downloading wb_items_per_site (run AFTER fetch; one connection only,"
    echo "                since dumps.wikimedia.org 429s a fourth)"
    curl -LRC - --max-time 7200 -o wb_items_per_site.sql.gz "$SITE_SQL_URL"
  fi
  echo ">>> [sitelinks] converting the enwiki sitelinks the truthy dump omits"
  ( cd "$REPO" && python -m comptail.data.localdb \
      --src "$DIR/wb_items_per_site.sql.gz" --dst "$DIR/sitelinks.nt.gz" )
  pigz -dc sitelinks.nt.gz > sitelinks.nt
  wc -l sitelinks.nt
}

do_index() {
  [ -f wikidata.index.pos ] && { echo ">>> [index] already built"; return; }
  cat > settings.json <<'JSON'
{ "languages-internal": [], "prefixes-external": [""], "locale": { "language": "en", "country": "US", "ignore-punctuation": true }, "ascii-prefixes-only": true, "num-triples-per-batch": 5000000 }
JSON
  echo ">>> [index] building (128 cores; the proof index ran at ~410K triples/s wall)"
  # tee rather than tail, or the whole two-hour build is invisible until it finishes.
  time qlever-index -i wikidata -s settings.json \
    -f wdt.nt -F nt -f labels.nt -F nt -f sitelinks.nt -F nt 2>&1 | tee -a "$DIR/index-build.log"
  du -sh "$DIR"
}

do_serve() {
  # The port is the honest test; `pgrep -f qlever-server` also matches any shell whose own command
  # line happens to carry that string, which silently skipped the start once.
  curl -sG --max-time 10 "http://localhost:$PORT" --data-urlencode 'query=SELECT * { ?s ?p ?o } LIMIT 1' \
    >/dev/null 2>&1 && { echo ">>> [serve] already answering on :$PORT"; return; }
  echo ">>> [serve] starting on :$PORT"
  # `-s` because the default is 30 s and a deep query cancelled at it surfaces through
  # `run_sparql` as a 429, i.e. a planner cost reads as a rate limit — see CLAUDE.md.
  nohup qlever-server -i wikidata -p "$PORT" -m 200G -c 60G -e 20G -j 64 \
    -s "${QUERY_TIMEOUT:-300}s" > "$DIR/server.log" 2>&1 &
  sleep 12
  curl -sG --max-time 60 "http://localhost:$PORT" \
    --data-urlencode 'query=SELECT (COUNT(*) AS ?n) WHERE { ?s ?p ?o }' | head -c 300
  echo
  echo ">>> point comptail at it:  export COMPTAIL_WDQS_ENUM_URL=http://localhost:$PORT"
}

case "$STEP" in
  fetch)     do_fetch ;;
  filter)    do_filter ;;
  sitelinks) do_sitelinks ;;
  index)     do_index ;;
  serve)     do_serve ;;
  all)       do_fetch; do_filter; do_sitelinks; do_index; do_serve ;;
  *) echo "usage: bash scripts/qlever_build.sh {fetch|filter|sitelinks|index|serve|all}"; exit 1 ;;
esac
