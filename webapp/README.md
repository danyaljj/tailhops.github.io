# relation explorer

Four pages over `data/relgraph/` and `data/results/`, for finding a chain worth measuring,
building the pool it becomes, and reading what a sweep over it did. **Every new templated split
comes from here**, so the composer ends at a build button and the build leaves behind both halves a
sweep needs: `items.jsonl` and the pageview table.

```bash
conda activate comptail
export COMPTAIL_WDQS_ENUM_URL=http://localhost:7001   # your local QLever, see scripts/qlever_build.sh
python -m webapp.server              # from the repo root, then open http://127.0.0.1:8899/
python -m webapp.server --offline    # no class-label fetches; cached labels and bare QIDs
```

Over ssh, forward the port rather than binding publicly: `ssh -L 8899:127.0.0.1:8899 <host>`.

## Nothing here leaves this host

Both instruments are local, and the server enforces it rather than warning about it.

- **The graph is your QLever.** `main()` **refuses to start** when `COMPTAIL_WDQS_ENUM_URL` is not
  `localhost`/`127.0.0.1`; `--allow-remote-endpoint` is the deliberate override. Every
  measure/screen/build query goes there, so a stale env was the one way this app could reach the
  network.
- **The popularity axis is the local pvdump.** The build's pageview pass is cache-only — there is
  no live fallback anywhere in `webapp/`. A title the cache has never seen is reported, not fetched.
- Class labels come from the same local QLever; a build's aliases come from its `skos:altLabel`,
  not the Wikipedia API. No path here imports `ddgs` or `freq.aliases`.

The footer on every page says which endpoint and which pageview agent set are in play, and whether
the local cache holds anything at all under that agent — so a mismatched axis reads as a line in
the footer rather than as a build that fails on every title.

## The pages

| Path | What it answers |
|---|---|
| `/` | what should I measure next, and can I build it? |
| `/pools` | of everything already measured, which chains are big? |
| `/walks` | what paths do real entities actually have? |
| `/curves` | how does accuracy fall off with popularity, and under which mean of it? |

They are **four documents**, not four tabs. Each loads only its own script and stylesheet
(~23-43 KB against the 128 KB every visit used to cost), and only the walks page pays for the
~560 MB walk index. `/curves` is the one page carrying a vendored library — `plotly-basic`, 1.0 MB,
served from `static/js/vendor/` because a CDN tag would be the one asset this app fetched off the
host.

## Only what changes a decision

Each view shows the numbers a decision turns on and puts the rest one click away — a `▸` disclosure
on the composer and the walk panel, a `more columns` checkbox over the tables. Nothing is deleted;
it is just not on the first screen.

- **composer** — three tiles: the measured pool, the distinct answers, and whether the gates are
  clear. Under them, `the full measurement` holds heads, bridges, the two concentration shares, the
  answer entropy, the screened report and the head-class distribution.
- **continuations** — hop, pool, values, note. `more columns` restores reach, single-valued share
  and article rate.
- **pools** — chain, pool, answers, note. `more columns` restores `vs prefix`, bridges, top-5 and
  collide.
- **a walk node** — entries, distinct answers, heads, shape. The disclosure holds observations,
  fanout, coverage, walk-beyond, origins and the rest.

`est_pool` is an **ordering, not a count** — it runs 3.6x to 75x low against the pools whose real
size is known. Its value is never displayed anywhere. Every pool size on these pages is a
measurement or a blank.

## Every long job draws a bar, and the bar is a count

`measure`, `screen`, `build` and the walk index report **which named phase they are in and how many
units of that phase are done**. The phases and the counts both come from the package: `measure_chain`,
`screen_candidate` and `build_pool` each take an optional `on_phase` reporter
(`comptail.data.progress.PhaseReporter`), called as `phase(name)` to enter a step and
`phase(name, done, total, unit)` to say how far through it is, defaulting to `None` so every CLI
path is unchanged.

| Button | Gates it decides | Typical |
|---|---|---|
| **measure** | pool, heads, bridges, answers, bridge concentration, head collisions | depth-sized: 15 s at 2 hops, 503 s at 8 |
| **screen** | all of the above **plus** per-cell yield, level gap, tail depth, zero-pageview share | ~85 s warm |
| **build the pool** | nothing — it is the build itself | minutes, pool-sized |

**A measure's length is set by the chain's DEPTH, and the depth is priced off measurements already
taken rather than off a constant.** The four structural queries share one graph pattern, so the
whole job moves with the chain: the medians in `measured*.csv` run **15.0 s at 2 hops, 4.9 s at 3,
18.5 s at 4 and 502.9 s at 8**, against a flat table that said 35 s for all of them — so the bar on
a deep chain used to reach 75% in the first minute of an eight-minute job and quote 35 s left.
`measure.seconds_by_hops` folds the loaded measurement set to `(median seconds, entries)` per chain
length — a tenth of a second over 331k rows, cached against the size of the set — and
`progress.typical_seconds` reads it: **the chain's own last full run** where it has one, else
**its own depth's median**, else the nearest measured depth (the deeper of two equally near, since
cost grows with depth) shrunk towards the constants by how few entries stand behind it
(`_DEPTH_PRIOR_N`). A partial or errored row is never counted — neither ran the four queries the
button runs. `phases_for("structure", seconds=…)` then scales all four phases together, leaving
their relative cost as measured.

**The constants are a prior for what has not started yet, and nothing else.** A phase already run
is timed, a phase in flight extrapolates from its own counted rate, and the pace of what has
finished (shrunk towards the constants by `_PACE_PRIOR_S` of typical time, capped at half this
job's own plan so a job whose whole plan is seconds long can still report itself running slow)
reprices what is still ahead — so a job on a cold endpoint stops quoting warm-endpoint numbers, and
the ETA drops the word "typical" the moment anything has been timed or counted. An opaque phase
that has overrun its prior knows only that it is *not finished*, so it reads as `_OVERRUN_SHARE`
done and its ETA keeps growing, rather than pinning the bar just short of done. The bar is floored
at its own high-water mark, since re-pricing the remaining work must never walk it backwards.

**What each phase counts.** A build's enumeration is head batches on the staged path (deep chains
resolve the head population first, so the loop knows its own length) and **rows** on the shallow
one, counted off the response as it streams — `run_sparql` takes an `on_rows` callback and a
`row_key`, and only then does it stream at all. One query cannot say how many rows are coming, so
the denominator is the row count **this chain's own measurement already recorded**, passed in as
`Job.expected`; a count that overruns it holds at the total, and a chain nobody has measured simply
falls back to the constants. Everything after enumeration counts what it iterates: title and alias
batches, rows through each construction screen, titles probed against the pageview cache, and rows
written into the freq table.

The one interval still dark is an endpoint planning a query before the first byte arrives — there
is nothing to count until QLever answers. One job runs at a time on a worker thread, because QLever
is a shared endpoint and a heavy scan has been seen to 502 the queries behind it.

## Building the pool the composer is looking at

The build button is the only one here that **writes a split**. It runs `chains.build_pool` — the
same enumeration and the same five construction screens `python -m comptail.data.chains --spec
<key>` runs — freezes the items at `data/{n}-hop/{pool}/items.jsonl`, and then builds the pageview
table beside them, so one click leaves the whole pipeline a reasoning sweep needs.

**Which spec gets built is decided, never guessed.** A chain registered in `CHAIN_SPECS` builds its
*reviewed* spec; one that is several pools (`P61>P69>P571`) refuses until the request names one.

**Five things block a build, and three can be waived**, reported as a list with the waiver each
needs:

| Blocker | Waived by | Why |
|---|---|---|
| `rejected` | the confirm dialog, unless fatal | the property table's prior refuses the chain |
| `single_hop` | — | one hop composes nothing |
| `slug_taken` | — | the slug already names a different chain |
| `provisional` | the confirm dialog | the templates are GENERATED |
| `exists` | the confirm dialog | a frozen pool is already at that path |

The provisional waiver is why the build tab prints the composed question and every single-hop
control **above** the button: reading that wording is the review CLAUDE.md requires.

`rejected` is waivable because every reason behind it except one is a *prior* read off the property
table — `low_diversity`, `multi_valued`, `thin_property`, `not_measured`, `same_property`,
`inverse_pair`, `no_composition`, `unaskable:*` — and the estimate carrying it runs 3.6x–75x low in
general and ~2,000x low on human-to-human chains. `relgraph.FATAL_REJECTS` holds the exception:
`nonentity_middle`, where a literal sits mid-chain and has no outgoing edge, so the enumeration is
empty by construction and no flag waives it. For the same reason **measure and screen no longer key
on the reject at all** — measuring is the only thing that overrules a prior, so it is exactly what
those buttons are for on a chain the estimate refuses.

There is deliberately **no limit box**. A bare SPARQL `LIMIT` samples the head of the Zipf curve,
because Wikidata assigns QIDs in fame order.

### When the popularity pass has no number for a title

The pageview cache is a fixed window (`202201-202412`), so a title created after it closed was
never in the dump. The build **counts every such title up front** and reports `N of M`, rather than
dying on the first name — on `invention_inventor_school_year` that is 4 of 1,940.

The items are written either way; only the table is withheld. Two ways on, both stated in the build
tab and both local:

- point the axis at an agent set the dump holds (`COMPTAIL_PAGEVIEWS_AGENT`, and the footer names
  which ones exist, plus the fallback chain), then `python -m comptail.freq.pvtable --split <key>`;
- **rebuild counting them as zero.** The dump is complete over its window, so a title missing from
  it had no traffic in that window — which CLAUDE.md already reads as a real measurement rather
  than a gap. It stays opt-in and the count is carried in the result, because a zero nobody asked
  for would be an axis quietly built on missing data. Read those items as their own stratum
  (`pv_node0 == 0`), never as ordinary tail.

## The composer

- **Composes a chain live.** Pick a head, see every property that composes onto it ranked by
  projected pool, click to extend. The URL hash *is* the chain (`/#P57>P19`), so a candidate is a
  link.
- **Runs the scan backwards.** "← lead in" ranks the relations that reach *into* the current chain,
  which is how a bridge you care about finds its heads.
- **Goes to eight hops**, where `skeletons.csv.gz` stops at three. Nothing here is precomputed.
- **Offers only the askable half of the graph**, counting what it set aside ("105 unaskable
  hidden"). The ranked scan never offers one at all — `show rejected` is for chains a *structural*
  gate refused, not for questions nobody can ask.
- **The relation list is paged at 200 and driven by its search box.** The whole list is ~460 KB and
  the point of the panel is to find one relation, not to read 1,741; `show all N` is one click.
  (This reverses an earlier "unpaginated is the point" decision, which cost every page load
  ~460 KB it almost never used.)
- **Generates the provisional `ChainSpec`** with a copy button — the screener's input, ready to
  paste into `screen._UNBUILT`. Same PROVISIONAL rule: screen on it, never build unreviewed.

## The biggest pools (`/pools`)

Reads `data/relgraph/measured*.csv` and nothing else — no estimate appears on the page — and is the
only view that ranks across the whole batch rather than around one chain. One board per chain
length, longest first; a frontier strip reading the other way, shortest first, since it is a decay
with depth. `reload` re-reads every part file in place, which is how you watch a running batch job
fill in.

`vs prefix` (under `more columns`) is over 100% more often than you would expect, and that is a
real reading: the last hop can merge several intermediates onto one answer, so *more* heads survive
the unambiguous-gold rule. Those rows are marked.

## The mined walks (`/walks`)

Reads `data/relgraph/metapath_edges*.csv` — the output of `python -m comptail.data.metapath walk` —
and draws it as a **prefix tree per head class**, rooted at whichever relation you pick.

- **The index is built on first visit**, streaming eight part files into the tree (~30-50 s, ~560
  MB), with a progress bar over the part files. The other two pages never pay it.
- **The tree reads both ways**: the columns LEFT of the root are the hops that arrive at it, so the
  longest chain is a backtrack rather than a guess at where one starts.
- **The beam is the difference between a readable tree and 57 branches at the mean.** Each node
  draws its top few children and the rest is **counted, never dropped**: the node says `+N` and the
  header says how many the beam trimmed.
- **A path the gates drop is drawn dashed when a kept path runs through it**, since 78 kept paths
  have a parent the gates refuse.
- **`every mined walk` ranks the whole set under the root**, 50 rows at a time, longest chain
  first — which is what the beam never shows you.
- **"How many entries are in this walk?" is answered three ways and they are never merged.**
  *Observed* heads, *projected* (rendered muted and italic with `~` or `≥`, because it is an
  estimate biased ~2x low), *measured* (the exact pool, which only 4.1% of gated mined paths have).

**There are no per-level "drawn" boards.** They regrouped the very rows the tree above and the
board below already show — one table per depth, hundreds of rows of duplication that buried the
board that ranks the whole mined set. The lead-in board stays, since it is the only place those
paths appear at all.

## The accuracy curves (`/curves`)

Accuracy against popularity for one swept pool, one line per effort rung, with a slider on **which
mean of the path's node pageviews the x-axis is**.

`pv_geomean` — the study's rareness axis — is the arithmetic mean of the chain's node pageviews
taken in log10 space. That is one member of the generalized mean

    M_p(v) = ( (1/N) * sum vi**p ) ** (1/p)          M_0 = the geometric mean

and the family's limits are axes this repo already has: **p -> -inf is `min_path_freq`**, **p = 0
is `pv_geomean`**, p = 1 is the arithmetic mean, p -> +inf is the max. So the slider sweeps
continuously between three columns the pipeline treats as three separate numbers, and its two
detents are the min and the max exactly rather than approximately. The `rho vs pv_geomean` tile
says how far the current p has reordered the pool; at p = 0 it is 1.000 by construction.

- **At p = 0 this page IS `plots.py acc-vs-geomean`.** Same `decade_bins` edges taken once over the
  whole pool, same Wilson bounds, same rocket/mako ramp per condition — because the join, the
  binning and the palette are the package's, in `analysis/curves.py`, `analysis/stats.py` and
  `analysis/palette.py`. Nothing statistical is computed in JavaScript.
- **The join lives in `analysis/`, never here.** `freq/` and `eval/` may only meet there, so the
  page asks `analysis.curves` for a curve and renders what comes back. `webapp/engine.py`
  re-exports it the way it re-exports `measure_chain`.
- **The y-axis is a selector**: the composed question (`correct_full`), any one hop's own control
  (`correct_hops[k-1]`), or a truncation depth (`correct_prefixes[d-2]`) — the depth ladder
  re-sliced, by the same map `eval/depth.py::slice_result` uses and pinned to it by a test.
- **The condition select offers `both`**, which puts the two ladders on one axis — hue carrying the
  condition (rocket for closed-book, mako for open-book) and the marker shape repeating it, over
  one set of bin edges so every curve is comparable point for point. That is
  `plots.py acc-vs-geomean-conditions`, and it is offered only where the pool has been swept twice.
- **Zero-pageview nodes are their own stratum, and the selector says so.** About 5% of heads have
  no pageviews because their article postdates the `202201-202412` window; each is floored at 1
  before the log (which is also what makes a negative p safe), and `keep / drop / only` reads them
  as the separate closed-book-vs-search contrast they are rather than as ordinary tail.
- A bin holding fewer than 10 items is dropped rather than drawn as a full-height interval; the
  disclosure holds the per-bin counts and what each rung dropped.
- Only pools with **both** a sweep and a pageview table are offered. The joined frame is cached per
  (split, model, condition), so the first pick costs about a second and every slider step after
  it is a ~5 KB response.

## Layout

| Path | What it is |
|---|---|
| `server.py` | stdlib `ThreadingHTTPServer`, JSON under `/api/`, four pages out of `static/` |
| `engine.py` | the load, the estimate generalized to any chain length, the ranked scans |
| `progress.py` | the phase tables, and the arithmetic turning a job's counted units into a bar |
| `static/{index,pools,walks,curves}.html` | one document per page |
| `static/js/core.js` | the fetch, the DOM helper, the formatters, the one progress bar |
| `static/js/{compose,pools,walks,curves}.js` | one module per page, ES modules, no build step |
| `static/js/vendor/` | `plotly-basic`, the only third-party file here, read by `/curves` alone |

`engine.estimate_chain` is `relgraph.build_skeletons`' arithmetic generalized off its 2-hop/3-hop
special cases; `tests/test_webapp_engine.py` pins the two together against a synthetic graph, so
the app cannot drift from the file it replaces.

**The parallel/branch composer is not in the UI.** `GraphSpec`, `pargraph`, `parmeasure` and their
engine functions are untouched and still reachable from the CLI — the shape board, the combinator
picker and the combination measurement were simply the largest source of clutter on the page a
split gets built from.
