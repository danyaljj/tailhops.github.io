# relation explorer

An interactive front end over `data/relgraph/`, for finding chain skeletons worth screening.

`skeletons.csv.gz` is 8.19M rows and 134 MB, and `relgraph top` only ever prints its head. But the
skeleton file is *derived* — every number in it is a product of per-property terms that live in
three small csvs. This app loads those instead (~4.4 MB, ~0.5 s) and recomputes the estimate for
whatever chain you ask about, so you can compose candidates rather than look them up.

```bash
conda activate comptail
export COMPTAIL_WDQS_ENUM_URL=http://localhost:7001   # your local QLever, see scripts/qlever_build.sh
python -m webapp.server              # from the repo root, then open http://127.0.0.1:8000/
python -m webapp.server --offline    # no class-label fetches; cached labels and bare QIDs
```

Without that export every measure/screen/build query falls back to `qlever.dev`'s public instance —
`config.WDQS_ENUM_URL`'s default — which is slower, rate-limited, and defeats the point of hosting
the graph locally. `python -m webapp.server` prints the endpoint it resolved on startup and warns
if it is not `localhost`/`127.0.0.1`.

Over ssh, forward the port rather than binding publicly: `ssh -L 8000:127.0.0.1:8000 <host>`.

## What it does that the file cannot

- **Composes a chain live.** Pick a head, see every property that composes onto it ranked by
  projected pool, click to extend. The URL hash *is* the chain (`#P57>P19`), so a candidate is a
  link.
- **Runs the scan backwards.** "← lead in" ranks the relations that reach *into* the current chain,
  which is how a bridge you care about finds its heads. `P19` this way puts `P175 performer`,
  `P57 director` and `P50 author` at the top — the pools already screened.
- **Goes to four hops.** `skeletons.csv.gz` stops at three, and extends only pairs above
  `MIN_EST_POOL_FOR_EXTENSION` bounded by `--extend-top`. Nothing here is precomputed, so the limit
  is `engine.MAX_HOPS`.
- **Offers only the askable half of the graph.** Wikimedia categories, lists and templates,
  Wikidata's own plumbing, name relations and ontology outnumber the real questions in every list
  the app draws — `categor` alone matches 50 properties of which 40 are Wikipedia categories, and
  two of the 2-hop board's top three rows were category chains. Both lists therefore default to
  the askable ones and *count* what they set aside ("40 unaskable hidden"), the checkbox brings
  them back struck through, and the ranked scan never offers one at all — not even under **show
  rejected**, which is for chains a structural gate refused rather than for questions nobody can
  ask.
- **Shows the rejects with their reason,** the same `reject_hop` labels the file carries, so you can
  see *why* an obvious-looking pair is not there.
- **Lists every property, unpaginated** — the 1,741 that can carry a hop *and* can be asked
  about in English, with one toggle for the other ~12,000 whose datatype can never be one and a
  second for the 105 `relgraph.UNASKABLE` rules out.
- **Generates the provisional `ChainSpec`** for the current chain, with a copy button — the
  screener's input, ready to paste into `screen._UNBUILT`. It is `relgraph.spec_from_skeleton`, so
  the same PROVISIONAL rule applies: screen on it, never build a pool on it unreviewed.
- **Shows the head's `P31` class distribution,** which is the first thing to check when a head class
  looks heterogeneous — one skeleton can be several pools (`wd_asteroid_school` and
  `wd_invention_school` are one row in the file).
- **Overlays what has already been measured.** Any chain in `CHAIN_SPECS` or `screen_report.csv` is
  tagged in the ranked table with its realised pool and per-cell count.
- **Ranks every finished measurement, longest chains first** — the "biggest pools" page, below.
- **Draws the mined walks as a tree** — the "mined walks" page, below, which is the only view whose
  numbers are observations of real instances rather than an estimate or a `COUNT`.
- **Builds the pool it is looking at,** running the package's own `chains.build_pool` and freezing
  the items at `data/{n}-hop/{pool}/items.jsonl` — the one button here that writes a dataset, and
  the one that names every reason it will not, below.
- **Branches a chain into a parallel question,** where the legs restrict each other's options and
  the question they would ask is generated — the shape board, below.

## Branching: parallel questions in the same composer

**A leg is one path from a head to the rendezvous, and a parallel question is several of them
answered at once.** `+ add leg` turns the current chain into leg 1 and adds leg 2 as a copy of it
(the homogeneous case, in one click). A single-leg session is the linear composer exactly as it
was, and the hash grammar extends rather than changes: `#P19>P571` is the chain it always was,
`#P19>P571|P131>P571@cmp` is two legs and a combinator, and `@cmp.max` says which end of the
comparison wins.

Once it branches, the **shape board** replaces the single chain bar, and each leg's row *is* that
leg's editor — the same node chips, the same ✕ per hop. There is no second copy of the focused leg
below it, which is what the earlier layout got wrong: a read-only leg strip over a separate chain
bar showed one leg twice in two different shapes. Clicking a row selects it, and everything that
acts on one chain then says which leg it means — the ranked table's title ("continuations for leg
2 of 3"), the verdict, and the measure/screen buttons. Each row carries what decides whether the
leg can meet the others: its terminal's datatype, its measured pool, `answer` when a join leaves
it free, and its own reject reason.

**The legs constrain each other, which is the whole point of branching in one composer.** The
ranked table is scanned with the *other* legs and the combinator attached, and every row says
whether it **completes** the question or only grows towards one. Extending a second leg beside a
`Time`-terminal leg under `compare` puts date of birth, date of death, inception and start time at
the top — the hops that finish it — with every entity-terminal hop below them, marked *needs
another hop*.

**A half-built leg is unfinished, not wrong, and that distinction is load-bearing.** Every
parallel gate judges a leg's *terminal*, and an entity terminal can still be extended into one the
combinator accepts — so a bare `P50` under `intersect` reads `degenerate_single_valued` while
being a perfectly good first hop. Only a **dead end** is dropped: a leg whose terminal is a
literal (a chain ends there) or which has hit `MAX_HOPS` can never change its verdict. Everything
else is offered in the caution colour with its reason on hover, and the leg row says *keep
extending* rather than showing a red reject. Tick **show rejected** to see the dead ends too.

**One linear gate is waived, because it is the combinator's requirement.** `relgraph.reject_hop`
drops every property with `single_frac < 0.5`, which is exactly what an intersection's rendezvous
has to be — so without a carve-out *no* hop could ever finish an intersect leg, and the composer
would loop forever on `degenerate_single_valued`. A multi-valued hop is therefore offered as an
intersect leg's **last** hop (56 of them extend `P50`, against 159 that only grow towards one),
tagged `multi_valued, which intersect needs` rather than coloured as a reject. Mid-chain the same
property is a defect again — it breaks the unambiguous-gold rule — so the waiver never applies
anywhere but the terminal. This is the same carve-out `pargraph.intersect_leg_pools` makes, which
is why a **one-hop** intersect leg's pool column is a bare property subject count rather than a
four-query measurement.

**A leg's pool column names its own provenance, and it is the button that fills itself in.** The
number comes from a real `measured.csv` chain measurement where anyone has paid for one, and
otherwise from the property subject count an intersection's one-hop legs can fall back on — the
measurement wins when both exist, and the column says which it got. Before, an intersect leg had
*only* the property source, so every leg of two hops or more read "—" with no way to earn a number
at all. An empty cell is now a `measure` button that runs that leg's own four queries and fills
itself in, so the gap is one click from closing.

The `meets by` picker offers the three combinators, greying any the legs cannot make and saying
why on hover — `uncomparable_terminal` when a comparison's legs do not end in a literal,
`degenerate_single_valued` when an intersection's leg has one target and so answers on its own,
`nonentity_rendezvous`, `no_rendezvous`, `free_leg_not_unique`, `thin_leg`. Every one of those is
also spelled out in English on the shape board and on hover. Note the picker's reasons are
**structural only** — an unmeasured leg is a gap in the pool column, not a reason a combinator is
unavailable, since nothing is measured while a candidate is being composed.

The tiles switch to the combination's own numbers: projected items, the thinnest leg, the **edge
count including the combination itself**, the guessing floor (`1/k` — a comparison's `none` rung
scores that knowing nothing), the tie rate, and for an intersection the class overlap. A shape
whose legs are not all measured has nothing to project from, and it says so — "—", with *no
projection until every leg has a pool* — rather than rendering a 0 nobody counted.

### Measuring the combination itself

**The combination is an edge of its own, so it is measured on its own.** No arithmetic over the
legs produces its number: an intersection's and a join's item counts are a second moment over the
rendezvous, and a comparison's real tie rate is a property of how its terminal values *cluster*,
which the uniform model underestimates by ~4.2x. The button under the shape board runs
`comptail.data.parmeasure` for the whole shape and files the row in
`data/relgraph/parallel_measured*.csv`, the same artifact the CLI writes — so an app measurement
and a batch measurement are one file, exactly as `measure for real` is for a chain. It queues as
its own job beside the leg jobs, and it is resumable in the same sense: an endpoint failure is a
recorded row, not a lost run.

Once counted, the tiles read the measurement rather than the estimate:

- **measured items** — the head tuples pinning exactly one gold, i.e. the pool a build could ship.
- **answer axis** — the nodes every leg actually reaches. This is *not* the pool and must never be
  read as one: `P161|P161` meets at 68,356 nodes while posing 25.3M head pairs. The viability floor
  gates this number, because a shape posing millions of questions off a handful of answers is a
  guessing floor rather than a design.
- **head tuples**, with the share of them that pin a unique gold.
- **tie rate**, marked `measured` once counted and otherwise labelled as predicted from a uniform
  model — a comparison's tuples with no unique extremum, counted exactly over the leg value
  histograms with the same `year_from_literal` the build reduces a literal terminal with.
- **unparseable** — heads whose terminal will not read as a comparable value, which a build drops.

The **class overlap tile disappears** once the rendezvous is counted. The dot product was only ever
an ordering — a first moment assuming independence where the truth is a second moment dominated by
hub nodes — so a real count retires it rather than sitting beside it.

Two readings to keep straight. `leg_source` says whether the thinnest-leg number is a real
four-query measurement or a bare property subject count — an intersection's legs *cannot* come
from `measured.csv`, since the linear pipeline rejects every multi-valued property before
measuring it. And the class overlap is a ranking signal only: an intersection's real size is a
second moment dominated by hub rendezvous nodes, which is why the top candidates are all `P2860`
cites work. See CLAUDE.md's "Conventions & gotchas" for both.

### The question a branch would ask

The template tab generates the parallel candidate's surfaces the same way it generates a chain's,
so a branch is readable before anything is built. It shows the **composed question**, then every
question a built item would carry under the exact labels `graphs.graph_hop_specs` gives them:
one single-hop control per edge grouped by leg (`a`, `b`, `c`…, leg-major), the **combination as
an edge of its own** (last), and one **leg control** per leg (`p1`…`pk`) which is that leg's own
pool question verbatim. The pasteable `GraphSpec` follows, with each leg naming the linear pool it
must be built as.

Everything there is PROVISIONAL in the same sense a generated `ChainSpec` is — screen on it, never
build a pool on it unreviewed — and the generated question is passed through `GraphSpec`'s own
guards, so a question that named a leg's value or a join's free head would be reported rather than
shown. **An intersection gets no generated combination control, and that is a property of the
model rather than a gap here**: its legs bind the same node, so naming a leg's value in the
control states the answer. That one control has to be written by hand against the leg's value
*set*, which `GraphSpec` does not model — the tab says so, and the source carries it as a TODO.

## The biggest pools (`#top`)

The composer answers "what should I measure next?". The second page answers the question the
composer cannot: **of everything already measured, which chains are big, and how big do they stay as
they get longer?** It reads `data/relgraph/measured*.csv` — nothing else, no estimate anywhere on
the page — and is the only view that ranks across the whole batch rather than around one chain.

- One **board per chain length, longest first**, each ranked by its real pool. The header carries
  what the board's head cannot: how many chains that length has measured, how many clear both
  structural gates, the median, and how many rows are endpoint failures rather than measurements.
- The **depth frontier** strip reads the other way round, shortest first, since it is a decay with
  depth: 1.1M at 2 hops, 677K at 3, 544K at 4, 5,253 at 5, 916 at 6 (2026-08-15). The 5- and 6-hop
  numbers are one and two chains, not a population.
- **`vs prefix`** is the row's pool over the same chain one hop shorter, which is the cost of the
  extra hop as a number. It is **over 100%** more often than you would expect, and that is a real
  reading rather than a bug: the last hop can merge several intermediates onto one answer, so more
  heads survive the unambiguous-gold rule — `P19>P6>P106>P2283` measures 544K against its own
  prefix's 253K, and its 57 distinct answers say why. Those rows are marked.
- Filters: a relation (by label or PID, matched against any hop), one length, a pool floor,
  **include chains crossing an unaskable relation** (off by default — it is 181,453 of the 331,236
  measured rows, counted in the header rather than silently dropped), and
  **only chains clearing the structural gates** — bridge concentration and head collisions, the two
  `Measurement.flags` decides. A fat pool that a handful of bridges dominate is the
  `asteroid_discoverer_school_year` failure, so it is worth turning that on before reading anything off the
  boards.
- **`reload`** re-reads every part file in place. A sharded batch job appends while this process
  runs, so it is the only way to watch it fill in without restarting the server (~1 s for 70K rows).

Clicking any row or card loads that chain in the composer, which is where its template, head
classes and popularity pass live.

## The mined walks (`#walks`)

The composer proposes a chain from the schema and asks what is left of it; the walks page shows the
paths **real entities actually have**. It reads `data/relgraph/metapath_edges*.csv` — the output of
`python -m comptail.data.metapath walk` — and draws it as what the mining actually built: a
**prefix tree per head class**, rooted at whichever relation you pick, one column per hop.

- **The root picker is every relation a mined walk starts at**, ranked by how much walk hangs off
  it rather than by anything the relation itself counted. `#walks` alone is the forest — every
  root at once; `#walks:P50>P19` is the tree under one path, so a walk is a link the same way a
  chain is.
- **A node is one observed path and its face carries whatever the ranking reads** — distinct
  answers by default, or heads, observations, coverage, fanout, or how many mined paths run
  *beyond* it. Click a node for its full counts, double-click (or `+N`, or **walk from here**) to
  re-root on it, and **open in composer** to hand the path to the estimate side of the app.
- **The tree reads both ways: the columns LEFT of the root are the hops that arrive at it.** A
  publisher hop reads back to the literary work, the video game and the scientific journal that have
  one, so the longest chain is a backtrack rather than a guess at where one starts. A lead-in is a
  real mined path one hop longer whose tail is the root — the same index read by suffix — drawn by
  the hop it *prepends*, though its counts are the whole path's, which the side panel says. It gets
  the root's own beam, gates and node cap, it has a board of its own below the tree, and walking
  from one makes that whole path the root. **Lead-in select** sets how many levels; the `+N` on a
  node's left is how many more hops lead there than the beam had room for. Coverage thins with
  depth, since only the prefixes the mining beam carried exist at all.
- **The side panel says what a path STARTS AT** — the head classes the walk observed it from, which
  is the other half of "where does this chain begin": `place of birth` starts at a human,
  `author` at a literary work. It is a reading of the strata, so restricting to one class narrows it
  to that class.
- **The beam is the whole difference between a readable tree and 57 branches at the mean.** Each
  node draws its top few children and the rest is **counted, never dropped**: the node says `+N`,
  the level card says how many of the mined children were drawn, and the header says how many the
  beam trimmed in total. A hard 400-node cap sits above the beam, since a wide level reaches it
  long before a deep one does.
- **A path the mining gates drop is drawn dashed when a kept path runs through it.** 78 of the
  gated paths have a parent the gates refuse, so a tree that hid the parent would strand the
  child; the node says so on hover and the board tags it `gated out`. The gates themselves —
  support ≥ 100, fanout ≤ 4, answers/head ≥ 0.1 — are `metapath.Gates`, the same three a `count`
  applies, and the checkbox turns them off.
- **Folding the head classes sums heads and takes the LARGEST answer count.** The walk is
  stratified by `P31`, so one path has a row per class; two strata's answer sets are not disjoint,
  so adding them would invent distinct answers that nobody observed. The class picker reads one
  stratum instead, and the side panel always says which reading you are looking at.
- **"How many entries are in this walk?" is answered three ways, and they are never merged.**
  *Observed* — `heads` of the heads that could have shown the path, which is a count over the
  sample. *Projected* — each stratum's observed rate scaled by that class' enwiki extent
  (`python -m comptail.data.metapath extents`, 98 classes in 6 s), rendered muted and italic with a
  `~`, because it is an estimate: Spearman 0.83 / 0.79 / 0.63 against the measured head count at
  2 / 3 / 4 hops over 9,813 chains, biased about 2x low. *Measured* — the exact pool, which only
  **4.1% of gated mined paths (1,655 of 40,097) have**, all of them at 4 hops or fewer; the other
  21,394 gated paths at 5-8 hops have no measurement at all, which is why the projection is worth
  rendering. **count it for real** runs the same four structural queries the composer's *measure for
  real* does and writes the same `measured*.csv` row, so an estimate can always be replaced by a
  count — past 6 hops with the warning that 8+ enwiki joins usually time out.
- **The projection is a FLOOR past two hops, and the node says so with a `≥`.** Under
  `metapath.FREE_HOPS` every class walks every path; past it a class only walks the prefixes its own
  beam carried, so `P50>P19>P17` was walked by 6 of the 73 classes at that depth and only those 6
  contribute. That is also why **coverage divides by the heads that could have shown the path** —
  the draw of the classes that walked its *parent* — rather than by every head walked at that depth.
- **What this repo already knows about a path is drawn on it.** A node whose chain is in
  `measured*.csv` gets a green outline and its real pool; a built pool's key is tagged. That is the
  join between the two halves of candidate discovery — mining says the path exists on instances,
  the measurement says how big it is.
- **The tree takes the viewport and zooms.** The graph box is 88vh and scrolls inside itself, and
  `− 100% + reset` scales the drawn size while the layout keeps its own coordinates; the level is
  remembered per browser. The root picker — 120 pills — starts **folded away**, since it pushed the
  tree off the first screen; unfold it once and it stays unfolded.
- The boards below are, in order: **what leads here**, **every mined walk** (the whole set, paged),
  then the drawn levels as a table, one per depth — answers, heads, observations, fanout, coverage,
  and the mined paths beyond each node. The drawn boards sit last on purpose: they are the beam's
  corner of the board above them.
- **`every mined walk` ranks the whole set under the root, which is what the beam never shows
  you.** The tree draws a few hundred nodes of the 497,473 mined paths; this board ranks every
  one of them below the current root — the forest's board is the entire mined set — **50 rows at a
  time**, longest chain first. Its sort is its own (most/fewest hops, answers, projection, the
  measured pool, heads, observations, coverage, fanout, walk beyond), it takes a length filter that
  says how many paths each length holds, and a row the tree happens to draw is tagged `in the tree`
  so the board says where the beam stopped rather than repeating it. Clicking a row reads it in the
  side panel like a node; double-clicking walks from it. The head-class picker, the search box and
  the gates checkbox apply here too, and the plumbing relations it sets aside are counted in the
  header rather than dropped.

The index is built once on a background thread at startup — 322,889 aggregated paths over 96 head
classes, ~27 s and ~560 MB — and every request reads that same tree; opening the page before it is
ready simply waits. It streams the part files (`metapath.iter_all_edges`) rather than materializing
1.55M rows, since `aggregate` only ever folds them.

## The estimate ranks; the query confirms

`est_pool` is an **ordering, not a count** — it runs 3.6x to 75x low against the pools whose real
size is known, because the sitelink correction assumes independence (see CLAUDE.md, the relgraph
calibration bullet). It is kept because **nothing else can rank**: a scan prices ~1,800 candidate
hops per keystroke, and at ~8 s a query that would be four hours of QLever and a 429. Its ranking is
good even where its magnitude is not (ρ = 0.900 against the screener on the known candidates).

So the estimate orders the rows and **its value is never displayed** — not in a tile, not in the
table, not in a bar. Every pool size on the page is a measurement or a blank. **"measure for real"**
runs the screener's four structural queries against QLever for one chain — 10-35 s, no pageviews —
and each ranked row carries its own `measure` button, so you can queue the handful worth the query
and watch them fill in. Results are cached in `data/relgraph/measured.csv`, so a chain is paid for
once and every later ranking that contains it shows the real number.

**The default sort is the measured pool, not the estimate**, because
`python -m comptail.data.measure` (queued as `scripts/run_measure_pools.slurm`) fills that file for
the whole cross product rather than one chain at a time. Measured chains sort by their real pool,
descending; anything nobody has measured yet falls to the back, ordered among itself by `est_pool`
so the ranking is still useful in a region the batch has not reached. The batch run's shards write
`data/relgraph/measured.part-<i>.csv` and the app reads every part file, so a running job's rows
appear on the next server start with no merge step. The popularity pass stays a per-chain button —
at ~8 minutes cold against ~15 seconds, it is the one that cannot be run over 19,277 skeletons.

The tiles on an unmeasured chain are all exact whole-graph counts (head usage, single-valued share,
article rate, distinct values) except **weakest reach**, which is labelled as the estimate it is.

What a measurement covers, and what it does not:

| Button | Gates it decides | Cost (measured) |
|---|---|---|
| **measure for real** | pool, heads, bridges, answers, bridge concentration, head collisions | 10-35 s |
| **screen for per-cell** | all of the above **plus** per-cell yield, level gap, tail depth, zero-pageview share | ~8 min cold, ~85 s warm |
| **build the pool** | nothing — it is the build itself, writing `data/{n}-hop/{pool}/items.jsonl` | minutes, pool-sized |

The popularity pass is `screen.screen_or_error` — the CLI's own per-candidate work — and it appends
its `CandidateReport` to `data/screen_report.csv` through `screen.append_report`, so a row written
from the app is indistinguishable from a command-line one and shows up in the "screened" tab on the
next read. `sample_n` is pinned at the CLI default of 400 so every row in that report stays
comparable.

Where the ~8 minutes goes, measured on `P162>P19` (2-hop, 118K chain rows):

| Phase | Cold | Warm |
|---|---|---|
| `sample_titles` — 8 deep-`OFFSET` QLever queries for 400 chains | 66 s | 66 s |
| `pageview_frame` — 942 distinct titles at ~2.3 titles/s | 402 s | 0 s |
| the gates themselves (`level_gaps`, `project_per_cell`) | 0.01 s | 0.01 s |

Two things follow. The pageview half caches completely, so a re-screen is ~85 s and the shared
`data/cache/pageviews.sqlite` makes every later candidate cheaper. And the QLever draw is fixed
regardless of `sample_n`, so shrinking the sample buys less than it costs in Wilson width. Note the
~2.3 titles/s measured here is ~4x slower than the ~9.4 req/s recorded in CLAUDE.md; treat the
slower number as the planning figure until someone re-measures.

Two things the measured number is not. It is the **bare skeleton** — no head-type screen, no
qualifier, no eponymy filter — so a built pool on the same relations is smaller (`P57>P19` measures
132,926 against `wd_film_director_birthplace`'s 112,717, the difference being
`head_type_include=("Q11424",)` dropping TV episodes). And it is not a per-cell yield, which is the
gate that actually killed `wd_invention_school`; only the screener's pageview pass answers that.

One measurement runs at a time, on a worker thread. QLever is a shared endpoint and a heavy scan has
been observed to 502 the queries behind it, so the app queues rather than parallelises — and for the
same reason the batch job runs one query per array task and uses the array width as its only
concurrency knob.

## Building the pool the composer is looking at

The last button on a chain is the only one that **writes a dataset**. It runs
`chains.build_pool` — the same enumeration and the same five construction screens
`python -m comptail.data.chains --spec <key>` runs — and freezes the result at
`data/{n}-hop/{pool}/items.jsonl` through `data.paths`, so a pool built here is filed exactly where
a pool built from the CLI is. The screens' own sentences come back with it (what each one removed,
with examples), together with the alias coverage and the first five questions, in the **build** tab.

The work lives in the package rather than here, for the reason the measurement does: `main()` is now
a printer over `build_pool`, so the CLI and the app cannot drift into building two different pools
from one spec.

**Which spec gets built is decided, never guessed.** A chain registered in `CHAIN_SPECS` builds its
*reviewed* spec — templates, head screens and qualifier included — and one that is several pools
refuses to run until the request names one (`P61>P69>P571` is both
`invention_inventor_school_year` and `asteroid_discoverer_school_year`, differing only by a head
screen). Anything unregistered falls back to the composer's provisional spec.

**Five things block a build, and only two of them can be waived.** They are reported as a list with
the waiver each one needs, so the browser cannot start a build that the API would not also allow:

| Blocker | Waived by | Why |
|---|---|---|
| `rejected` | — | a structural gate refuses the chain |
| `single_hop` | — | one hop composes nothing, and a 2-token slug cannot state its own hop count |
| `slug_taken` | — | the slug already names a different chain, in either pool registry |
| `provisional` | the confirm dialog | the templates are GENERATED; a varying surface confounds the effort ladder |
| `exists` | the confirm dialog | a frozen pool is already at that path |

The provisional waiver is why the build tab prints the composed question and every single-hop
control **above** the button: reading that wording is the review CLAUDE.md requires before a pool is
built on a generated template, and the dialog says so rather than assuming it happened.

There is deliberately **no limit box**. A bare SPARQL `LIMIT` samples the head of the Zipf curve,
because Wikidata assigns QIDs in fame order — `--limit` stays a smoke-test flag on the CLI and is
not something a click should be able to do to a pool.

The build writes items and nothing else; the popularity axis is a second pass
(`python -m comptail.freq.pvtable --dataset <key>`), which the tab says under every build.

## Layout

| Path | What it is |
|---|---|
| `server.py` | stdlib `ThreadingHTTPServer`, JSON under `/api/`, static files out of `static/` |
| `engine.py` | the load, the estimate generalized to any chain length, the ranked scans |
| `comptail.data.measure` | the `Measurement` itself, shared with the batch CLI; `engine` re-exports it |
| `static/` | one page, one stylesheet, one script — no build step, no external requests |

`engine.estimate_chain` is the same arithmetic as `relgraph.build_skeletons`, generalized off the
2-hop/3-hop special cases. `tests/test_webapp_engine.py` pins the two together against a synthetic
graph, so the app cannot drift from the file it replaces.
