// The whole client: a chain of PIDs in the URL hash, every panel re-rendered from it.
"use strict";

// The two pages that are not a chain take a hash of their own; a walk may name the root it sits at.
const TOP_HASH = "top";
const WALKS_HASH = "walks";

const state = {
  page: "chain",
  // The focused leg, kept in sync with legs[focus] so every panel below reads one chain as before.
  chain: [],
  // Every leg of a parallel question; one leg is the plain linear composer.
  legs: [[]],
  focus: 0,
  combinator: "compare",
  // Which end of a comparison wins, which only changes the generated wording.
  order: "min",
  parallel: null,
  // The leaderboard's own filters, kept apart from the composer's so switching pages loses neither.
  top: { q: "", sort: "pool", limit: 25, clean: false, hops: 0, min_pool: 0, unaskable: false },
  hopOptions: null,
  // The walks page keeps its own root and filters for the same reason the leaderboard does.
  walks: { root: [], headClass: "", depth: 8, back: 2, beam: 6, sort: "answers", all: false,
           q: "", selected: "", data: null, zoom: 1,
           // The board under the tree ranks every mined path, not the drawn ones, so it pages and
           // sorts on its own rather than following the beam.
           board: { sort: "hops", hops: 0, offset: 0, data: null } },
  walkClasses: false,
  dir: "next",
  rejected: false,
  sort: "measured",
  rankQ: "",
  tab: "template",
  meta: null,
  showAllProps: false,
  // Unaskable relations are out of the way by default, since half the graph is now ruled out.
  showUnaskable: false,
  // Chains whose job is in flight, mapped to the mode running, keyed as the URL spells them.
  pending: new Map(),
  // What a build of the focused chain would write, and the registered pool it was asked about.
  build: null,
  buildSpec: "",
  detail: null,
  // Every label seen so far, so a chain node keeps its name when the search box moves on.
  labels: {},
};

function remember(rows) {
  for (const r of rows) if (r.pid) state.labels[r.pid] = r.label;
}

const $ = (id) => document.getElementById(id);

async function api(path, params) {
  const url = new URL(path, location.origin);
  for (const [k, v] of Object.entries(params || {})) {
    if (v !== "" && v !== undefined && v !== null) url.searchParams.set(k, v);
  }
  const res = await fetch(url);
  // A route this server does not have comes back as HTML, and a thrown parse leaves the panel
  // silently empty — which is indistinguishable from "nothing matched".
  try {
    return await res.json();
  } catch (err) {
    return { error: `${res.status} ${res.statusText || String(err)} from ${path}` };
  }
}

// --- formatting --------------------------------------------------------------
function compact(n) {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  const abs = Math.abs(n);
  if (abs >= 1e9) return (n / 1e9).toFixed(1) + "B";
  if (abs >= 1e6) return (n / 1e6).toFixed(1) + "M";
  if (abs >= 1e4) return Math.round(n / 1e3) + "K";
  // Zero is a count and not a fraction, so it reads "0" rather than the two decimals a rate wants.
  if (abs >= 1 || n === 0) return Math.round(n).toLocaleString();
  return n.toFixed(2);
}

const pct = (x) => (typeof x !== "number" || Number.isNaN(x)
  ? "—" : (x * 100).toFixed(x < 0.01 ? 2 : 0) + "%");

function el(tag, attrs, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const kid of kids) if (kid) node.append(kid);
  return node;
}

// A log-scaled share of the leader, since measured pools span several orders of magnitude.
function barWidth(value, top) {
  if (!(value > 0) || !(top > 0)) return 0;
  const span = Math.log10(top) - Math.log10(Math.max(top / 1e5, 1e-6));
  return Math.max(2, Math.min(100, ((Math.log10(value) - Math.log10(top) + span) / span) * 100));
}

// --- routing -----------------------------------------------------------------
function readHash() {
  let raw = decodeURIComponent(location.hash.replace(/^#/, ""));
  // A chain is a list of PIDs, so a reserved word can never collide with one.
  if (raw === WALKS_HASH || raw.startsWith(`${WALKS_HASH}:`)) {
    state.page = "walks";
    state.walks.root = raw.slice(WALKS_HASH.length + 1).split(">").map((p) => p.trim())
      .filter(Boolean);
    return;
  }
  state.page = raw === TOP_HASH ? "top" : "chain";
  if (state.page === "top") return;
  // `#A>B|C>D@cmp.max` is two legs, a combinator and its order; a bare `#A>B` is the linear chain
  // it always was.
  const at = raw.lastIndexOf("@");
  if (at > -1) {
    const [tag, order] = raw.slice(at + 1).split(".");
    state.combinator = COMBINATORS[tag] || state.combinator;
    state.order = order === "max" ? "max" : "min";
    raw = raw.slice(0, at);
  }
  state.legs = raw.split("|").map((leg) => leg.split(">").map((p) => p.trim()).filter(Boolean));
  if (!state.legs.length) state.legs = [[]];
  state.focus = Math.min(state.focus, state.legs.length - 1);
  state.chain = state.legs[state.focus];
}

// The short tag each combinator takes in the hash, so a shared URL stays readable.
const COMBO_TAG = { compare: "cmp", intersect: "isect", join: "join" };
const COMBINATORS = { cmp: "compare", isect: "intersect", join: "join" };

const legsParam = () => state.legs.map((leg) => leg.join(">")).join("|");

// The order rides along only where it changes anything, so a comparison's default hash is short.
const comboTag = () => COMBO_TAG[state.combinator]
  + (state.combinator === "compare" && state.order === "max" ? ".max" : "");

// The route as one string, so a hash change can be tested for having actually moved.
const route = () =>
  state.page === "top" ? TOP_HASH
  : state.page === "walks"
    ? (state.walks.root.length ? `${WALKS_HASH}:${state.walks.root.join(">")}` : WALKS_HASH)
  : state.legs.length > 1 ? `${legsParam()}@${comboTag()}`
  : relations();

const PAGES = ["chain", "top", "walks"];

function applyPage() {
  for (const name of PAGES) {
    $(`page-${name}`).hidden = state.page !== name;
    $(`sub-${name}`).hidden = state.page !== name;
  }
  for (const b of $("pages").children) b.classList.toggle("on", b.dataset.page === state.page);
}

function loadPage() {
  if (state.page === "top") loadTop();
  else if (state.page === "walks") loadWalks();
  else refresh();
}

function setPage(page) {
  state.page = page;
  location.hash = route();
  applyPage();
  loadPage();
}

function setChain(pids) {
  // A chosen registered spec names one chain, so moving to another one drops the choice.
  if (pids.join(">") !== state.chain.join(">")) state.buildSpec = "";
  state.chain = pids;
  state.legs[state.focus] = pids;
  state.page = "chain";
  applyPage();
  // The hash is the shareable state; refreshing here rather than on `hashchange` covers clearing
  // it, which fires no event.
  location.hash = route();
  refresh();
}

// --- legs ---------------------------------------------------------------------
function setLegs(legs, focus) {
  state.legs = legs.length ? legs : [[]];
  state.focus = Math.max(0, Math.min(focus ?? state.focus, state.legs.length - 1));
  state.chain = state.legs[state.focus];
  location.hash = route();
  refresh();
}

// One leg's own hops, edited in place, so a leg is never shown twice in two different shapes.
const setLeg = (i, pids) => setLegs(state.legs.map((leg, j) => (j === i ? pids : leg)), i);

// A new leg starts as a copy of the focused one, which is the homogeneous case in one click.
const addLeg = () => setLegs([...state.legs, [...state.chain]], state.legs.length);
// Focus follows the legs that remain, so dropping the leg above does not silently move the edit.
const dropLeg = (i) => setLegs(state.legs.filter((_, j) => j !== i),
  state.focus > i ? state.focus - 1 : Math.min(state.focus, state.legs.length - 2));

const relations = () => state.chain.join(">");

// --- rendering ---------------------------------------------------------------
// What each combinator does with its legs, said in the words the shape board needs.
const ANSWER_RULE = {
  compare: "every leg ends in a comparable literal; the answer is the head of the extremal leg",
  intersect: "the legs bind one shared node, and that node IS the answer",
  join: "the bound legs pin a shared value; the answer is the free leg's head",
};

// Every reject reason the parallel gates return, in the words that say what to change.
const WHY = {
  uncomparable_terminal: "a comparison orders literals, and this leg ends on an entity",
  mixed_terminal: "the legs end on different datatypes, so there is no one ordering to make",
  nonentity_rendezvous: "legs can only meet at an entity, and this one ends on a literal",
  degenerate_single_valued:
    "this leg has one value, so it answers alone and the other leg is not composed",
  no_rendezvous: "the legs' terminals share no P31 class, so there is nothing to meet at",
  free_leg_not_unique: "read backwards the free leg does not identify its head, so the answer is "
    + "not unique",
  few_distinct_values: "too few distinct terminal values, so ties would eat the pool",
  thin_leg: "the measured pool is under the leg floor",
  not_measured: "nobody has measured this leg's pool yet",
  single_leg: "a parallel question needs a second leg",
};

const why = (reason) => (WHY[reason] ? `${reason} — ${WHY[reason]}` : reason);

// A leg whose terminal is still an entity can be extended into one the combinator accepts, so its
// verdict is "not yet", not "no" — the distinction the server sends as `pending`.
const NOT_YET = "not final: this leg's terminal is still an entity, so another hop can still make "
  + "it one this combinator accepts";

// One chain as editable node chips, shared by the linear bar and every leg row.
function chainNodes(pids, remove) {
  const frag = document.createDocumentFragment();
  pids.forEach((pid, i) => {
    if (i) frag.append(el("span", { class: "arrow", text: "›" }));
    frag.append(el("span", { class: "node" },
      el("span", { text: state.labels[pid] || pid }),
      el("span", { class: "pid", text: pid }),
      el("button", {
        type: "button", title: "remove this hop", text: "✕",
        onclick: (ev) => { ev.stopPropagation(); remove(i); },
      })));
  });
  return frag;
}

// What a leg's pool number is, and the button it becomes while nobody has paid for one. Every
// number here says which of the three provenances it came from, since a bare subject count and a
// four-query measurement are not the same quantity.
const POOL_SOURCE = {
  measured: "the measured pool of this leg's own chain",
  property: "a bare property subject count — nobody has measured this leg's own chain yet",
};

function legPool(pids, leg) {
  const chain = pids.join(">");
  const job = state.pending.get(chain);
  if (job) {
    return el("span", { class: "leg-pool", text: `${clock(job.elapsed)}…`,
                        title: "querying QLever for this leg's pool" });
  }
  if (leg.pool) {
    return el("span", {
      class: `leg-pool${leg.pool_source === "measured" ? " real" : ""}`,
      title: POOL_SOURCE[leg.pool_source] || "",
      text: compact(leg.pool),
    });
  }
  // A leg with no hops has nothing to measure yet; one with hops has a gap this click closes.
  if (!pids.length) return el("span", { class: "leg-pool", text: "—" });
  return el("button", {
    class: "leg-pool unmeasured", type: "button", text: "measure",
    title: "Nobody has measured this leg yet — run the four structural queries now (10-35s).",
    onclick: (ev) => { ev.stopPropagation(); startMeasure(chain, "structure"); },
  });
}

function renderLegs() {
  const parallel = state.legs.length > 1;
  $("shape").hidden = !parallel;
  const box = $("legs");
  box.replaceChildren();
  if (!parallel) return;
  const info = (state.parallel && state.parallel.legs) || [];
  state.legs.forEach((pids, i) => {
    const leg = info[i] || {};
    const row = el("div", {
      class: `leg${i === state.focus ? " on" : ""}`,
      title: "edit this leg — the ranked table below extends whichever leg is selected",
      onclick: () => setLegs(state.legs, i),
    }, el("span", { class: "leg-badge", text: `leg ${i + 1}` }));
    const chain = el("div", { class: "leg-chain" });
    chain.append(pids.length
      ? chainNodes(pids, (j) => setLeg(i, pids.filter((_, k) => k !== j)))
      : el("span", { class: "empty-chain", text: "pick a property to start this leg →" }));
    row.append(chain);
    if (leg.free) {
      row.append(el("span", { class: "tag role", title: ANSWER_RULE.join, text: "answer" }));
    }
    if (leg.terminal) {
      row.append(el("span", {
        class: "leg-end", text: leg.terminal.datatype === "WikibaseItem" ? "entity"
          : leg.terminal.datatype.toLowerCase(),
        title: `ends on ${leg.terminal.label} (${leg.terminal.pid})`,
      }));
    }
    row.append(legPool(pids, leg));
    if (leg.reject) {
      row.append(leg.extendable
        ? el("span", { class: "tag pending", title: `${why(leg.reject)} · ${NOT_YET}`,
                       text: "keep extending" })
        : el("span", { class: "tag reject", title: why(leg.reject), text: leg.reject }));
    }
    row.append(el("button", {
      class: "leg-drop", type: "button", title: "remove this leg", text: "✕",
      onclick: (ev) => { ev.stopPropagation(); dropLeg(i); },
    }));
    box.append(row);
  });
}

// The one line that says what the legs together are, and what is wrong when they are not.
function renderShape() {
  if (state.legs.length < 2) return;
  const d = state.parallel;
  $("shape-title").textContent = `${state.legs.length}-leg parallel question`;
  $("order-wrap").hidden = state.combinator !== "compare";
  $("order").value = state.order;
  const note = $("shape-note");
  note.className = "shape-note";
  if (!d) {
    note.textContent = `${ANSWER_RULE[state.combinator]} · finish every leg to price it.`;
    return;
  }
  if (d.reject) {
    // An unfinished leg is not a broken question, so it is not coloured like one.
    const leg = (d.legs || []).findIndex((l) => l.reject && l.extendable);
    note.className = d.pending ? "shape-note" : "shape-note bad";
    note.textContent = d.pending
      ? `not a ${state.combinator} question yet · ${why(d.reject)} — keep extending`
        + (leg > -1 ? ` leg ${leg + 1}` : "")
      : `these legs cannot meet by ${state.combinator} · ${why(d.reject)}`;
    return;
  }
  const s = d.skeleton;
  note.textContent = `${ANSWER_RULE[state.combinator]} · ${s.n_edges} edges, the combination `
    + `included${s.homogeneous ? " · homogeneous, so one pool is partitioned into disjoint "
      + "tuples" : ""}`;
}

// The combination is the one edge no arithmetic over the legs can price, so it has its own button
// and its own row on disk.
const COMBINE_WHAT = {
  compare: "count the value axis these legs are ordered on, and the ties it actually produces",
  intersect: "count the nodes these legs actually meet at, and the head pairs pinning just one",
  join: "count the values these legs share, and the bound heads pinning just one free head",
};

function combinationKey() {
  return `${state.combinator}@${legsParam()}`;
}

function renderCombination() {
  const btn = $("combine");
  const note = $("shape-measured");
  note.textContent = "";
  const ready = state.legs.length > 1 && state.legs.every((l) => l.length);
  btn.hidden = !ready;
  if (!ready) return;
  const job = state.pending.get(combinationKey());
  const m = state.parallel && state.parallel.combination;
  btn.disabled = !!job;
  btn.textContent = job ? `counting the combination… ${clock(job.elapsed)}`
    : (m ? "re-measure the combination" : "measure the combination");
  btn.title = `Runs the combination's own queries against QLever — ${COMBINE_WHAT[state.combinator]}`
    + ". This is the edge the legs' own pools cannot price.";
  if (job || !m) return;
  note.textContent = m.error
    ? `the endpoint refused the combination · ${m.error}`
    : `combination measured ${m.measured_at.replace("T", " ")} in ${m.seconds.toFixed(0)}s`;
}

function renderChain() {
  const box = $("chain");
  // Once a question branches, each leg's own row is its editor and this bar would be a duplicate.
  box.hidden = state.legs.length > 1;
  box.replaceChildren();
  if (box.hidden) return;
  if (!state.chain.length) {
    box.append(el("span", { class: "empty-chain", text: "pick a property to start a chain →" }));
    return;
  }
  box.append(chainNodes(state.chain, (i) => setChain(state.chain.filter((_, j) => j !== i))));
}

function tile(label, value, foot, cls) {
  return el("div", { class: `tile${cls ? " " + cls : ""}` },
    el("div", { class: "label", text: label }),
    el("div", { class: "value", text: value }),
    foot ? el("div", { class: "foot", text: foot }) : null);
}

// Grey a combinator these legs cannot make, and say why rather than just disabling it.
function renderCombinator() {
  const sel = $("combinator");
  const compat = (state.parallel && state.parallel.compat) || {};
  for (const opt of sel.options) {
    const why = compat[opt.value];
    opt.disabled = Boolean(why);
    opt.title = why ? `unavailable: ${why}` : "";
  }
  sel.value = state.combinator;
}

// The combination's own numbers, which replace the single chain's once a second leg exists.
function renderParallelTiles(box) {
  const s = state.parallel.skeleton;
  const legs = state.parallel.legs || [];
  const m = state.parallel.combination;
  const counted = m && !m.error;
  // Without a pool on every leg there is nothing to project FROM, and a projection of 0 read as a
  // real answer is worse than saying so.
  const projectable = legs.every((l) => l.pool);

  if (!s.viable) {
    box.append(tile("items", "—", `rejected · ${s.reject}`, "hero"));
  } else if (counted) {
    box.append(tile("measured items", compact(s.est_pool),
      `counted against QLever · ${s.n_edges} edges incl. the combination`, "hero measured"));
  } else if (projectable) {
    box.append(tile("projected items", compact(s.est_pool),
      `${legs.length} legs · measure the combination to count it`, "hero"));
  } else {
    box.append(tile("projected items", "—",
      "no projection until every leg has a pool — measure them above", "hero"));
  }

  if (counted && m.rendezvous) {
    box.append(tile("answer axis", compact(m.rendezvous),
      "nodes the legs actually meet at — a pool this big is still a guessing floor without them",
      "measured"));
  }
  if (counted && m.tuples) {
    box.append(tile("head tuples", compact(m.tuples),
      `${pct(m.unique / m.tuples)} pin exactly one answer`, "measured"));
  }
  box.append(tile("thinnest leg", projectable ? compact(s.leg_pool_min) : "—",
    projectable ? (s.leg_source === "measured" ? "a measured chain pool"
      : "a bare property subject count")
      : "at least one leg is unmeasured"));
  box.append(tile("edges", String(s.n_edges), "every leg hop, plus the combination itself"));
  if (Number.isFinite(s.guessing_floor)) {
    box.append(tile("guessing floor", pct(s.guessing_floor),
      "what answering at random scores, so read accuracy against it"));
  }
  if (Number.isFinite(s.tie_rate)) {
    box.append(tile("tie rate", pct(s.tie_rate),
      counted ? `counted over ${compact(m.values)} distinct values, dropped at build`
        : "predicted from a uniform model — measure the combination to count it",
      counted ? "measured" : ""));
  }
  if (counted && Number.isFinite(m.unparsed_frac) && m.unparsed_frac > 0) {
    box.append(tile("unparseable", pct(m.unparsed_frac),
      "heads whose terminal will not read as a comparable value, dropped at build"));
  }
  // The dot product is an ordering and never a count, so a counted rendezvous retires it.
  if (!counted && Number.isFinite(s.overlap)) {
    box.append(tile("class overlap", pct(s.overlap),
      "an ordering only — a hub rendezvous breaks the independence this assumes"));
  }
}

function renderTiles(detail) {
  const box = $("tiles");
  box.replaceChildren();
  if (state.parallel && state.parallel.skeleton) return renderParallelTiles(box);
  if (!detail || !detail.skeleton) return;
  const s = detail.skeleton;
  const m = detail.measured;
  const job = state.pending.get(relations());
  // The per-cell yield is the gate the whole study sizes on, so it leads once it exists.
  const screened = (detail.known || []).find((k) => k.screened && k.sample_n);

  const pool = m && !m.error
    ? tile("measured pool", compact(m.pool),
      `${compact(m.rows)} chain rows · ${m.seconds.toFixed(0)}s of QLever`, "hero measured")
    : tile("pool", job ? `${clock(job.elapsed)}…` : "—",
      job ? `${job.mode === "screen" ? "popularity pass" : "structural queries"} running`
        : (m && m.error ? "the endpoint refused — try again" : "not measured yet"), "hero");

  box.append(pool);
  if (screened) {
    box.append(
      tile("per cell", compact(screened.per_cell),
        `${compact(screened.per_cell_lo)}-${compact(screened.per_cell_hi)} · `
        + `target ${compact(state.meta.thresholds.target_per_cell)}`,
        screened.per_cell >= state.meta.thresholds.target_per_cell ? "measured" : ""),
      tile("weakest level gap", screened.min_level_gap.toFixed(2), "log10, needs ≥ 1.00"),
      tile("path median", compact(screened.min_path_median), "pageviews on the rarest node"),
      tile("under 1k views", pct(screened.tail_frac), `${screened.sample_n} chains sampled`),
    );
  }
  if (m && !m.error) {
    box.append(
      tile("heads before gold rule", compact(m.heads),
        `${pct(m.pool / m.heads)} survive one gold`),
      tile("distinct bridges", compact(m.bridges), "hop-1 values in the pool"),
      tile("top-5 bridge share", pct(m.top5_bridge_share),
        m.flags.includes("bridge_concentration") ? "over the 15% gate" : "under the 15% gate"),
      tile("colliding head labels", pct(m.colliding_head_frac),
        m.flags.includes("head_collisions") ? "needs a qualifier" : "under the 5% gate"),
      tile("distinct answers", compact(m.answers), "what the last hop can test"),
    );
    return;
  }
  // Everything here is an exact whole-graph count except reach, which is labelled as the estimate
  // it is.
  box.append(
    tile("head usage", compact(s.head_rows), "truthy triples on hop 0"),
    tile("weakest single-valued", pct(s.single_min), "survives unambiguous gold"),
    tile("weakest article rate", pct(s.sitelink_min), "enwiki sitelink"),
    tile("thinnest value axis", compact(s.min_objects), "distinct values"),
    tile("weakest reach", pct(s.reach_min), "estimated class overlap"),
  );
}

function renderMeasureButton(detail) {
  const btn = $("measure");
  const scr = $("screen");
  const m = detail && detail.measured;
  const job = state.pending.get(relations());
  const usable = !!(detail && detail.skeleton && !detail.skeleton.reject);
  const screened = ((detail && detail.known) || []).some((k) => k.screened && k.sample_n);

  // Past one leg every button below acts on the focused leg, so each says which leg that is.
  const what = state.legs.length > 1 ? ` leg ${state.focus + 1}` : "";
  btn.hidden = scr.hidden = !usable;
  btn.disabled = scr.disabled = !!job;
  btn.textContent = job && job.mode === "structure"
    ? "querying QLever…"
    : (m && !m.error ? `re-measure${what}` : (m && m.error ? `measure${what} again`
      : `measure${what} for real`));
  btn.title = "The screener's four structural queries — 10-35s, no pageviews";
  scr.textContent = job && job.mode === "screen"
    ? `screening… ${clock(job.elapsed)}`
    : (screened ? `re-screen${what} for per-cell` : `screen${what} for per-cell (~8 min)`);
  scr.title = "The full screener pass: 400 sampled chains and their pageviews, then the per-cell "
    + "projection. Writes a row into data/screen_report.csv.";
  renderBuildButton(usable, job, what);
}

// The build is the only button here that WRITES a dataset, so it says where and refuses to guess.
function renderBuildButton(usable, job, what) {
  const btn = $("build");
  // A build needs a resolved spec, which an ambiguous chain does not have until one is named.
  const info = state.build && state.build.key ? state.build : null;
  btn.hidden = !usable;
  btn.disabled = !!job || !info;
  btn.textContent = job && job.mode === "build"
    ? `building… ${clock(job.elapsed)}`
    : (!info ? `build${what} into /data`
      : (info.pool.exists ? `rebuild${what} into ${info.pool.path}`
        : `build${what} into ${info.pool.path}`));
  btn.title = info
    ? "Enumerates every chain on QLever, runs every construction screen and freezes the pool at "
      + `${info.pool.path} — the same run as `
      + `python -m comptail.data.chains --spec ${info.key}.`
    : "This chain resolves to no single spec — see the build tab.";
}

function renderVerdict(detail) {
  const v = $("verdict");
  const s = detail && detail.skeleton;
  if (!s) { v.className = "verdict"; v.textContent = ""; return; }
  const built = (detail.known || []).filter((k) => k.built);
  // The verdict is on the focused leg's own chain, which past one leg has to say so.
  const of = state.legs.length > 1 ? `leg ${state.focus + 1}: ` : "";
  if (s.reject) {
    v.className = "verdict bad";
    v.textContent = `${of}rejected · ${s.reject}`;
  } else if (built.length) {
    v.className = "verdict ok";
    v.textContent = `${of}viable · already built as ${built.map((k) => k.key).join(", ")}`;
  } else {
    v.className = "verdict ok";
    v.textContent = `${of}viable skeleton`;
  }
}

function renderProps(data) {
  const rows = data.rows || [];
  remember(rows);
  // The unaskable ones are counted rather than silently shed, so the list never reads short.
  const hidden = data.unaskable_hidden
    ? ` · ${data.unaskable_hidden.toLocaleString()} unaskable hidden` : "";
  $("props-count").textContent = ($("prop-q").value
    ? `${rows.length.toLocaleString()} match`
    : `${rows.length.toLocaleString()} of ${data.total.toLocaleString()}`) + hidden;
  const box = $("prop-rows");
  box.replaceChildren();
  // One fragment, because the unfiltered list is ~1,850 rows and appending them singly reflows.
  const frag = document.createDocumentFragment();
  for (const r of rows) {
    const unaskable = r.flags.includes("unaskable");
    frag.append(el("div", {
      class: unaskable ? "prop muted" : "prop",
      title: unaskable
        ? "no English question can be asked about this relation, so no chain crossing it is offered"
        : "start a chain here (shift-click to append)",
      onclick: (ev) => setChain(ev.shiftKey ? [...state.chain, r.pid] : [r.pid]),
    },
      el("span", { class: "name", text: r.label }),
      el("span", { class: "pid", text: r.pid }),
      el("span", {
        class: "meta",
        text: `${compact(r.n_rows)} rows · ${compact(r.n_objects)} values · single ${pct(r.single_frac)}`
          + (r.entity_valued ? "" : ` · ${r.datatype}`)
          + (r.flags.length ? ` · ${r.flags.join(", ")}` : ""),
      })));
  }
  box.append(frag);
}

// What the ranked table is offering, which past one leg has to say which leg it extends.
function rankTitle() {
  const what = state.dir === "next" ? "continuations" : "leading relations";
  return state.legs.length > 1
    ? `${what} for leg ${state.focus + 1} of ${state.legs.length}` : what;
}

// Why the list is empty, which past one leg is usually the combinator rather than the chain.
function rankEmpty() {
  if (!state.chain.length) return "pick a property on the left to see what composes with it";
  const d = state.parallel;
  if (d && d.rendezvous && d.rendezvous !== "single_leg") {
    return `no hop can meet the other legs by ${state.combinator} · ${why(d.rendezvous)}`;
  }
  // A leg OTHER than this one being FINALLY unusable is why nothing here can stand beside it; one
  // that can still grow is not, and neither is the focused leg's own reject.
  const blocked = ((d && d.legs) || []).findIndex(
    (leg, i) => i !== state.focus && leg.reject && !leg.extendable);
  if (blocked > -1) {
    return `nothing can meet leg ${blocked + 1} by ${state.combinator} · `
      + why(d.legs[blocked].reject);
  }
  if (state.legs.length > 1) {
    return `nothing extends leg ${state.focus + 1} that ${state.combinator} can use — tick `
      + '"show rejected" to see what was filtered out, or change how the legs meet';
  }
  return "nothing composes here — a literal terminal ends a chain, and the app stops at 8 hops";
}

function renderRank(rows) {
  const body = $("rank-rows");
  body.replaceChildren();
  remember(rows);
  $("rank-title").textContent = rankTitle();
  if (!rows.length) {
    body.append(el("tr", {}, el("td", { colspan: "8", class: "muted", text: rankEmpty() })));
    return;
  }
  // The bar is scaled over the MEASURED pools only, so nothing on screen encodes a guess.
  const top = rows.reduce((m, r) => Math.max(m, r.measured || 0), 0);
  rows.forEach((r, i) => {
    const pids = state.dir === "next" ? [...state.chain, r.pid] : [r.pid, ...state.chain];
    const notes = el("td", { class: "c-note" });
    if (r.reject) {
      // A linear reject the combinator ASKED for is not a reject here, so it is not coloured one.
      notes.append(r.waived
        ? el("span", {
          class: "tag role", text: `${r.reject}, which ${state.combinator} needs`,
          title: "the linear pipeline drops every multi-valued property, which is exactly what "
            + "an intersection's rendezvous has to be",
        })
        : el("span", { class: "tag reject", text: r.reject }));
    }
    if (r.parallel_reject) {
      notes.append(r.parallel_pending
        ? el("span", { class: "tag pending", title: `${why(r.parallel_reject)} · ${NOT_YET}`,
                       text: "needs another hop" })
        : el("span", { class: "tag reject", title: why(r.parallel_reject),
                       text: `${state.combinator}: ${r.parallel_reject}` }));
    }
    for (const k of r.known || []) {
      notes.append(k.built
        ? el("span", { class: "tag built", text: k.key })
        : el("span", { class: "tag screened", text: `${k.key} · ${compact(k.per_cell)}/cell` }));
    }
    if (r.terminal_literal && state.dir === "next") {
      notes.append(el("span", { class: "tag literal", text: "literal terminal" }));
    }
    body.append(el("tr", { onclick: () => setChain(pids) },
      el("td", { class: "c-rank", text: String(i + 1) }),
      el("td", { class: "c-hop" },
        el("span", { class: "hop-name", text: r.label }),
        el("span", { class: "hop-pid", text: r.pid })),
      poolCell(r, pids, top),
      el("td", { class: "num", text: pct(r.reach) }),
      el("td", { class: "num", text: pct(r.single_frac) }),
      el("td", { class: "num", text: pct(r.obj_sitelink_frac) }),
      el("td", { class: "num", text: compact(r.n_objects) }),
      notes));
  });
}

// The pool is a measurement or it is nothing — an unmeasured row offers the query instead.
function poolCell(row, pids, top) {
  const chain = pids.join(">");
  if (row.measured) {
    return el("td", { class: "num c-pool" },
      el("span", { class: "real", text: compact(row.measured) }),
      el("span", { class: "bar" }, el("span", { style: `width:${barWidth(row.measured, top)}%` })));
  }
  if (state.pending.has(chain)) {
    return el("td", { class: "num c-pool" }, el("span", { class: "muted", text: "querying…" }));
  }
  return el("td", { class: "num c-pool" }, el("button", {
    class: "ghost tiny", type: "button", text: "measure",
    title: "Run the four structural queries for this chain (10-35s)",
    onclick: (ev) => { ev.stopPropagation(); startMeasure(chain, "structure"); },
  }));
}

function provisionalNote(generic) {
  return el("div", { class: "warn-box" },
    el("b", { text: "PROVISIONAL. " }),
    document.createTextNode(
      generic.length
        ? `${generic.join(", ")} ${generic.length > 1 ? "have" : "has"} no hand-written `
          + "phrasing, so this wording is the generic frame. Screen on it if you like; never build "
          + "a pool on it unreviewed."
        : "Every hop here has a hand-written phrasing, but the wording is still generated — "
          + "review it before a pool is built, since a varying surface confounds the effort ladder."
    ));
}

function question(role, text, title) {
  return el("p", { class: "q", title: title || "" },
    el("span", { class: "role", text: role }), document.createTextNode(text));
}

function copyButton(source) {
  return el("button", {
    class: "ghost", type: "button", text: "copy",
    onclick: (ev) => {
      navigator.clipboard.writeText(source);
      ev.target.textContent = "copied";
      setTimeout(() => { ev.target.textContent = "copy"; }, 1200);
    },
  });
}

// The parallel template, whose labels are the ones `graphs.graph_hop_specs` gives a built item —
// edges leg-major with the combination last, then one control per leg.
function renderParallelTemplate(pane, t) {
  pane.append(provisionalNote(t.generic));
  pane.append(el("h3", { text: `composed question · ${state.combinator}` }));
  pane.append(el("p", { class: "q", text: t.question }));

  const edges = t.questions.filter((q) => q.label !== "full" && !q.label.startsWith("p"));
  const combine = edges[edges.length - 1];
  pane.append(el("h3", { text: "single-hop controls — one per edge, leg-major" }));
  let seen = 0;
  t.legs.forEach((leg, j) => {
    pane.append(el("p", { class: "sub-head", text: `leg ${j + 1} · ${leg.pool}` }));
    leg.sub_questions.forEach(() => {
      const q = edges[seen++];
      pane.append(question(`hop ${q.label}`, q.question));
    });
  });

  pane.append(el("h3", { text: "the combination, which is an edge of its own" }));
  if (combine.question) {
    pane.append(question(`hop ${combine.label}`, combine.question,
      "handed every leg's answer and asked only to combine them, which is what prices the "
      + "composition instead of ignoring it"));
  } else {
    pane.append(el("div", { class: "warn-box" },
      el("b", { text: "not generated. " }), document.createTextNode(t.combine_note)));
  }

  pane.append(el("h3", { text: "leg controls — each leg asked alone" }));
  t.questions.filter((q) => q.label.startsWith("p")).forEach((q) => {
    pane.append(question(q.label, q.question,
      "inherited from the leg's own pool verbatim, which is what makes the width-vs-depth "
      + "contrast exact"));
  });

  pane.append(el("h3", { text: "as a GraphSpec" }));
  pane.append(el("pre", { class: "src mono", text: t.source }));
  pane.append(copyButton(t.source));
}

function renderTemplate(spec) {
  const pane = $("tab-template");
  pane.replaceChildren();
  if (state.parallel && state.parallel.template) {
    renderParallelTemplate(pane, state.parallel.template);
    return;
  }
  if (!spec || spec.error) {
    pane.append(el("p", { class: "muted", text: "compose a chain to generate its template" }));
    return;
  }
  pane.append(provisionalNote(spec.generic));
  pane.append(el("h3", { text: "composed question" }));
  pane.append(el("p", { class: "q", text: spec.question }));
  pane.append(el("h3", { text: "single-hop controls" }));
  spec.sub_questions.forEach((q, i) => pane.append(question(`hop ${i}`, q)));
  if (spec.prefixes.length) {
    pane.append(el("h3", { text: "prefix questions" }));
    spec.prefixes.forEach((q, i) => pane.append(question(`p${i + 2}`, q)));
  }
  pane.append(el("h3", { text: "as a ChainSpec" }));
  pane.append(el("pre", { class: "src mono", text: spec.source }));
  pane.append(copyButton(spec.source));
}

function renderClasses(data) {
  const pane = $("tab-classes");
  pane.replaceChildren();
  if (!data || data.error) {
    pane.append(el("p", { class: "muted", text: "compose a chain to see its head classes" }));
    return;
  }
  pane.append(el("p", { class: "muted", text:
    `What ${data.property.pid} attaches to. A heterogeneous head means this one skeleton is `
    + "really several pools, which a head-type screen has to split." }));
  const top = data.subj_classes[0] ? data.subj_classes[0].share : 1;
  for (const c of data.subj_classes) {
    pane.append(el("div", { class: "classrow" },
      el("div", { class: "classrow-top" },
        el("span", { text: c.label || c.qid }),
        el("span", { class: "share", text: pct(c.share) })),
      el("div", { class: "bar" },
        el("span", { style: `width:${Math.max(2, (c.share / top) * 100)}%` }))));
  }
  pane.append(el("h3", { text: "what its values are" }));
  for (const c of data.obj_classes.slice(0, 6)) {
    pane.append(el("div", { class: "classrow" },
      el("div", { class: "classrow-top" },
        el("span", { text: c.label || c.qid }),
        el("span", { class: "share", text: pct(c.share) }))));
  }
}

function renderScreen(detail) {
  const pane = $("tab-screen");
  pane.replaceChildren();
  const all = (detail && detail.known) || [];
  const m = detail && detail.measured;

  if (m) {
    pane.append(el("h3", { text: "measured from this app" }));
    if (m.error) {
      pane.append(el("p", { class: "muted", text: `${m.error} — the endpoint refused; try again.` }));
    } else {
      const dl = el("dl", { class: "kv" });
      const add = (k, v) => { dl.append(el("dt", { text: k }), el("dd", { text: v })); };
      add("pool", compact(m.pool));
      add("heads", compact(m.heads));
      add("bridges", compact(m.bridges));
      add("answers", compact(m.answers));
      add("measured", `${m.measured_at.replace("T", " ")} · ${m.seconds.toFixed(0)}s`);
      pane.append(dl);
      pane.append(el("p", { class: "muted", text:
        "This is the bare skeleton — no head-type screen, no qualifier, no eponymy filter. A built "
        + "pool on the same relations is smaller because those screens run after this count." }));
      if (m.flags.length) {
        pane.append(el("p", {}, ...m.flags.map((f) => el("span", { class: "tag reject", text: f }))));
      }
    }
  }

  if (!all.length) {
    if (!m) {
      pane.append(el("p", { class: "muted", text:
        "This chain has never been screened. Measure it above for the structural gates, copy its "
        + "ChainSpec into `screen._UNBUILT`, or run `python -m comptail.data.screen "
        + "--from-skeletons` for the per-cell yield, which needs the pageview pass." }));
    } else {
      pane.append(el("p", { class: "muted", text:
        "Never screened, so there is no per-cell yield — that gate needs the pageview pass in "
        + "`python -m comptail.data.screen`." }));
    }
    return;
  }
  pane.append(el("h3", { text: "already on the books" }));
  if (all.length > 1) {
    pane.append(el("div", { class: "warn-box" },
      el("b", { text: `${all.length} pools share these relations. ` }),
      document.createTextNode(
        "A relation tuple does not identify a pool — these differ by a head screen, the way "
        + "wd_asteroid_school and wd_invention_school split one skeleton.")));
  }
  for (const known of all) {
    const dl = el("dl", { class: "kv" });
    const add = (k, v) => { dl.append(el("dt", { text: k }), el("dd", { text: v })); };
    add("candidate", known.key);
    add("status", known.built ? "built into CHAIN_SPECS" : "screened only");
    if (known.pool !== undefined && known.pool !== null) add("measured pool", compact(known.pool));
    if (known.per_cell !== undefined) add("projected per cell", compact(known.per_cell));
    pane.append(dl);
    if (known.error) {
      pane.append(el("p", { class: "muted", text: `screen error · ${known.error}` }));
    } else if (known.failures && known.failures.length) {
      pane.append(el("p", {}, ...known.failures.map(
        (f) => el("span", { class: "tag reject", text: f }))));
    } else if (known.screened) {
      pane.append(el("p", {}, el("span", { class: "tag built", text: "passed every gate" })));
    }
  }
}

function renderCalibration(meta) {
  const box = $("calib-rows");
  box.replaceChildren();
  for (const row of meta.calibration.slice(0, 4)) {
    box.append(el("div", {
      class: "calib-row", title: `${row.relations} — click to load`,
      onclick: () => setChain(row.relations.split(">")),
      style: "cursor:pointer",
    },
      el("span", { class: "k", text: row.key.replace(/^wd_/, "") }),
      el("span", { text: compact(row.pool) }),
      el("span", { class: "r", text: "·" }),
      el("span", { text: `${compact(row.per_cell)}/cell` })));
  }
  $("foot-note").textContent =
    `${meta.properties.toLocaleString()} properties, ${meta.usable.toLocaleString()} usable as a `
    + `hop, ${meta.measured.toLocaleString()} measured · gates: single ≥ `
    + `${meta.thresholds.min_single_frac}, values ≥ `
    + `${meta.thresholds.min_distinct_objects.toLocaleString()}, usage ≥ `
    + `${meta.thresholds.min_property_rows.toLocaleString()} · screener target `
    + `${meta.thresholds.target_per_cell.toLocaleString()}/cell`;
}

// --- the leaderboard over what has been measured ------------------------------
function chainCell(row) {
  const line = el("div", { class: "chain-inline" });
  row.labels.forEach((label, i) => {
    if (i) line.append(el("span", { class: "arrow", text: "›" }));
    line.append(el("span", { class: "hop-name", text: label }));
  });
  return el("td", { class: "c-chain" }, line,
    el("div", { class: "chain-pids mono", text: row.relations }));
}

// A longer chain can measure BIGGER than its own prefix, so the cell says which way it went.
function retentionCell(row) {
  if (!row.parent_pool) {
    return el("td", { class: "num", text: "—", title: "the chain one hop shorter is unmeasured" });
  }
  const grew = row.retention > 1;
  return el("td", {
    class: `num${grew ? " grew" : ""}`, text: pct(row.retention),
    title: grew
      ? `larger than its ${row.n_hops - 1}-hop prefix (${compact(row.parent_pool)}): the added hop `
        + "merges several intermediates onto one answer, which usually means a thin answer axis"
      : `of its ${row.n_hops - 1}-hop prefix, ${compact(row.parent_pool)}`,
  });
}

function notesCell(row) {
  const notes = el("td", { class: "c-note" });
  for (const f of row.flags) notes.append(el("span", { class: "tag reject", text: f }));
  for (const k of row.known || []) {
    notes.append(k.built
      ? el("span", { class: "tag built", text: k.key })
      : el("span", { class: "tag screened", text: `${k.key} · ${compact(k.per_cell)}/cell` }));
  }
  return notes;
}

const HOPS_LABEL = (n) => `${n} hops`;
// A median pool is a count and half of them are 0, which `compact` would render as "0.00".
const whole = (n) => Math.round(n).toLocaleString();

function renderFrontier(lb) {
  const box = $("fcards");
  box.replaceChildren();
  const top = lb.frontier.reduce((m, f) => Math.max(m, f.best), 0);
  if (!lb.frontier.length) {
    box.append(el("p", { class: "muted", text: "nothing measured matches these filters" }));
    return;
  }
  for (const f of lb.frontier) {
    box.append(el("div", {
      class: "fcard", title: `${f.relations} — click to open in the composer`,
      onclick: () => setChain(f.pids),
    },
      el("div", { class: "label", text: HOPS_LABEL(f.n_hops) }),
      el("div", { class: "value", text: compact(f.best) }),
      el("div", { class: "bar" }, el("span", { style: `width:${barWidth(f.best, top)}%` })),
      el("div", { class: "fchain", text: f.labels.join(" › ") }),
      el("div", { class: "foot",
        text: `${compact(f.measured)} measured · median ${whole(f.median)}` })));
  }
}

function renderBoards(lb) {
  const box = $("boards");
  box.replaceChildren();
  if (!lb.groups.length) {
    box.append(el("section", { class: "panel" },
      el("p", { class: "muted", text: "no measured chain matches these filters" })));
    return;
  }
  for (const grp of lb.groups) {
    const body = el("tbody");
    // Scaled within the length, since the point of a board is which chain of THIS depth is biggest.
    const top = grp.rows.reduce((m, r) => Math.max(m, r.pool), 0);
    grp.rows.forEach((row, i) => {
      body.append(el("tr", { onclick: () => setChain(row.pids) },
        el("td", { class: "c-rank", text: String(i + 1) }),
        chainCell(row),
        el("td", { class: "num c-pool" },
          el("span", { class: "real", text: compact(row.pool) }),
          el("span", { class: "bar" }, el("span", { style: `width:${barWidth(row.pool, top)}%` }))),
        retentionCell(row),
        el("td", { class: "num", text: compact(row.bridges) }),
        el("td", { class: "num", text: compact(row.answers) }),
        el("td", { class: "num", text: pct(row.top5_bridge_share) }),
        el("td", { class: "num", text: pct(row.colliding_head_frac) }),
        notesCell(row)));
    });
    box.append(el("section", { class: "panel board" },
      el("div", { class: "panel-head" },
        el("h2", { text: HOPS_LABEL(grp.n_hops) }),
        el("span", { class: "hint", text:
          `${compact(grp.measured)} measured · ${compact(grp.clean)} clear both structural gates · `
          + `best ${compact(grp.best)} · median ${whole(grp.median)}`
          + (grp.errors ? ` · ${compact(grp.errors)} endpoint failures` : "") })),
      el("div", { class: "tablewrap tall" },
        el("table", { class: "rank" },
          el("thead", {}, el("tr", {},
            el("th", { class: "c-rank", text: "#" }),
            el("th", { class: "c-chain", text: "chain" }),
            el("th", { class: "num c-pool", text: "pool" }),
            el("th", { class: "num", title: "this pool as a share of the same chain one hop shorter",
              text: "vs prefix" }),
            el("th", { class: "num", text: "bridges" }),
            el("th", { class: "num", text: "answers" }),
            el("th", { class: "num", title: "share of items on the five commonest bridges",
              text: "top-5" }),
            el("th", { class: "num", title: "heads whose English label another head shares",
              text: "collide" }),
            el("th", { class: "c-note", text: "note" }))),
          body))));
  }
}

function renderHopFilter(lb) {
  // Built once, from the unfiltered load, so restricting to one length does not empty the choices.
  if (state.hopOptions) return;
  state.hopOptions = lb.groups.map((g) => g.n_hops);
  const sel = $("top-hops");
  sel.replaceChildren(el("option", { value: "0", text: "every length" }));
  for (const n of state.hopOptions) {
    sel.append(el("option", { value: String(n), text: HOPS_LABEL(n) }));
  }
  sel.value = String(state.top.hops);
}

let topSeq = 0;

async function loadTop(reload) {
  const mine = ++topSeq;
  $("top-count").textContent = reload ? "re-reading every measured*.csv…" : "loading…";
  const lb = await api("/api/leaderboard", { ...state.top, reload: reload ? 1 : 0 });
  if (mine !== topSeq) return;
  if (lb.error) { $("top-count").textContent = lb.error; return; }
  renderHopFilter(lb);
  renderFrontier(lb);
  renderBoards(lb);
  $("top-count").textContent =
    `${lb.matched.toLocaleString()} chains measured without an endpoint failure, of `
    + `${lb.total.toLocaleString()} rows in data/relgraph/measured*.csv`
    + (lb.unaskable_hidden
      ? ` · ${lb.unaskable_hidden.toLocaleString()} hidden for crossing a relation no English `
        + "question can ask about" : "")
    + (lb.discouraged_hidden
      ? ` · ${lb.discouraged_hidden.toLocaleString()} hidden for crossing a discouraged relation `
        + "(search for it by name to see it)" : "");
}

// --- the mined walks, drawn as the prefix tree the walk actually built --------
const SVG_NS = "http://www.w3.org/2000/svg";
// One level per column, wide enough for a relation label; one leaf per row.
const WALK_COL = 232;
const WALK_ROW = 34;
const WALK_W = 186;
const WALK_H = 26;
// Left margin, wide enough that the leftmost column can still say what leads INTO it.
const WALK_PAD = 34;

function svgEl(tag, attrs, ...kids) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  for (const kid of kids) if (kid) node.append(kid);
  return node;
}

// A ratio keeps its decimals where `compact` would round the fanout gate's 4.0 away, and a node
// with no heads comes back null rather than infinite.
const ratio = (x) => (typeof x === "number" && Number.isFinite(x) ? x.toFixed(2) : "—");

// What each node shows on its face, which is whatever the ranking is reading.
const WALK_METRIC = {
  answers: (n) => compact(n.answers),
  projected: (n) => (n.projected ? (n.projection_floor ? "≥" : "~") + compact(n.projected) : "—"),
  paths: (n) => compact(n.paths),
  heads: (n) => compact(n.heads),
  support: (n) => compact(n.support),
  coverage: (n) => pct(n.head_rate),
  fanout: (n) => ratio(n.fanout) + "×",
};

const walkParams = () => ({
  relations: state.walks.root.join(">"), class: state.walks.headClass, depth: state.walks.depth,
  back: state.walks.back,
  beam: state.walks.beam, sort: state.walks.sort, all: state.walks.all ? 1 : 0, q: state.walks.q,
});

function setWalkRoot(pids) {
  state.walks.root = pids;
  state.walks.selected = "";
  location.hash = route();
  loadWalks();
}

// The drawn tree laid out level by level: a leaf takes the next slot, a parent centres on its own.
// The lead-in hangs off the very same root in mirror image, in the columns to its left.
function layoutWalk(data) {
  const kids = new Map();
  for (const link of data.links) {
    if (!kids.has(link.source)) kids.set(link.source, []);
    kids.get(link.source).push(link.target);
  }
  // A lead-in edge runs INTO the node it precedes, so the tree to the left is keyed the other way.
  const leads = new Map();
  for (const link of data.before_links || []) {
    if (!leads.has(link.target)) leads.set(link.target, []);
    leads.get(link.target).push(link.source);
  }
  const rootId = state.walks.root.join(">");
  const pos = new Map();
  let slot = 0;
  const place = (edges, step) => {
    const walk = (id, depth) => {
      const ys = (edges.get(id) || []).map((c) => walk(c, depth + step));
      const y = ys.length ? (Math.min(...ys) + Math.max(...ys)) / 2 : slot++;
      pos.set(id, { x: depth, y });
      return y;
    };
    return walk;
  };
  const back = place(leads, -1);
  const forward = place(kids, 1);
  // A forest has no node of its own at column 0, so its roots start there instead.
  const rootX = data.root ? 0 : -1;
  // The lead-in takes its slots first, so it reads above the continuations rather than through them.
  const ys = (leads.get(rootId) || []).map((id) => back(id, rootX - 1))
    .concat((kids.get(rootId) || []).map((id) => forward(id, rootX + 1)));
  const y = ys.length ? (Math.min(...ys) + Math.max(...ys)) / 2 : slot++;
  pos.set(rootId, { x: rootX, y });
  // The lead-in columns are negative until the whole graph slides right by however deep it went.
  const shift = (data.before || []).length
    ? Math.max(...[...pos.values()].map((p) => -p.x)) : 0;
  for (const p of pos.values()) p.x += shift;
  return { pos, slots: slot, rootId };
}

const walkX = (p) => WALK_PAD + p.x * WALK_COL;
const walkY = (p) => 12 + p.y * WALK_ROW;

function walkEdge(from, to, link, top) {
  const x1 = walkX(from) + WALK_W;
  const y1 = walkY(from) + WALK_H / 2;
  const x2 = walkX(to);
  const y2 = walkY(to) + WALK_H / 2;
  const mid = x1 + (x2 - x1) / 2;
  return svgEl("path", {
    class: "wedge", d: `M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}`,
    "stroke-width": (0.6 + 2.4 * (barWidth(link.support, top) / 100)).toFixed(2),
  });
}

function walkNode(n, p, rootId) {
  const shown = n.hop.length > 24 ? n.hop.slice(0, 23) + "…" : n.hop;
  const classes = ["wnode"];
  if (n.back) classes.push("lead");
  if (!n.kept) classes.push("dim");
  if (n.id === state.walks.selected) classes.push("sel");
  if (n.terminal_dt) classes.push("literal");
  if (n.pool) classes.push("measured");
  const g = svgEl("g", {
    class: classes.join(" "), transform: `translate(${walkX(p)},${walkY(p)})`,
    onclick: () => selectWalkNode(n.id),
    ondblclick: () => setWalkRoot(n.pids),
  },
    svgEl("rect", { width: WALK_W, height: WALK_H, rx: 6 }),
    svgEl("text", { class: "wlabel", x: 8, y: 17, text: shown }),
    svgEl("text", { class: "wnum", x: WALK_W - 8, y: 17, "text-anchor": "end",
      text: (WALK_METRIC[state.walks.sort] || WALK_METRIC.answers)(n) }),
    svgEl("title", { text:
      `${n.labels.join(" › ")}\n${n.id}\n${compact(n.support)} observations over `
      + `${compact(n.heads)} heads · ${compact(n.answers)} answers · ${ratio(n.fanout)} values `
      + `per head\n${compact(n.heads)} of ${compact(n.walked)} heads that could show it`
      + (n.projected ? `\nprojects to ${n.projection_floor ? "at least " : "~"}`
        + `${compact(n.projected)} heads graph-wide` : "")
      + (n.origins && n.origins.length
        ? `\nstarts at ${n.origins.map((o) => o.label).join(" · ")}` : "")
      + `\n${n.children.toLocaleString()} continuations mined, ${n.drawn} drawn`
      + `\n${(n.leads_in || 0).toLocaleString()} hops lead here`
      + (n.back ? "\nthis hop leads INTO the root — double-click to walk the whole path from here"
        : "")
      + (n.kept ? "" : "\nthe mining gates drop this path; it is drawn because a kept path runs "
        + "through it")
      + (n.pool ? `\nmeasured pool ${compact(n.pool)}` : "") }));
  // What the beam left out is said on the node, since a tree that just stopped would read as a leaf.
  // A lead-in's own continuations are not this tree, so its count would land on the wrong gap.
  if (!n.back && n.children > n.drawn) {
    g.append(svgEl("text", { class: "wmore", x: WALK_W + 6, y: 17,
      text: `+${compact(n.children - n.drawn)}`,
      onclick: () => setWalkRoot(n.pids) },
      svgEl("title", { text: `${(n.children - n.drawn).toLocaleString()} more continuations — `
        + "click to walk from here" })));
  }
  // The same for the hops arriving at it, on the side they would be drawn — and only where they
  // would be, since a continuation's own lead-in is not this tree.
  const hidden = (n.leads_in || 0) - (n.drawn_before || 0);
  if (hidden > 0 && (n.back || n.id === rootId)) {
    g.append(svgEl("text", { class: "wmore lead", x: -6, y: 17, "text-anchor": "end",
      text: `+${compact(hidden)}` },
      svgEl("title", { text: `${hidden.toLocaleString()} more hops lead here — widen the beam or `
        + "the lead-in to draw them" })));
  }
  return g;
}

function renderWalkGraph(data) {
  const box = $("walk-graph");
  box.replaceChildren();
  if (!data.nodes.length && !(data.before || []).length) {
    box.append(el("p", { class: "muted", text:
      "nothing mined below this root under these filters — try another head class, or include the "
      + "paths the gates drop" }));
    return;
  }
  const { pos, slots, rootId } = layoutWalk(data);
  const byId = new Map(data.nodes.map((n) => [n.id, n]));
  for (const n of data.before || []) byId.set(n.id, n);
  if (data.root) byId.set(rootId, { ...data.root, id: rootId });
  const cols = Math.max(...[...pos.values()].map((p) => p.x)) + 1;
  const wires = data.links.concat(data.before_links || []);
  const top = wires.reduce((m, l) => Math.max(m, l.support), 0);
  const width = WALK_PAD + 12 + cols * WALK_COL;
  const height = 24 + Math.max(slots, 1) * WALK_ROW;
  // The zoom scales the DRAWN size only; the viewBox stays the layout's own coordinates, so every
  // position above is computed once whatever the tree is being read at.
  const z = state.walks.zoom;
  const svg = svgEl("svg", {
    class: "wgraph", width: Math.round(width * z), height: Math.round(height * z),
    viewBox: `0 0 ${width} ${height}`,
  });
  const edges = svgEl("g", { class: "wedges" });
  for (const link of wires) {
    const from = pos.get(link.source);
    const to = pos.get(link.target);
    // The forest's root is a phantom nobody drew, which is exactly what having no row here means.
    if (from && to && byId.has(link.source) && byId.has(link.target)) {
      edges.append(walkEdge(from, to, link, top));
    }
  }
  svg.append(edges);
  for (const [id, p] of pos) {
    const n = byId.get(id);
    if (n) svg.append(walkNode(n, p, rootId));
  }
  box.append(svg);
}

// Multiplicative steps, since a fixed step is too coarse at the small end and too fine at the big.
const WALK_ZOOM_MIN = 0.3;
const WALK_ZOOM_MAX = 2.5;

function setWalkZoom(z) {
  state.walks.zoom = Math.min(WALK_ZOOM_MAX, Math.max(WALK_ZOOM_MIN, Math.round(z * 100) / 100));
  localStorage.setItem("walk-zoom", String(state.walks.zoom));
  $("walk-zoom-level").textContent = `${Math.round(state.walks.zoom * 100)}%`;
  if (state.walks.data) renderWalkGraph(state.walks.data);
}

const walkClassLabel = (data) => (state.walks.headClass
  ? (data.classes.find((c) => c.qid === state.walks.headClass) || {}).label
    || state.walks.headClass
  : "every head class, folded");

function walkFact(dl, k, v, title) {
  dl.append(el("dt", { text: k, title: title || "" }), el("dd", { text: v }));
}

function renderWalkNode(data) {
  const pane = $("walk-node");
  pane.replaceChildren();
  // The board ranks paths the tree never drew, so a row of it is selectable like a node.
  const board = state.walks.board.data ? state.walks.board.data.rows : [];
  const n = data.nodes.concat(data.before || [], board)
    .find((x) => x.id === state.walks.selected) || data.root;
  if (!n) {
    pane.append(el("p", { class: "muted", text:
      "Click a node for its counts; double-click one to walk from there." }));
    return;
  }
  pane.append(el("div", { class: "chain-inline" },
    ...n.labels.flatMap((label, i) => (i ? [el("span", { class: "arrow", text: "›" })] : [])
      .concat(el("span", { class: "hop-name", text: label })))));
  pane.append(el("div", { class: "chain-pids mono", text: n.id }));
  const dl = el("dl", { class: "kv" });
  // Where the chain STARTS, which is the whole reason the tree is also read backwards.
  walkFact(dl, "starts at", n.origins && n.origins.length
    ? n.origins.map((o) => `${o.label} · ${compact(o.heads)}`).join("   ") : "—",
    "the head classes the walk observed this path from — what kind of entity its first hop leaves");
  walkFact(dl, "leads in", `${compact(n.leads_in || 0)} hops`,
    "mined hops that arrive at this path, i.e. the ways a longer chain could reach it");
  walkFact(dl, "observations", compact(n.support), "values seen over the walked heads");
  walkFact(dl, "heads", `${compact(n.heads)} of ${compact(n.walked)} walked`,
    "the heads that could have shown this path — past the free levels only the classes whose beam "
    + "carried its parent walked it at all");
  if (n.projected) {
    walkFact(dl, "projects to", `${n.projection_floor ? "≥ " : "~"}${compact(n.projected)} heads`,
      "each stratum's observed rate scaled by that class' enwiki extent — an ESTIMATE: Spearman "
      + "0.83 / 0.79 / 0.63 against the measured head count at 2 / 3 / 4 hops over 9,813 chains, "
      + "and about 2x low"
      + (n.projection_floor
        ? ". Past two hops it is a floor: only the classes whose beam carried the parent contribute."
        : "."));
  }
  walkFact(dl, "distinct answers", compact(n.answers),
    "summed over nothing — two strata's answer sets are not disjoint, so this is the largest");
  walkFact(dl, "values per head", ratio(n.fanout),
    "unambiguous gold needs this near 1; the mining gate is 4");
  walkFact(dl, "answers per head", ratio(n.answer_rate), "the mining form of the answer gate");
  walkFact(dl, "coverage", pct(n.head_rate), "share of sampled heads the path exists for");
  walkFact(dl, "shape", n.terminal_dt ? `compare · ${n.terminal_dt}` : "chain");
  walkFact(dl, "head classes", `${n.strata} of ${data.classes.length}`,
    "how many stratified classes observed this path");
  walkFact(dl, "read under", walkClassLabel(data),
    "which stratum these counts are read in; folded, heads are summed and answers taken at the "
    + "largest");
  walkFact(dl, "walk beyond", `${compact(n.paths)} paths · ${compact(n.children)} continuations`);
  if (n.sitelinks === "mixed") {
    walkFact(dl, "article join", "mixed",
      "counted both with every node filtered to an enwiki article and with the terminal alone, so "
      + "the count is optimistic");
  }
  if (n.pool) {
    walkFact(dl, "measured pool", compact(n.pool),
      "the exact count, from the four structural queries in data/relgraph/measured*.csv");
  }
  pane.append(dl);
  for (const key of n.built || []) pane.append(el("span", { class: "tag built", text: key }));
  if (n.back) {
    pane.append(el("p", { class: "hint", text:
      "A lead-in: this path ARRIVES at the root, so every count here is the whole path's, not the "
      + "hop's. Walk from it to make it the chain." }));
  }
  if (!n.kept) {
    pane.append(el("p", { class: "warn-box", text:
      "The mining gates drop this path — it is drawn only because a path they keep runs through "
      + "it." }));
  }
  const job = state.pending.get(n.id);
  pane.append(el("div", { class: "walkacts" },
    el("button", { class: "ghost tiny", type: "button", text: "walk from here",
      onclick: () => setWalkRoot(n.pids) }),
    el("button", { class: "ghost tiny", type: "button", text: "open in composer",
      onclick: () => setChain(n.pids) }),
    // The projection is an estimate and the pool is not, so the exact count stays one click away.
    n.pool ? null : el("button", {
      class: "ghost tiny primary", type: "button",
      text: job ? `counting… ${job.elapsed}s` : "count it for real",
      title: n.n_hops > 6
        ? `${n.n_hops + 1} enwiki joins push QLever onto its greedy planner — this one may well `
          + "come back as a timeout, which is recorded as an error row rather than a count"
        : "run the four structural queries against QLever for the exact pool (10-35 s), which "
          + "writes the same measured*.csv row the batch does",
      onclick: () => startMeasure(n.id, "structure"),
    })));
}

function renderWalkCrumbs(data) {
  const box = $("walk-crumbs");
  box.replaceChildren();
  const root = state.walks.root;
  box.append(el("button", {
    class: `crumb${root.length ? "" : " on"}`, type: "button", text: "every relation",
    onclick: () => setWalkRoot([]),
  }));
  const labels = data.root ? data.root.labels : [];
  root.forEach((pid, i) => {
    box.append(el("span", { class: "arrow", text: "›" }));
    box.append(el("button", {
      class: `crumb${i === root.length - 1 ? " on" : ""}`, type: "button",
      text: labels[i] || pid, onclick: () => setWalkRoot(root.slice(0, i + 1)),
    }));
  });
  $("walk-title").textContent = !root.length
    ? "every mined walk, by where it starts"
    : data.root
      ? `${data.root.n_hops} hops in · ${compact(data.root.children)} continuations mined`
        + (data.root.leads_in ? ` · ${compact(data.root.leads_in)} hops lead here` : "")
      : "nothing mined at this root";
}

function renderWalkRoots(data) {
  const box = $("walk-roots");
  box.replaceChildren();
  if (!data.roots.length) {
    box.append(el("p", { class: "muted", text: "no mined root matches that filter" }));
    return;
  }
  for (const r of data.roots) {
    box.append(el("button", {
      class: `chip${state.walks.root[0] === r.pid && state.walks.root.length === 1 ? " on" : ""}`,
      type: "button", onclick: () => setWalkRoot([r.pid]),
      title: `${r.pid} · ${r.paths.toLocaleString()} mined paths · ${compact(r.answers)} answers `
        + `over ${compact(r.heads)} heads`,
    },
      el("span", { class: "chip-label", text: r.label }),
      el("span", { class: "chip-num", text: compact(r.paths) })));
  }
}

function renderWalkCards(data) {
  const box = $("walk-cards");
  box.replaceChildren();
  if (!data.levels.length) {
    box.append(el("p", { class: "muted", text: "nothing drawn below this root" }));
    return;
  }
  const top = data.levels.reduce((m, l) => Math.max(m, l.best), 0);
  for (const lv of data.levels) {
    box.append(el("div", { class: "fcard plain" },
      el("div", { class: "label", text: HOPS_LABEL(lv.n_hops) }),
      el("div", { class: "value", text: compact(lv.best) }),
      el("div", { class: "bar" }, el("span", { style: `width:${barWidth(lv.best, top)}%` })),
      el("div", { class: "fchain", text: `${whole(lv.drawn)} drawn of ${whole(lv.offered)} mined` }),
      el("div", { class: "foot", text:
        `${whole(lv.kept)} clear the gates · median ${whole(lv.median)} heads`
        + (lv.terminal ? ` · ${whole(lv.terminal)} end on a literal` : "") })));
  }
}

// One board of mined paths, shared by the lead-in and by the whole-walk board below it, since a
// row reads the same wherever it is ranked.
function walkTable(rows, opts) {
  const top = rows.reduce((m, r) => Math.max(m, r.answers), 0);
  const from = opts.from || 0;
  const body = el("tbody");
  for (const [i, row] of rows.entries()) {
    body.append(el("tr", {
      class: row.id === state.walks.selected ? "on" : "",
      onclick: () => selectWalkNode(row.id),
      ondblclick: () => setWalkRoot(row.pids),
    },
      el("td", { class: "c-rank", text: String(from + i + 1) }),
      opts.hops ? el("td", { class: "num", text: String(row.n_hops) }) : null,
      el("td", { class: "c-chain" },
        el("div", { class: "chain-inline" },
          ...row.labels.flatMap((label, j) => (j ? [el("span", { class: "arrow", text: "›" })] : [])
            .concat(el("span", { class: "hop-name", text: label })))),
        el("div", { class: "chain-pids mono", text: row.id })),
      el("td", { class: "num" },
        el("span", { class: "real", text: compact(row.answers) }),
        el("span", { class: "bar" },
          el("span", { style: `width:${barWidth(row.answers, top)}%` }))),
      opts.extents
        ? el("td", { class: "num est", text: WALK_METRIC.projected(row) })
        : null,
      el("td", { class: "num", text: `${compact(row.heads)} / ${compact(row.walked)}` }),
      el("td", { class: "num", text: compact(row.support) }),
      el("td", { class: `num${row.fanout > 4 ? " grew" : ""}`, text: ratio(row.fanout) }),
      el("td", { class: "num", text: pct(row.head_rate) }),
      el("td", { class: "num", text: compact(row.paths) }),
      walkNoteCell(row, opts.drawn)));
  }
  return el("div", { class: "tablewrap tall" },
    el("table", { class: "rank" },
      el("thead", {}, el("tr", {},
        el("th", { class: "c-rank", text: "#" }),
        opts.hops ? el("th", { class: "num", text: "hops" }) : null,
        el("th", { class: "c-chain", text: "path" }),
        el("th", { class: "num", text: "answers" }),
        opts.extents
          ? el("th", { class: "num est", title: "projected heads graph-wide — an estimate off "
            + "the sampled rate, and a floor past two hops", text: "projects to" })
          : null,
        el("th", { class: "num", title: "heads with the path, of the heads that could show it",
          text: "heads" }),
        el("th", { class: "num", title: "values seen over the sampled heads",
          text: "observed" }),
        el("th", { class: "num", title: "values per head, which unambiguous gold needs near 1",
          text: "fanout" }),
        el("th", { class: "num", title: "share of sampled heads the path exists for",
          text: "cover" }),
        el("th", { class: "num", title: "mined paths running through this node",
          text: "beyond" }),
        el("th", { class: "c-note", text: "note" }))),
      body));
}

function renderWalkBoards(data) {
  const box = $("walk-boards");
  const leads = $("walk-leads");
  box.replaceChildren();
  leads.replaceChildren();
  // The lead-in sits with the tree; the drawn levels sit BELOW the whole-walk board, since they
  // are the beam's corner of it and the board is the set.
  if ((data.before || []).length) {
    leads.append(walkSection("what leads here",
      `${whole(data.before.length)} mined hops arrive at this root · double-click a row to walk `
      + "the whole path from it",
      walkTable(data.before, { extents: data.extents, hops: true })));
  }
  const boards = [];
  const levels = new Map();
  for (const n of data.nodes) {
    if (!levels.has(n.n_hops)) levels.set(n.n_hops, []);
    levels.get(n.n_hops).push(n);
  }
  for (const n_hops of [...levels.keys()].sort((a, b) => b - a)) {
    const rows = levels.get(n_hops);
    boards.push([`${HOPS_LABEL(n_hops)} · drawn`,
                 `${whole(rows.length)} drawn of what the beam offered · `
                 + `${whole(rows.filter((r) => r.kept).length)} clear the mining gates · click a `
                 + "row to read it, double-click to walk from it", rows]);
  }
  for (const [title, hint, rows] of boards) {
    box.append(walkSection(title, hint, walkTable(rows, { extents: data.extents })));
  }
}

const walkSection = (title, hint, table) => el("section", { class: "panel board" },
  el("div", { class: "panel-head" },
    el("h2", { text: title }), el("span", { class: "hint", text: hint })),
  table);

// --- every mined walk under the root, which the beam never got to -----------
const WALK_BOARD_SORTS = [
  ["hops", "most hops first"],
  ["short", "fewest hops first"],
  ["answers", "most distinct answers"],
  ["projected", "most entries projected"],
  ["pool", "measured pool first"],
  ["heads", "most heads reached"],
  ["support", "most observations"],
  ["coverage", "widest share of sampled heads"],
  ["fanout", "closest to one value per head"],
  ["paths", "most walk beyond it"],
];

const walkBoardParams = () => ({
  relations: state.walks.root.join(">"), class: state.walks.headClass,
  sort: state.walks.board.sort, hops: state.walks.board.hops, offset: state.walks.board.offset,
  all: state.walks.all ? 1 : 0, q: state.walks.q,
});

let boardSeq = 0;

async function loadWalkBoard() {
  const mine = ++boardSeq;
  const data = await api("/api/walks/board", walkBoardParams());
  if (mine !== boardSeq) return;
  state.walks.board.data = data.error ? null : data;
  renderWalkFullBoard(data);
}

function walkBoardPage(offset) {
  state.walks.board.offset = Math.max(0, offset);
  loadWalkBoard();
}

function renderWalkFullBoard(data) {
  const box = $("walk-fullboard");
  box.replaceChildren();
  if (data.error) {
    box.append(el("p", { class: "muted", text: /unknown route|404/.test(data.error)
      ? "this board is newer than the server answering it — restart `python -m webapp.server` and "
        + "reload"
      : data.error }));
    return;
  }
  const b = state.walks.board;
  const shown = data.rows.length;
  const last = data.offset + shown;
  // Which of these the tree drew, so the board says where the beam stopped rather than repeating it.
  const drawn = new Set((state.walks.data ? state.walks.data.nodes : []).map((n) => n.id));
  const sort = el("select", {
    title: "How the whole board is ranked — its own ordering, not the beam's.",
    onchange: (ev) => { b.sort = ev.target.value; b.offset = 0; loadWalkBoard(); },
  }, ...WALK_BOARD_SORTS.map(([value, label]) => el("option", { value, text: label })));
  sort.value = b.sort;
  const lengths = el("select", {
    title: "Restrict the board to one chain length; the counts are what each would show.",
    onchange: (ev) => { b.hops = Number(ev.target.value); b.offset = 0; loadWalkBoard(); },
  }, el("option", { value: "0", text: `every length · ${compact(sumPaths(data.lengths))}` }),
    ...data.lengths.map((l) => el("option", {
      value: String(l.n_hops), text: `${HOPS_LABEL(l.n_hops)} · ${compact(l.paths)}` })));
  lengths.value = String(b.hops);
  box.append(el("section", { class: "panel board" },
    el("div", { class: "panel-head" },
      el("h2", { text: data.root ? "every mined walk under this root" : "every mined walk" }),
      el("span", { class: "hint", text:
        `${whole(data.total)} paths${data.hops ? ` at ${HOPS_LABEL(data.hops)}` : ""}`
        + `${data.gated ? " clearing the mining gates" : ", gates off"}`
        + (data.discouraged_hidden
          ? ` · ${whole(data.discouraged_hidden)} hidden as plumbing` : "")
        + " · double-click a row to walk from it" }),
      el("div", { class: "controls" }, sort, lengths,
        walkPager("‹ prev", data.offset - data.limit, data.offset > 0),
        el("span", { class: "hint", text: shown
          ? `${whole(data.offset + 1)}–${whole(last)} of ${whole(data.total)}` : "none" }),
        walkPager("next ›", data.offset + data.limit, last < data.total))),
    shown
      ? walkTable(data.rows, { extents: data.extents, hops: true, from: data.offset, drawn })
      : el("p", { class: "muted", text:
        "nothing mined under this root at these filters — try another length, or include the paths "
        + "the gates drop" })));
}

const sumPaths = (lengths) => lengths.reduce((n, l) => n + l.paths, 0);

// A page step, disabled by ATTRIBUTE rather than by a null one — `el` stringifies what it is
// given, and `disabled="null"` is a disabled button.
function walkPager(label, offset, on) {
  const btn = el("button", { class: "ghost tiny page", type: "button", text: label,
    onclick: () => walkBoardPage(offset) });
  if (!on) btn.setAttribute("disabled", "");
  return btn;
}

function walkNoteCell(row, drawn) {
  const notes = el("td", { class: "c-note" });
  if (drawn && drawn.has(row.id)) notes.append(el("span", { class: "tag", text: "in the tree" }));
  if (!row.kept) notes.append(el("span", { class: "tag reject", text: "gated out" }));
  if (row.terminal_dt) notes.append(el("span", { class: "tag literal", text: "compare" }));
  if (row.sitelinks === "mixed") notes.append(el("span", { class: "tag literal", text: "mixed join" }));
  if (row.pool) {
    notes.append(el("span", { class: "tag screened", text: `pool ${compact(row.pool)}` }));
  }
  for (const key of row.built || []) notes.append(el("span", { class: "tag built", text: key }));
  return notes;
}

function selectWalkNode(id) {
  state.walks.selected = state.walks.selected === id ? "" : id;
  if (state.walks.data) {
    renderWalkGraph(state.walks.data);
    renderWalkNode(state.walks.data);
    renderWalkBoards(state.walks.data);
  }
  if (state.walks.board.data) renderWalkFullBoard(state.walks.board.data);
}

function renderWalkClasses(data) {
  // Built once, since restricting to one class must not empty the list of the others.
  if (state.walkClasses) return;
  state.walkClasses = true;
  const sel = $("walk-class");
  sel.replaceChildren(el("option", { value: "", text: "every head class" }));
  for (const c of data.classes) {
    sel.append(el("option", { value: c.qid, text: `${c.label} · ${compact(c.rows)}` }));
  }
  sel.value = state.walks.headClass;
}

let walkSeq = 0;

async function loadWalks() {
  const mine = ++walkSeq;
  // The board is its own request, since paging and re-ranking it must not redraw the tree.
  state.walks.board.offset = 0;
  loadWalkBoard();
  $("walk-count").textContent = state.walks.data
    ? "loading…" : "indexing the mined walks — about half a minute the first time…";
  const data = await api("/api/walks", walkParams());
  if (mine !== walkSeq) return;
  if (data.error) {
    // The refusal still carries the roots and the classes, so the page stays navigable.
    state.walks.data = null;
    $("walk-count").textContent = data.error;
    $("walk-graph").replaceChildren(el("p", { class: "muted", text: data.error }));
    for (const id of ["walk-node", "walk-cards", "walk-leads", "walk-boards", "walk-fullboard"]) {
      $(id).replaceChildren();
    }
    renderWalkClasses(data);
    renderWalkRoots(data);
    renderWalkCrumbs(data);
    return;
  }
  state.walks.data = data;
  renderWalkClasses(data);
  renderWalkRoots(data);
  renderWalkCrumbs(data);
  renderWalkGraph(data);
  renderWalkNode(data);
  renderWalkCards(data);
  renderWalkBoards(data);
  // The board's "in the tree" tags read the tree that is now drawn, and its request may well have
  // landed first.
  if (state.walks.board.data) renderWalkFullBoard(state.walks.board.data);
  $("walk-count").textContent =
    `${data.paths.toLocaleString()} mined paths over ${data.classes.length} head classes, `
    + `${data.strata.toLocaleString()} class rows · `
    + `${(data.nodes.length + (data.before || []).length).toLocaleString()} drawn`
    + (data.truncated ? `, ${data.truncated.toLocaleString()} trimmed by the beam` : "")
    + (state.walks.all ? " · gates off" : " · support ≥ 100, fanout ≤ 4, answers/head ≥ 0.1")
    + ` · indexed ${data.loaded_at.replace("T", " ")}`;
}

// --- refresh -----------------------------------------------------------------
let seq = 0;

async function refresh() {
  renderChain();
  renderLegs();
  renderShape();
  renderCombination();
  const mine = ++seq;
  const parallel = state.legs.length > 1;
  const params = {
    relations: relations(), rejected: state.rejected ? 1 : 0, sort: state.sort,
    q: state.rankQ, limit: 80,
    // The other legs travel with the scan, which is what restricts it to hops this combinator
    // can actually use.
    legs: parallel ? legsParam() : "", focus: parallel ? state.focus : "",
    combinator: parallel ? state.combinator : "",
  };

  // A second leg makes this a parallel candidate, whose numbers replace the single chain's — and
  // it is fetched first because the leg rows and the ranked options are read off it.
  state.parallel = parallel && state.legs.every((l) => l.length)
    ? await api("/api/parallel", {
      legs: legsParam(), combinator: state.combinator, order: state.order })
    : null;
  if (mine !== seq) return;
  renderLegs();
  renderShape();
  renderCombinator();
  renderCombination();

  if (!state.chain.length) {
    state.detail = state.build = null;
    renderTiles(null); renderVerdict(null); renderRank([]);
    renderTemplate(null); renderClasses(null); renderScreen(null); renderBuild(null);
    return;
  }

  const [detail, rank] = await Promise.all([
    api("/api/chain", { relations: relations() }),
    api(state.dir === "next" ? "/api/next" : "/api/prev", params),
  ]);
  if (mine !== seq) return;

  remember(detail.hops || []);
  state.detail = detail;
  // Cleared until the build route answers for THIS chain, so the button never names another pool.
  state.build = null;
  renderChain();
  renderLegs();
  renderTiles(detail);
  renderVerdict(detail);
  renderMeasureButton(detail);
  renderRank(rank.rows || []);
  renderScreen(detail);

  const [spec, prop, build] = await Promise.all([
    api("/api/spec", { relations: relations() }),
    api("/api/property", { pid: state.chain[0] }),
    api("/api/build", { relations: relations(), spec: state.buildSpec }),
  ]);
  if (mine !== seq) return;
  renderTemplate(spec);
  renderClasses(prop);
  state.build = build;
  renderBuild(build);
  renderBuildButton(!(detail.skeleton && detail.skeleton.reject),
                    state.pending.get(relations()),
                    state.legs.length > 1 ? ` leg ${state.focus + 1}` : "");
}

async function loadProps() {
  renderProps(await api("/api/properties", {
    q: $("prop-q").value, all: state.showAllProps ? 1 : 0,
    unaskable: state.showUnaskable ? 1 : 0,
  }));
}

function debounce(fn, ms) {
  let t;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

// --- wiring ------------------------------------------------------------------
$("prop-q").addEventListener("input", debounce(loadProps, 150));
$("show-all-props").addEventListener("change", (ev) => {
  state.showAllProps = ev.target.checked;
  loadProps();
});
$("show-unaskable").addEventListener("change", (ev) => {
  state.showUnaskable = ev.target.checked;
  loadProps();
});
$("rank-q").addEventListener("input", debounce(() => { state.rankQ = $("rank-q").value; refresh(); }, 150));
$("show-rejected").addEventListener("change", (ev) => { state.rejected = ev.target.checked; refresh(); });
$("sort").addEventListener("change", (ev) => { state.sort = ev.target.value; refresh(); });
$("clear").addEventListener("click", () => setLegs([[]], 0));
$("branch").addEventListener("click", addLeg);
$("combinator").addEventListener("change", (ev) => {
  state.combinator = ev.target.value;
  location.hash = route();
  refresh();
});
$("order").addEventListener("change", (ev) => {
  state.order = ev.target.value;
  location.hash = route();
  refresh();
});

$("pages").addEventListener("click", (ev) => {
  if (ev.target.dataset.page) setPage(ev.target.dataset.page);
});
$("top-q").addEventListener("input", debounce(() => {
  state.top.q = $("top-q").value;
  loadTop();
}, 200));
$("top-hops").addEventListener("change", (ev) => {
  state.top.hops = Number(ev.target.value);
  loadTop();
});
$("top-sort").addEventListener("change", (ev) => { state.top.sort = ev.target.value; loadTop(); });
$("top-limit").addEventListener("change", (ev) => {
  state.top.limit = Number(ev.target.value);
  loadTop();
});
$("top-clean").addEventListener("change", (ev) => { state.top.clean = ev.target.checked; loadTop(); });
$("top-unaskable").addEventListener("change", (ev) => {
  state.top.unaskable = ev.target.checked;
  loadTop();
});
$("top-min").addEventListener("input", debounce((ev) => {
  state.top.min_pool = Number(ev.target.value) || 0;
  loadTop();
}, 300));
$("top-reload").addEventListener("click", () => loadTop(true));

$("walk-q").addEventListener("input", debounce(() => {
  state.walks.q = $("walk-q").value;
  loadWalks();
}, 200));
$("walk-class").addEventListener("change", (ev) => {
  state.walks.headClass = ev.target.value;
  state.walks.selected = "";
  loadWalks();
});
$("walk-sort").addEventListener("change", (ev) => { state.walks.sort = ev.target.value; loadWalks(); });
$("walk-depth").addEventListener("change", (ev) => {
  state.walks.depth = Number(ev.target.value);
  loadWalks();
});
$("walk-back").addEventListener("change", (ev) => {
  state.walks.back = Number(ev.target.value);
  loadWalks();
});
$("walk-beam").addEventListener("change", (ev) => {
  state.walks.beam = Number(ev.target.value);
  loadWalks();
});
$("walk-all").addEventListener("change", (ev) => { state.walks.all = ev.target.checked; loadWalks(); });

// Both collapse toggles just trade vertical/horizontal room for the tree; remembered per browser
// so a reload does not silently re-expand them.
function applyCollapse(key, el, cls, closed) {
  const stored = localStorage.getItem(key);
  el.classList.toggle(cls, stored === null ? !!closed : stored === "1");
}
function bindCollapse(btnId, key, target, cls, closed) {
  const btn = $(btnId);
  applyCollapse(key, target, cls, closed);
  applyCollapse(key, btn, cls, closed);
  btn.addEventListener("click", () => {
    const now = !target.classList.contains(cls);
    target.classList.toggle(cls, now);
    btn.classList.toggle(cls, now);
    localStorage.setItem(key, now ? "1" : "0");
  });
}
bindCollapse("top-collapse", "collapse-top", $("header-top"), "collapsed");
bindCollapse("walkside-collapse", "collapse-walkside", $("walkwrap"), "collapsed");
// The root picker is 120 pills deep and pushes the tree off the first screen, so it starts folded
// away and stays however it was last left.
bindCollapse("roots-collapse", "collapse-roots", $("roots-panel"), "collapsed", true);

$("walk-zoom-out").addEventListener("click", () => setWalkZoom(state.walks.zoom / 1.2));
$("walk-zoom-in").addEventListener("click", () => setWalkZoom(state.walks.zoom * 1.2));
$("walk-zoom-reset").addEventListener("click", () => setWalkZoom(1));
setWalkZoom(Number(localStorage.getItem("walk-zoom")) || 1);

$("combine").addEventListener("click", startCombination);
$("measure").addEventListener("click", () => startMeasure(relations(), "structure"));
$("build").addEventListener("click", startBuild);
$("screen").addEventListener("click", () => {
  if (confirm("The popularity pass draws 400 chains and fetches their pageviews — about 8 minutes "
    + "on a cold cache, and it writes a row into data/screen_report.csv. Run it?")) {
    startMeasure(relations(), "screen");
  }
});

// One chain at a time server-side, so several clicks simply queue; each poller refreshes the view
// when its own chain lands.
async function startMeasure(chain, mode) {
  if (state.pending.has(chain)) return;
  state.pending.set(chain, { mode, elapsed: 0 });
  if (state.page === "walks" && state.walks.data) renderWalkNode(state.walks.data); else refresh();
  try {
    await api("/api/measure", { relations: chain, run: 1, mode });
    while (true) {
      // A popularity pass runs for minutes, so poll slowly and keep the elapsed clock honest.
      await new Promise((r) => setTimeout(r, mode === "screen" ? 5000 : 1500));
      const s = await api("/api/measure", { relations: chain });
      if (s.state !== "running") break;
      state.pending.set(chain, { mode, elapsed: s.elapsed });
      if (state.page === "walks" && state.walks.data) renderWalkNode(state.walks.data);
      // A leg other than the focused one can be measuring, so the shape board is redrawn whenever
      // the question has branched rather than only when this chain is the one in focus.
      else if (relations() === chain || state.legs.length > 1) renderJobStatus();
    }
  } finally {
    state.pending.delete(chain);
    // Re-read the page that asked, so a walk node picks up the pool it just paid for.
    loadPage();
  }
}

// The combination is keyed by the whole shape rather than by one chain, so it queues beside a leg's
// own measurement instead of colliding with it.
async function startCombination() {
  const key = combinationKey();
  if (state.pending.has(key)) return;
  const legs = legsParam();
  const combinator = state.combinator;
  state.pending.set(key, { mode: "combination", elapsed: 0 });
  renderCombination();
  try {
    await api("/api/parallel/measure", { legs, combinator, run: 1 });
    while (true) {
      await new Promise((r) => setTimeout(r, 1500));
      const s = await api("/api/parallel/measure", { legs, combinator });
      if (s.state !== "running") break;
      state.pending.set(key, { mode: "combination", elapsed: s.elapsed });
      if (combinationKey() === key) renderCombination();
    }
  } finally {
    state.pending.delete(key);
    loadPage();
  }
}

// --- the build tab: what a build would write, and what it wrote --------------
const BUILD_BLOCKERS = {
  rejected: "a structural gate refuses this chain",
  single_hop: "a one-hop chain composes nothing",
  slug_taken: "the slug already names another chain",
  provisional: "the templates are generated, not reviewed",
  exists: "a frozen pool is already there",
};

function renderBuild(info) {
  const pane = $("tab-build");
  pane.replaceChildren();
  if (!info) {
    pane.append(el("p", { class: "muted", text: "Compose a chain to see what building it writes." }));
    return;
  }
  if (info.error && !info.key) {
    pane.append(el("p", { class: "warn-box", text: info.error }));
    for (const key of info.choices || []) {
      pane.append(el("button", {
        class: "ghost tiny", type: "button", text: `build as ${key}`,
        onclick: () => { state.buildSpec = key; loadBuild(); },
      }));
    }
    return;
  }

  if (info.error) pane.append(el("p", { class: "warn-box bad", text: info.error }));
  const dl = el("dl", { class: "kv" });
  const add = (k, v) => { dl.append(el("dt", { text: k }), el("dd", { text: v })); };
  add("pool", info.key);
  add("writes", info.pool.path);
  add("spec", info.registered
    ? "the reviewed ChainSpec in comptail.data.chains"
    : "PROVISIONAL — generated by this app");
  if (info.pool.exists) {
    add("already there", `${compact(info.pool.items)} items · ${info.pool.modified.replace("T", " ")}`);
  }
  pane.append(dl);

  // The wording sits above the button, because reading it IS the review a generated template needs.
  pane.append(el("h3", { text: "the question it would ask" }));
  pane.append(el("p", { class: "q", text: info.question }));
  info.sub_questions.forEach((q, i) => pane.append(question(`hop ${i}`, q)));

  if (info.blockers.length) {
    pane.append(el("h3", { text: "before it runs" }));
    for (const b of info.blockers) {
      pane.append(el("div", { class: b.waiver ? "warn-box" : "warn-box bad" },
        el("b", { text: `${BUILD_BLOCKERS[b.reason] || b.reason}${b.waiver ? " — " : ". "}` }),
        document.createTextNode(b.waiver ? `${b.detail}; the confirm dialog waives it.` : b.detail)));
    }
  }
  if (info.choices && info.choices.length > 1) {
    pane.append(el("p", { class: "muted", text:
      `These relations are ${info.choices.length} pools, which differ by a head screen: `
      + `${info.choices.join(", ")}.` }));
  }

  const last = info.last;
  if (last && last.error) {
    pane.append(el("h3", { text: "last build" }), el("p", { class: "warn-box bad", text: last.error }));
  } else if (last && last.build) {
    renderBuildResult(pane, last.build);
  }
  pane.append(el("p", { class: "muted", text:
    `Items only — the popularity axis is a second pass: python -m comptail.freq.pvtable `
    + `--dataset ${info.key}.` }));
}

function renderBuildResult(pane, built) {
  pane.append(el("h3", { text: built.wrote ? "built" : "built nothing" }));
  const dl = el("dl", { class: "kv" });
  const add = (k, v) => { dl.append(el("dt", { text: k }), el("dd", { text: v })); };
  add("chain rows", compact(built.rows));
  add("heads", compact(built.heads));
  add("unambiguous gold", compact(built.gold));
  add("items written", compact(built.items));
  const cov = built.alias_coverage;
  const share = cov.entities ? cov.with_alias / cov.entities : 0;
  add("aliases", `${compact(cov.with_alias)} of ${compact(cov.entities)} entities · ${pct(share)}`);
  pane.append(dl);
  // Answer matching accepts an alias, so a pool built without them is scored more strictly than
  // one that has them.
  if (share < 0.5) {
    pane.append(el("div", { class: "warn-box" },
      el("b", { text: "Almost no aliases. " }),
      document.createTextNode(
        "The enumeration endpoint returned no skos:altLabel — a locally filtered QLever index "
        + "carries wdt: triples, labels and sitelinks only. Answer matching will be stricter on "
        + "this pool than on one built with aliases.")));
  }
  for (const screen of built.screens) {
    pane.append(el("p", { class: "muted", text: screen.note }));
  }
  for (const ex of built.examples) pane.append(question(ex.answer, ex.question));
}

async function loadBuild() {
  const mine = relations();
  const info = await api("/api/build", { relations: mine, spec: state.buildSpec });
  if (relations() !== mine) return;
  state.build = info;
  renderBuild(info);
  renderMeasureButton(state.detail);
}

// A build writes a dataset, so every waivable blocker is named in one dialog and waived only by
// the answer to it.
async function startBuild() {
  const chain = relations();
  const info = state.build;
  if (!info || info.error) return;
  const hard = info.blockers.filter((b) => !b.waiver);
  if (hard.length) {
    alert(`This chain cannot be built:\n\n${hard.map((b) => `• ${b.detail}`).join("\n")}`);
    return;
  }
  const waivers = info.blockers.map((b) => b.waiver);
  const lines = [
    `Build ${info.key} (${info.hops} hops) into ${info.pool.path}?`,
    "",
    `It asks: ${info.question}`,
    "",
    "This enumerates the WHOLE pool on QLever and runs every construction screen — minutes, not "
      + "seconds.",
  ];
  if (waivers.includes("confirm")) {
    lines.push("", "WARNING: these templates are generated and unreviewed. Read the question above "
      + "— a wording that varies across a pool confounds the effort ladder.");
  }
  if (waivers.includes("overwrite")) {
    lines.push("", `WARNING: it REPLACES the ${compact(info.pool.items)} items already at that `
      + "path.");
  }
  if (!confirm(lines.join("\n"))) return;

  state.pending.set(chain, { mode: "build", elapsed: 0 });
  refresh();
  try {
    const started = await api("/api/build", {
      relations: chain, spec: state.buildSpec, run: 1,
      confirm: waivers.includes("confirm") ? 1 : 0,
      overwrite: waivers.includes("overwrite") ? 1 : 0,
    });
    if (started.error) { alert(started.error); return; }
    while (true) {
      // A build enumerates a whole pool, so poll on the screener's slow cadence.
      await new Promise((r) => setTimeout(r, 5000));
      const s = await api("/api/build", { relations: chain, spec: state.buildSpec });
      if (s.state !== "running") break;
      state.pending.set(chain, { mode: "build", elapsed: s.elapsed });
      if (relations() === chain) renderJobStatus();
    }
  } finally {
    state.pending.delete(chain);
    refresh();
  }
}

function renderJobStatus() {
  // Past one leg the hero tile is the COMBINATION's number, not this chain's, so the clock would
  // overwrite a number about something else; the leg's own pool cell carries it instead.
  if (state.legs.length > 1) { renderLegs(); return; }
  const job = state.pending.get(relations());
  if (!job) return;
  const tile = document.querySelector(".tile.hero .value");
  if (tile) tile.textContent = `${clock(job.elapsed)}…`;
}

const clock = (s) => (s < 60 ? `${s}s` : `${Math.floor(s / 60)}m${String(s % 60).padStart(2, "0")}`);

$("direction").addEventListener("click", (ev) => {
  const dir = ev.target.dataset.dir;
  if (!dir) return;
  state.dir = dir;
  for (const b of $("direction").children) b.classList.toggle("on", b.dataset.dir === dir);
  refresh();
});

$("tabs").addEventListener("click", (ev) => {
  const tab = ev.target.dataset.tab;
  if (!tab) return;
  state.tab = tab;
  for (const b of $("tabs").children) b.classList.toggle("on", b.dataset.tab === tab);
  for (const p of document.querySelectorAll(".pane")) p.classList.toggle("on", p.id === `tab-${tab}`);
});

window.addEventListener("hashchange", () => {
  const current = route();
  readHash();
  if (route() === current) return;
  applyPage();
  loadPage();
});

(async function start() {
  readHash();
  applyPage();
  await loadProps();
  state.meta = await api("/api/meta");
  renderCalibration(state.meta);
  refresh();
  // Loaded whichever page is showing, since each board is a second read of the same server.
  if (state.page !== "chain") loadPage();
})();
