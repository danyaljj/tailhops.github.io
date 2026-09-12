// The composer: build a chain hop by hop, read the three numbers that decide it, and build the
// pool. This is the page every new templated split comes from.
import {
  $, api, bar, compact, debounce, details, el, kv, moreColumns, mountFooter, mountNav,
  progress, pct, whole,
} from "./core.js";

const state = {
  chain: [],
  props: new Map(),
  detail: null,
  build: null,
  buildSpec: "",
  dir: "next",
  rejected: false,
  rankQ: "",
  propQ: "",
  more: () => false,
  job: null,
  tab: "question",
};

const relations = () => state.chain.join(">");

function remember(rows) {
  for (const r of rows) if (r.pid) state.props.set(r.pid, r.label || r.pid);
}

const labelOf = (pid) => state.props.get(pid) || pid;

function setChain(pids) {
  state.chain = pids;
  state.buildSpec = "";
  location.hash = pids.join(">");
  refresh();
}

// --- the chain bar -----------------------------------------------------------
function renderChain() {
  const box = $("chain");
  box.replaceChildren();
  if (!state.chain.length) {
    box.append(el("span", { class: "muted",
      text: "pick a relation on the left to start a chain" }));
    return;
  }
  state.chain.forEach((pid, i) => {
    if (i) box.append(el("span", { class: "arrow", text: "›" }));
    box.append(el("span", { class: "node" },
      el("span", { text: labelOf(pid) }),
      el("span", { class: "pid", text: pid }),
      el("button", { type: "button", text: "✕", title: "drop this hop",
        onclick: () => setChain(state.chain.filter((_, j) => j !== i)) })));
  });
}

function renderVerdict(detail) {
  const v = $("verdict");
  const s = detail && detail.skeleton;
  if (!s) { v.className = "verdict"; v.textContent = ""; return; }
  const built = (detail.known || []).filter((k) => k.built);
  if (s.reject) {
    // A reject is the property table's PRIOR, and the estimate behind it runs low — so the verdict
    // names it and the measure button stays, rather than the page treating it as a wall.
    v.className = "verdict bad";
    v.textContent = `the prior refuses this · ${s.reject} · measure it to find out`;
  } else if (built.length) {
    v.className = "verdict ok";
    v.textContent = `viable · already built as ${built.map((k) => k.key).join(", ")}`;
  } else {
    v.className = "verdict ok";
    v.textContent = "viable skeleton";
  }
}

// --- three tiles, and each one is a decision ---------------------------------
const tile = (label, value, foot, cls) => el("div", { class: `tile${cls ? ` ${cls}` : ""}` },
  el("div", { class: "t-label", text: label }),
  el("div", { class: "t-value", text: value }),
  foot ? el("div", { class: "t-foot", text: foot }) : null);

function renderTiles(detail) {
  const box = $("tiles");
  const more = $("chain-details");
  box.replaceChildren();
  more.replaceChildren();
  if (!detail || detail.error) return;
  const m = detail.measured;
  const s = detail.skeleton;

  if (!m || m.error) {
    box.append(tile("measured pool", m && m.error ? "failed" : "not measured",
      m && m.error ? m.error : "the four structural queries decide it — 10-35s",
      m && m.error ? "bad" : null));
    // Nothing on an unmeasured chain is a count except the per-property ones, so they are the
    // whole of its disclosure rather than a second row of tiles.
    more.append(details("what the properties alone say", kv([
      ["head usage", whole(s.head_rows)],
      ["weakest single-valued share", pct(s.single_min)],
      ["weakest article rate", pct(s.sitelink_min)],
      ["thinnest value axis", whole(s.min_objects)],
    ])));
    return;
  }

  const gates = m.flags || [];
  box.append(
    tile("measured pool", whole(m.pool), `${whole(m.rows)} chain rows`),
    tile("distinct answers", whole(m.answers),
      m.answers && m.answers < 50 ? "thin: a guessing floor" : "",
      m.answers && m.answers < 50 ? "bad" : null),
    tile("gates", gates.length ? gates.join(", ") : "all clear",
      gates.length ? "read it before building" : "bridge spread and head labels are fine",
      gates.length ? "bad" : "good"));

  more.append(details("the full measurement", kv([
    ["heads before the gold rule", whole(m.heads)],
    ["distinct bridges", whole(m.bridges)],
    ["top-5 bridge share", pct(m.top5_bridge_share)],
    ["colliding head labels", pct(m.colliding_head_frac)],
    ["top-1 answer share", pct(m.top1_answer_share)],
    ["answer entropy", m.answer_entropy ? `${m.answer_entropy.toFixed(2)} bits` : "—"],
    ["measured", `${(m.measured_at || "").replace("T", " ")} in ${m.seconds ? m.seconds.toFixed(1) : "?"}s`],
  ]), screenedBlock(detail), classesBlock()));
}

function screenedBlock(detail) {
  const known = (detail.known || []).filter((k) => k.screened);
  if (!known.length) return null;
  const box = el("div", null, el("h3", { text: "screened" }));
  for (const k of known) {
    box.append(el("p", { class: "hint", text:
      `${k.key} · ${k.per_cell ? `${Math.round(k.per_cell).toLocaleString()}/cell` : "no per-cell"}`
      + ` · ${k.failures && k.failures.length ? k.failures.join(", ") : "passed every gate"}` }));
  }
  return box;
}

// The head-class distribution: the first thing to check when one skeleton is really several pools.
function classesBlock() {
  const box = el("div", { id: "classes" }, el("h3", { text: "head classes" }),
    el("p", { class: "hint", text: "loading…" }));
  if (!state.chain.length) return null;
  const pid = state.chain[0];
  api("property", { pid }).then((data) => {
    box.replaceChildren(el("h3", { text: "head classes" }));
    if (!data || !data.subj_classes) return;
    box.append(el("p", { class: "hint", text:
      `What ${pid} attaches to — a heterogeneous head means this one skeleton is several pools.` }));
    for (const c of data.subj_classes.slice(0, 8)) {
      box.append(el("div", { class: "classrow" },
        el("span", { text: c.label || c.qid }),
        el("span", { class: "num", text: pct(c.share) })));
    }
  }).catch(() => { box.replaceChildren(); });
  return box;
}

// --- the buttons and the job bar ---------------------------------------------
function renderButtons(detail) {
  // Measuring is the only thing that overrules the estimate, so a rejected chain is exactly what
  // the button is for; what a build may do about the reject is the build dialog's business.
  const usable = !!(detail && detail.skeleton);
  const m = detail && detail.measured;
  const job = state.job;
  const btn = $("measure");
  const scr = $("screen");
  btn.hidden = scr.hidden = !usable;
  btn.disabled = scr.disabled = !!job;
  btn.textContent = m && !m.error ? "re-measure" : (m && m.error ? "measure again" : "measure");
  btn.title = "The screener's four structural queries — 10-35s, no pageviews.";
  scr.textContent = "screen";
  scr.title = "The full screener pass: 400 sampled chains and their pageviews, then the per-cell "
    + "projection. Writes a row into data/screen_report.csv.";

  const build = $("build");
  const info = state.build && state.build.key ? state.build : null;
  build.hidden = !usable;
  build.disabled = !!job || !info;
  build.textContent = info && info.pool.exists ? "rebuild the pool" : "build the pool";
  build.title = info
    ? `Enumerates every chain on QLever, runs every construction screen and freezes the pool at `
      + `${info.pool.path} — the same run as python -m comptail.data.chains --spec ${info.key}.`
    : "This chain resolves to no single spec — see the build tab.";

  const jobBox = $("job");
  jobBox.replaceChildren();
  const p = progress(job);
  if (p) jobBox.append(p);
}

// --- the ranked continuations ------------------------------------------------
const COLS = [
  { key: "n", label: "#", always: true },
  { key: "hop", label: "hop", always: true },
  { key: "pool", label: "pool", always: true },
  { key: "values", label: "values", always: true },
  { key: "reach", label: "reach" },
  { key: "single", label: "single" },
  { key: "article", label: "article" },
  { key: "note", label: "note", always: true },
];

function renderRankHead() {
  const tr = $("rank-head");
  tr.replaceChildren();
  for (const c of COLS) {
    if (!c.always && !state.more()) continue;
    tr.append(el("th", { class: c.key === "n" ? "rank" : "", text: c.label }));
  }
}

function poolCell(row) {
  const td = el("td", { class: "num" });
  if (typeof row.measured === "number") {
    td.append(el("div", { text: whole(row.measured) }));
    return td;
  }
  const pids = state.dir === "next" ? [...state.chain, row.pid] : [row.pid, ...state.chain];
  td.append(el("button", {
    class: "ghost tiny", type: "button", text: "measure",
    title: "Four structural queries against QLever — 10-35s.",
    onclick: (ev) => { ev.stopPropagation(); runJob(pids.join(">"), "structure"); },
  }));
  return td;
}

function noteCell(row) {
  const td = el("td");
  if (row.reject) td.append(el("span", { class: "tag bad", text: row.reject }));
  for (const k of row.known || []) {
    td.append(el("span", { class: "tag", text: k.built ? `built ${k.key}` : k.key }));
  }
  if (row.terminal_literal) td.append(el("span", { class: "tag", text: "literal terminal" }));
  return td;
}

function renderRank(rows) {
  const body = $("rank-rows");
  body.replaceChildren();
  renderRankHead();
  remember(rows);
  if (!rows.length) {
    body.append(el("tr", null, el("td", { colspan: 8, class: "empty", text:
      state.chain.length ? "nothing composes onto this chain under these filters"
        : "pick a relation to see what composes onto it" })));
    return;
  }
  const top = rows.reduce((m, r) => Math.max(m, r.measured || 0), 0);
  rows.forEach((row, i) => {
    const pids = state.dir === "next" ? [...state.chain, row.pid] : [row.pid, ...state.chain];
    const tr = el("tr", { onclick: () => setChain(pids) });
    tr.append(el("td", { class: "rank", text: String(i + 1) }));
    tr.append(el("td", null, el("div", { class: "hop" },
      el("span", { text: row.label }), el("span", { class: "pid", text: row.pid }))));
    const pool = poolCell(row);
    if (typeof row.measured === "number") pool.append(bar(row.measured, top));
    tr.append(pool);
    tr.append(el("td", { class: "num", text: whole(row.n_objects) }));
    if (state.more()) {
      tr.append(el("td", { class: "num", text: pct(row.reach) }));
      tr.append(el("td", { class: "num", text: pct(row.single_frac) }));
      tr.append(el("td", { class: "num", text: pct(row.obj_sitelink_frac) }));
    }
    tr.append(noteCell(row));
    body.append(tr);
  });
}

// --- the properties panel ----------------------------------------------------
function renderProps(data) {
  const rows = data.rows || [];
  remember(rows);
  const box = $("prop-rows");
  box.replaceChildren();
  const hidden = data.unaskable_hidden
    ? ` · ${data.unaskable_hidden.toLocaleString()} unaskable hidden` : "";
  const shown = rows.length < data.matched
    ? `${rows.length} of ${data.matched.toLocaleString()}` : `${data.matched.toLocaleString()}`;
  $("props-count").textContent = `${shown} shown${hidden}`;
  for (const p of rows) {
    box.append(el("div", {
      class: "prow",
      title: `${whole(p.n_rows)} rows · ${whole(p.n_objects)} values · single ${pct(p.single_frac)}`
        + (p.flags && p.flags.length ? ` · ${p.flags.join(", ")}` : ""),
      onclick: () => setChain(state.dir === "next" ? [...state.chain, p.pid]
        : [p.pid, ...state.chain]),
    },
      el("span", { text: p.label }), el("span", { class: "pid", text: p.pid })));
  }
  if (rows.length < data.matched) {
    box.append(el("button", {
      class: "ghost tiny", type: "button",
      text: `show all ${data.matched.toLocaleString()}`,
      onclick: () => loadProps(0),
    }));
  }
}

// --- the question tab --------------------------------------------------------
const question = (role, text) => el("p", { class: "q" },
  el("span", { class: "role", text: role }), el("span", { class: "text", text: ` ${text}` }));

const copyButton = (source) => el("button", {
  class: "ghost tiny", type: "button", text: "copy",
  onclick: (ev) => {
    navigator.clipboard.writeText(source);
    ev.target.textContent = "copied";
    setTimeout(() => { ev.target.textContent = "copy"; }, 1200);
  },
});

function provisionalNote(generic) {
  return el("div", { class: "warnbox" }, el("b", { text: "PROVISIONAL. " }),
    document.createTextNode(generic.length
      ? `${generic.join(", ")} ${generic.length > 1 ? "have" : "has"} no hand-written phrasing, so `
        + "this wording is the generic frame. Screen on it if you like; never build a pool on it "
        + "unreviewed."
      : "Every hop here has a hand-written phrasing, but the wording is still generated — review "
        + "it before a pool is built, since a varying surface confounds the effort ladder."));
}

function renderQuestion(spec) {
  const pane = $("tab-question");
  pane.replaceChildren();
  if (!spec || spec.error) {
    pane.append(el("p", { class: "muted", text: "compose a chain to generate its question" }));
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
  pane.append(details("as a ChainSpec",
    el("pre", { class: "src mono", text: spec.source }), copyButton(spec.source)));
}

// --- the build tab -----------------------------------------------------------
const BUILD_BLOCKERS = {
  rejected: "the property table's prior refuses this chain",
  single_hop: "a one-hop chain composes nothing",
  slug_taken: "the slug already names another chain",
  provisional: "the templates are generated, not reviewed",
  exists: "a frozen pool is already there",
};

function renderBuild(info) {
  const pane = $("tab-build");
  pane.replaceChildren();
  if (!info) {
    pane.append(el("p", { class: "muted", text: "compose a chain to see what building it writes" }));
    return;
  }
  if (info.error && !info.key) {
    pane.append(el("p", { class: "warnbox", text: info.error }));
    for (const key of info.choices || []) {
      pane.append(el("button", { class: "ghost tiny", type: "button", text: `build as ${key}`,
        onclick: () => { state.buildSpec = key; loadBuild(); } }));
    }
    return;
  }
  if (info.error) pane.append(el("p", { class: "badbox", text: info.error }));
  pane.append(kv([
    ["pool", info.key],
    ["writes", info.pool.path],
    ["spec", info.registered ? "the reviewed ChainSpec in comptail.data.chains"
      : "PROVISIONAL — generated by this app"],
    ["already there", info.pool.exists
      ? `${compact(info.pool.items)} items · ${info.pool.modified.replace("T", " ")}` : ""],
  ]));
  // The wording sits above the button, because reading it IS the review a generated template needs.
  pane.append(el("h3", { text: "the question it would ask" }));
  pane.append(el("p", { class: "q", text: info.question }));
  info.sub_questions.forEach((q, i) => pane.append(question(`hop ${i}`, q)));

  for (const b of info.blockers || []) {
    pane.append(el("div", { class: b.waiver ? "warnbox" : "badbox" },
      el("b", { text: `${BUILD_BLOCKERS[b.reason] || b.reason}${b.waiver ? " — " : ". "}` }),
      document.createTextNode(b.waiver ? `${b.detail}; the confirm dialog waives it.` : b.detail)));
  }
  const last = info.last;
  if (last && last.error) {
    pane.append(el("h3", { text: "last build" }), el("p", { class: "badbox", text: last.error }));
  } else if (last && last.build) {
    renderBuildResult(pane, last.build);
  }
}

function renderBuildResult(pane, built) {
  pane.append(el("h3", { text: built.wrote ? "built" : "built nothing" }));
  const cov = built.alias_coverage;
  const share = cov.entities ? cov.with_alias / cov.entities : 0;
  pane.append(kv([
    ["items written", whole(built.items)],
    ["chain rows", whole(built.rows)],
    ["aliases", `${compact(cov.with_alias)} of ${compact(cov.entities)} · ${pct(share)}`],
  ]));
  // The popularity axis is the second half of what a sweep needs, so its state is never implicit.
  const miss = built.freq_missing || { titles: 0, of: 0, examples: [] };
  if (built.freq_status === "ok") {
    pane.append(el("div", { class: "okbox", text:
      `popularity table written — ${whole(built.freq_rows)} rows. This pool is ready to sweep.` }));
  } else if (built.freq_status === "ok_with_zeros") {
    pane.append(el("div", { class: "warnbox", text:
      `popularity table written — ${whole(built.freq_rows)} rows, with ${whole(miss.titles)} of `
      + `${whole(miss.of)} titles counted as zero because the local dump never saw them. Read `
      + "those items as their own stratum (pv_node0 == 0), never as ordinary tail." }));
  } else if (built.freq_status === "missing") {
    pane.append(el("div", { class: "warnbox" },
      el("b", { text: "Items written; the popularity axis is NOT. " }),
      document.createTextNode(
        `${miss.titles.toLocaleString()} of ${miss.of.toLocaleString()} titles are not in the `
        + `local pageview cache under the ${built.freq_axis.agent} agent`
        + (miss.examples.length ? ` (${miss.examples.join(", ")})` : "")
        + ". Nothing here reaches the network, so there are two ways on: point the axis at another "
        + `agent set the dump holds${built.freq_axis.other_agents.length
          ? ` (${built.freq_axis.other_agents.join(", ")})` : ""} with COMPTAIL_PAGEVIEWS_AGENT and `
        + `run ${built.freq_fix}, or count them as zero — the dump is complete over its window, so `
        + "a title missing from it had no traffic in that window."),
      el("div", { class: "acts" }, el("button", {
        class: "ghost tiny", type: "button",
        text: `rebuild, counting the ${whole(miss.titles)} as zero`,
        onclick: () => runJob(relations(), "build", { zero_missing: 1 }),
      }))));
  }
  if (share < 0.5) {
    pane.append(el("div", { class: "warnbox" }, el("b", { text: "Almost no aliases. " }),
      document.createTextNode(
        "The enumeration endpoint returned no skos:altLabel — a locally filtered QLever index "
        + "carries wdt: triples, labels and sitelinks only. Answer matching will be stricter on "
        + "this pool than on one built with aliases.")));
  }
  pane.append(details("what each screen removed",
    ...built.screens.map((s) => el("p", { class: "hint", text: s.note })),
    ...built.examples.map((ex) => question(ex.answer, ex.question))));
}

async function loadBuild() {
  const mine = relations();
  if (!mine) { renderBuild(null); return; }
  const info = await api("build", { relations: mine, spec: state.buildSpec });
  if (relations() !== mine) return;
  state.build = info;
  renderBuild(info);
  renderButtons(state.detail);
}

// --- jobs: one poller, one bar -----------------------------------------------
const POLL_MS = { structure: 1500, screen: 4000, build: 5000 };

async function runJob(chain, mode, extra) {
  const route = mode === "build" ? "build" : "measure";
  const params = { relations: chain, mode, ...(extra || {}) };
  if (mode === "build") {
    const waivers = buildWaivers();
    if (waivers === null) return;
    Object.assign(params, waivers);
  }
  let started;
  try {
    started = await api(route, { ...params, run: 1, spec: state.buildSpec });
  } catch (err) { alert(String(err)); return; }
  if (started.error) { alert(started.error); return; }
  state.job = started;
  renderButtons(state.detail);
  while (true) {
    await new Promise((r) => setTimeout(r, POLL_MS[mode] || 2000));
    let s;
    try {
      s = await api(route, { relations: chain, spec: state.buildSpec });
    } catch (err) { break; }
    if (s.state !== "running") break;
    state.job = s;
    renderButtons(state.detail);
  }
  state.job = null;
  refresh();
}

// A build writes a split, so every waivable blocker is named in one dialog and waived only by
// the answer to it.
function buildWaivers() {
  const info = state.build;
  if (!info || !info.key) return null;
  const hard = (info.blockers || []).filter((b) => !b.waiver);
  if (hard.length) {
    alert(`This chain cannot be built:\n\n${hard.map((b) => `• ${b.detail}`).join("\n")}`);
    return null;
  }
  const waivers = (info.blockers || []).map((b) => b.waiver);
  const lines = [
    `Build ${info.key} (${info.hops} hops) into ${info.pool.path}?`, "",
    `It asks: ${info.question}`, "",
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
  if (waivers.includes("unviable")) {
    const why = (info.blockers || []).find((b) => b.waiver === "unviable");
    lines.push("", `WARNING: ${why ? why.detail : "the estimate refuses this chain"}. The estimate `
      + "runs 3.6x-75x low in general and ~2,000x low on human-to-human chains, so it is a prior "
      + "and not a count — but measure the chain first if you have not, since a build enumerates "
      + "the whole pool either way.");
  }
  if (!confirm(lines.join("\n"))) return null;
  return { confirm: waivers.includes("confirm") ? 1 : 0,
           overwrite: waivers.includes("overwrite") ? 1 : 0,
           unviable: waivers.includes("unviable") ? 1 : 0 };
}

// --- refresh -----------------------------------------------------------------
let seq = 0;

async function refresh() {
  const mine = ++seq;
  renderChain();
  if (!state.chain.length) {
    state.detail = state.build = null;
    renderTiles(null); renderVerdict(null); renderButtons(null); renderQuestion(null);
    renderBuild(null); renderRank([]);
    return;
  }
  const params = { relations: relations(), rejected: state.rejected ? 1 : 0, q: state.rankQ };
  const [detail, ranked, spec] = await Promise.all([
    api("chain", { relations: relations() }).catch((e) => ({ error: String(e) })),
    api(state.dir === "next" ? "next" : "prev", params).catch(() => ({ rows: [] })),
    api("spec", { relations: relations() }).catch((e) => ({ error: String(e) })),
  ]);
  if (seq !== mine) return;
  state.detail = detail;
  renderVerdict(detail);
  renderTiles(detail);
  renderRank(ranked.rows || []);
  renderQuestion(spec);
  renderButtons(detail);
  loadBuild();
}

async function loadProps(limit) {
  const data = await api("properties", { q: state.propQ, limit: limit === 0 ? 0 : 200 })
    .catch(() => ({ rows: [], matched: 0 }));
  renderProps(data);
}

// --- wiring ------------------------------------------------------------------
function readHash() {
  const raw = decodeURIComponent(location.hash.slice(1));
  state.chain = raw.split(">").map((p) => p.trim()).filter(Boolean);
}

function wire() {
  $("clear").addEventListener("click", () => setChain([]));
  $("measure").addEventListener("click", () => runJob(relations(), "structure"));
  $("screen").addEventListener("click", () => {
    if (confirm("The full screener pass samples 400 chains and reads their pageviews out of the "
      + "local cache — about 8 minutes cold, 85 seconds warm. Run it?")) {
      runJob(relations(), "screen");
    }
  });
  $("build").addEventListener("click", () => runJob(relations(), "build"));
  $("show-rejected").addEventListener("change", (e) => {
    state.rejected = e.target.checked; refresh();
  });
  for (const b of document.querySelectorAll("#direction button")) {
    b.addEventListener("click", () => {
      state.dir = b.dataset.dir;
      for (const o of document.querySelectorAll("#direction button")) o.classList.toggle("on", o === b);
      $("rank-title").textContent = state.dir === "next" ? "continuations" : "what leads in";
      refresh();
    });
  }
  for (const b of document.querySelectorAll("#tabs button")) {
    b.addEventListener("click", () => {
      state.tab = b.dataset.tab;
      for (const o of document.querySelectorAll("#tabs button")) o.classList.toggle("on", o === b);
      $("tab-question").hidden = state.tab !== "question";
      $("tab-build").hidden = state.tab !== "build";
    });
  }
  $("rank-q").addEventListener("input", debounce((e) => {
    state.rankQ = e.target.value; refresh();
  }, 220));
  $("prop-q").addEventListener("input", debounce((e) => {
    state.propQ = e.target.value; loadProps();
  }, 220));
  window.addEventListener("hashchange", () => { readHash(); refresh(); });
}

mountNav("compose");
state.more = moreColumns("rank", refresh);
wire();
readHash();
refresh();
loadProps();
mountFooter();
