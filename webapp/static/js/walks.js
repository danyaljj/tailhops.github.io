// The paths real entities actually have, drawn as the prefix tree the mining built, with one board
// under it ranking the whole mined set. The per-level "drawn" boards are gone: they regrouped rows
// the tree and the board already show.
import {
  $, api, bar, compact, debounce, details, el, kv, mountFooter, mountNav, pct, progress, ratio,
  whole,
} from "./core.js";

const SVG_NS = "http://www.w3.org/2000/svg";
// One level per column, wide enough for a relation label; one leaf per row.
const WALK_COL = 232;
const WALK_ROW = 34;
const WALK_W = 186;
const WALK_H = 26;
// Left margin, wide enough that the leftmost column can still say what leads INTO it.
const WALK_PAD = 34;
const ZOOM_MIN = 0.3;
const ZOOM_MAX = 2.5;

const state = {
  root: [],
  headClass: "",
  sort: "answers",
  // The server's own defaults, so opening the page draws what `engine.walks` would.
  depth: 12,
  back: 2,
  beam: 6,
  all: false,
  q: "",
  selected: "",
  zoom: Number(localStorage.getItem("walk-zoom")) || 1,
  data: null,
  board: { sort: "hops", hops: 0, offset: 0 },
};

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

const HOPS = (n) => `${n} hops`;

// What each node shows on its face, which is whatever the ranking is reading.
const METRIC = {
  answers: (n) => compact(n.answers),
  projected: (n) => (n.projected ? (n.projection_floor ? "≥" : "~") + compact(n.projected) : "—"),
  paths: (n) => compact(n.paths),
  heads: (n) => compact(n.heads),
  support: (n) => compact(n.support),
  fanout: (n) => `${ratio(n.fanout)}×`,
};

function setRoot(pids) {
  state.root = pids;
  state.selected = "";
  state.board.offset = 0;
  location.hash = pids.join(">");
  load();
}

// --- the tree ----------------------------------------------------------------
// Laid out level by level: a leaf takes the next slot, a parent centres on its own. The lead-in
// hangs off the very same root in mirror image, in the columns to its left.
function layout(data) {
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
  const rootId = state.root.join(">");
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

function edge(from, to, link, top) {
  const x1 = walkX(from) + WALK_W;
  const y1 = walkY(from) + WALK_H / 2;
  const x2 = walkX(to);
  const y2 = walkY(to) + WALK_H / 2;
  const mid = x1 + (x2 - x1) / 2;
  const w = top > 0 ? 0.6 + 2.4 * (Math.log10(Math.max(link.support, 1)) / Math.log10(Math.max(top, 10))) : 1;
  return svgEl("path", {
    class: "wedge", d: `M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}`,
    "stroke-width": w.toFixed(2),
  });
}

function node(n, p, rootId) {
  const shown = n.hop.length > 24 ? `${n.hop.slice(0, 23)}…` : n.hop;
  const classes = ["wnode"];
  if (n.back) classes.push("lead");
  if (!n.kept) classes.push("dim");
  if (n.id === state.selected) classes.push("sel");
  if (n.terminal_dt) classes.push("literal");
  if (n.pool) classes.push("measured");
  const g = svgEl("g", {
    class: classes.join(" "), transform: `translate(${walkX(p)},${walkY(p)})`,
    onclick: () => select(n.id),
    ondblclick: () => setRoot(n.pids),
  },
    svgEl("rect", { width: WALK_W, height: WALK_H, rx: 6 }),
    svgEl("text", { class: "wlabel", x: 8, y: 17, text: shown }),
    svgEl("text", { class: "wnum", x: WALK_W - 8, y: 17, "text-anchor": "end",
      text: (METRIC[state.sort] || METRIC.answers)(n) }),
    svgEl("title", { text: `${n.labels.join(" › ")}\n${n.id}\n${compact(n.answers)} answers · `
      + `${compact(n.heads)} heads · ${ratio(n.fanout)} values per head`
      + (n.pool ? `\nmeasured pool ${compact(n.pool)}` : "")
      + (n.kept ? "" : "\nthe mining gates drop this path; it is drawn because a kept path runs "
        + "through it") }));
  // What the beam left out is said on the node, since a tree that just stopped would read as a leaf.
  if (!n.back && n.children > n.drawn) {
    g.append(svgEl("text", { class: "wmore", x: WALK_W + 6, y: 17,
      text: `+${compact(n.children - n.drawn)}`, onclick: () => setRoot(n.pids) },
      svgEl("title", { text: `${(n.children - n.drawn).toLocaleString()} more continuations — `
        + "click to walk from here" })));
  }
  const hidden = (n.leads_in || 0) - (n.drawn_before || 0);
  if (hidden > 0 && (n.back || n.id === rootId)) {
    g.append(svgEl("text", { class: "wmore lead", x: -6, y: 17, "text-anchor": "end",
      text: `+${compact(hidden)}` },
      svgEl("title", { text: `${hidden.toLocaleString()} more hops lead here — widen the beam or `
        + "the lead-in to draw them" })));
  }
  return g;
}

function renderGraph(data) {
  const box = $("walk-graph");
  box.replaceChildren();
  if (!data.nodes.length && !(data.before || []).length) {
    box.append(el("p", { class: "empty", text:
      "nothing mined below this root under these filters — try another head class, or include the "
      + "paths the gates drop" }));
    return;
  }
  const { pos, slots, rootId } = layout(data);
  const byId = new Map(data.nodes.map((n) => [n.id, n]));
  for (const n of data.before || []) byId.set(n.id, n);
  if (data.root) byId.set(rootId, { ...data.root, id: rootId });
  const cols = Math.max(...[...pos.values()].map((p) => p.x)) + 1;
  const wires = data.links.concat(data.before_links || []);
  const top = wires.reduce((m, l) => Math.max(m, l.support), 0);
  const width = WALK_PAD + 12 + cols * WALK_COL;
  const height = 24 + Math.max(slots, 1) * WALK_ROW;
  // The zoom scales the DRAWN size only; the viewBox stays the layout's own coordinates.
  const z = state.zoom;
  const svg = svgEl("svg", { class: "wgraph", width: Math.round(width * z),
    height: Math.round(height * z), viewBox: `0 0 ${width} ${height}` });
  const edges = svgEl("g", { class: "wedges" });
  for (const link of wires) {
    const from = pos.get(link.source);
    const to = pos.get(link.target);
    // The forest's root is a phantom nobody drew, which is what having no row here means.
    if (from && to && byId.has(link.source) && byId.has(link.target)) {
      edges.append(edge(from, to, link, top));
    }
  }
  svg.append(edges);
  for (const [id, p] of pos) {
    const n = byId.get(id);
    if (n) svg.append(node(n, p, rootId));
  }
  box.append(svg);
}

function setZoom(z) {
  state.zoom = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, Math.round(z * 100) / 100));
  localStorage.setItem("walk-zoom", String(state.zoom));
  $("walk-zoom-level").textContent = `${Math.round(state.zoom * 100)}%`;
  if (state.data) renderGraph(state.data);
}

// --- the side panel: four facts, and the rest behind a disclosure -------------
// The three entry counts are never merged: OBSERVED, PROJECTED and MEASURED are different
// instruments and only one of them is a count.
function entriesOf(n) {
  if (n.pool) return [whole(n.pool), "measured pool"];
  if (n.projected) {
    return [`${n.projection_floor ? "≥" : "~"}${compact(n.projected)}`,
            n.projection_floor ? "projected — a floor past the free levels" : "projected"];
  }
  return [whole(n.heads), "heads observed in the sample"];
}

function renderNode(n) {
  const box = $("walk-node");
  box.replaceChildren();
  if (!n) {
    box.append(el("p", { class: "muted", text: "click a node to read it" }));
    return;
  }
  const [entries, entryNote] = entriesOf(n);
  box.append(el("h3", { text: n.labels.join(" › ") }));
  box.append(el("p", { class: "hint mono", text: n.id }));
  box.append(kv([
    ["entries", entries, entryNote],
    ["distinct answers", whole(n.answers)],
    ["heads", `${whole(n.heads)} of ${whole(n.walked)} walked`],
    ["shape", `${n.n_hops} hops${n.terminal_dt ? ` · ${n.terminal_dt} terminal` : ""}`],
  ]));
  box.append(details("everything else the mining counted", kv([
    ["observations", whole(n.support)],
    ["values per head", ratio(n.fanout)],
    ["answers per head", ratio(n.answer_rate)],
    ["coverage", pct(n.head_rate)],
    ["walk beyond", `${whole(n.paths)} paths · ${whole(n.children)} continuations`],
    ["hops leading here", whole(n.leads_in)],
    ["head classes", whole(n.strata)],
    ["starts at", (n.origins || []).map((o) => o.label).join(" · ")],
    ["article join", n.sitelinks === "mixed" ? "mixed — counted both ways" : ""],
  ])));
  if (!n.kept) {
    box.append(el("p", { class: "warn", text:
      "The mining gates drop this path — it is drawn only because a path they keep runs through "
      + "it." }));
  }
  for (const key of n.built || []) box.append(el("span", { class: "tag ok", text: `built ${key}` }));
  box.append(el("div", { class: "acts" },
    el("button", { class: "ghost tiny", type: "button", text: "walk from here",
      onclick: () => setRoot(n.pids) }),
    el("button", { class: "ghost tiny", type: "button", text: "open in composer",
      onclick: () => { location.href = `/#${n.pids.join(">")}`; } })));
}

function select(id) {
  state.selected = id;
  const all = state.data
    ? [...state.data.nodes, ...(state.data.before || [])] : [];
  renderNode(all.find((n) => n.id === id) || null);
  if (state.data) renderGraph(state.data);
}

// --- the boards --------------------------------------------------------------
const BOARD_SORTS = [
  ["hops", "most hops first"], ["short", "fewest hops first"],
  ["answers", "most distinct answers"], ["projected", "most entries projected"],
  ["pool", "measured pool first"], ["heads", "most heads reached"],
  ["support", "most observations"], ["fanout", "closest to one value per head"],
  ["paths", "most walk beyond it"],
];

function pathCell(row) {
  return el("td", null, el("div", { class: "pathcell" },
    el("span", { text: row.labels.join(" › ") }),
    el("span", { class: "pids", text: row.id })));
}

// Projected is rendered muted and italic with a ~ or ≥, never in the colour a measurement gets.
function entriesCell(row) {
  const td = el("td", { class: "num" });
  if (row.pool) { td.textContent = whole(row.pool); return td; }
  if (row.projected) {
    td.append(el("span", { class: "est",
      title: "an estimate — each stratum's observed rate scaled by that class' enwiki extent",
      text: `${row.projection_floor ? "≥" : "~"}${compact(row.projected)}` }));
    return td;
  }
  td.textContent = "—";
  return td;
}

function noteCell(row, drawn) {
  const td = el("td");
  if (drawn && drawn.has(row.id)) td.append(el("span", { class: "tag", text: "in the tree" }));
  if (!row.kept) td.append(el("span", { class: "tag bad", text: "gated out" }));
  for (const key of row.built || []) td.append(el("span", { class: "tag ok", text: key }));
  return td;
}

function boardTable(rows, from, drawn) {
  const body = el("tbody");
  const top = rows.reduce((m, r) => Math.max(m, r.answers), 0);
  rows.forEach((row, i) => {
    const tr = el("tr", { onclick: () => renderNode(row), ondblclick: () => setRoot(row.pids) });
    tr.append(el("td", { class: "rank", text: String(from + i + 1) }));
    tr.append(el("td", { class: "num", text: String(row.n_hops) }));
    tr.append(pathCell(row));
    tr.append(el("td", { class: "num" }, el("div", { text: whole(row.answers) }),
                        bar(row.answers, top)));
    tr.append(entriesCell(row));
    tr.append(noteCell(row, drawn));
    body.append(tr);
  });
  return el("div", { class: "tablewrap" }, el("table", null,
    el("thead", null, el("tr", null,
      el("th", { class: "rank", text: "#" }), el("th", { class: "num", text: "hops" }),
      el("th", { text: "path" }), el("th", { class: "num", text: "answers" }),
      el("th", { class: "num", text: "entries" }), el("th", { text: "note" }))),
    body));
}

const pager = (label, offset, on) => {
  const btn = el("button", { class: "ghost tiny", type: "button", text: label,
    onclick: () => { state.board.offset = Math.max(0, offset); loadBoard(); } });
  if (!on) btn.setAttribute("disabled", "");
  return btn;
};

let boardSeq = 0;

async function loadBoard() {
  const mine = ++boardSeq;
  const data = await api("walks/board", {
    relations: state.root.join(">"), class: state.headClass, sort: state.board.sort,
    hops: state.board.hops, offset: state.board.offset, all: state.all ? 1 : 0, q: state.q,
  }).catch((e) => ({ error: String(e) }));
  if (mine !== boardSeq) return;
  renderBoard(data);
}

function renderBoard(data) {
  const box = $("walk-fullboard");
  box.replaceChildren();
  if (data.error) {
    box.append(el("section", { class: "panel" }, el("p", { class: "empty", text: data.error })));
    return;
  }
  const b = state.board;
  const last = data.offset + data.rows.length;
  const drawn = new Set((state.data ? state.data.nodes : []).map((n) => n.id));
  const sort = el("select", { onchange: (e) => { b.sort = e.target.value; b.offset = 0; loadBoard(); } },
    ...BOARD_SORTS.map(([value, label]) => el("option", { value, text: label })));
  sort.value = b.sort;
  const lengths = el("select", {
    onchange: (e) => { b.hops = Number(e.target.value); b.offset = 0; loadBoard(); },
  }, el("option", { value: "0", text: "every length" }),
    ...data.lengths.map((l) => el("option", { value: String(l.n_hops),
      text: `${HOPS(l.n_hops)} · ${compact(l.paths)}` })));
  lengths.value = String(b.hops);
  box.append(el("section", { class: "panel" },
    el("div", { class: "panel-head" },
      el("h2", { text: data.root ? "every mined walk under this root" : "every mined walk" }),
      el("span", { class: "hint", text: `${whole(data.total)} paths`
        + (data.rows.length ? ` · ${whole(data.offset + 1)}–${whole(last)}` : "") }),
      el("div", { class: "controls" }, sort, lengths,
        pager("‹ prev", data.offset - data.limit, data.offset > 0),
        pager("next ›", data.offset + data.limit, last < data.total))),
    data.rows.length
      ? boardTable(data.rows, data.offset, drawn)
      : el("p", { class: "empty", text:
        "nothing mined under this root at these filters — try another length, or include the "
        + "paths the gates drop" })));
}

// The lead-in keeps its own board, since it is the only place those paths appear at all.
function renderLeads(data) {
  const box = $("walk-leads");
  box.replaceChildren();
  const rows = data.before || [];
  if (!rows.length) return;
  box.append(el("section", { class: "panel" },
    el("div", { class: "panel-head" },
      el("h2", { text: "what leads here" }),
      el("span", { class: "hint", text:
        "each row is a longer mined path whose tail is this root; its counts are the whole "
        + "path's" })),
    boardTable(rows, 0, null)));
}

function renderRoots(data) {
  const box = $("walk-roots");
  box.replaceChildren();
  for (const r of data.roots || []) {
    box.append(el("span", {
      class: `chip${state.root.length === 1 && state.root[0] === r.pid ? " on" : ""}`,
      title: `${r.pid} · ${whole(r.paths)} mined paths`,
      text: `${r.label} · ${compact(r.paths)}`,
      onclick: () => setRoot([r.pid]),
    }));
  }
}

function renderCrumbs(data) {
  const box = $("walk-crumbs");
  box.replaceChildren();
  box.append(el("button", { type: "button", text: "the forest", onclick: () => setRoot([]) }));
  const labels = data.root ? data.root.labels : [];
  state.root.forEach((pid, i) => {
    box.append(el("span", { text: "›" }));
    box.append(el("button", { type: "button", text: labels[i] || pid,
      onclick: () => setRoot(state.root.slice(0, i + 1)) }));
  });
}

function renderClasses(data) {
  const sel = $("walk-class");
  if (sel.dataset.filled) return;
  sel.dataset.filled = "1";
  sel.append(el("option", { value: "", text: "every head class" }));
  for (const c of data.classes || []) {
    sel.append(el("option", { value: c.qid, text: `${c.label} · ${compact(c.rows)}` }));
  }
  sel.value = state.headClass;
}

// --- the index build, which is the page's own long job -----------------------
async function waitForIndex() {
  const box = $("walk-progress");
  let job = await api("walks/status", { start: 1 }).catch(() => ({ state: "done" }));
  if (job.state !== "running") { box.replaceChildren(); return; }
  while (job.state === "running") {
    box.replaceChildren(el("section", { class: "panel" },
      el("div", { class: "panel-head" },
        el("h2", { text: "indexing the mined walks" }),
        el("span", { class: "hint", text:
          "1.55M rows over eight part files, folded into the prefix tree once per server run" })),
      progress(job)));
    await new Promise((r) => setTimeout(r, 1200));
    job = await api("walks/status", {}).catch(() => ({ state: "done" }));
  }
  box.replaceChildren();
}

// --- load --------------------------------------------------------------------
let seq = 0;

async function load() {
  const mine = ++seq;
  $("walk-count").textContent = "reading the mined walks…";
  await waitForIndex();
  const data = await api("walks", {
    relations: state.root.join(">"), class: state.headClass, depth: state.depth,
    back: state.back, beam: state.beam, sort: state.sort, all: state.all ? 1 : 0, q: state.q,
  }).catch((e) => ({ error: String(e), nodes: [], links: [] }));
  if (seq !== mine) return;
  state.data = data;
  renderClasses(data);
  renderRoots(data);
  renderCrumbs(data);
  if (data.error) {
    $("walk-count").textContent = data.error;
    $("walk-graph").replaceChildren(el("p", { class: "empty", text: data.error }));
  } else {
    renderGraph(data);
    $("walk-count").textContent =
      `${whole(data.paths)} mined paths over ${whole(data.classes.length)} head classes · `
      + `${whole(data.nodes.length + (data.before || []).length)} drawn`
      + (data.truncated ? ` · ${whole(data.truncated)} trimmed by the beam` : "");
  }
  renderLeads(data);
  renderNode(null);
  loadBoard();
}

// --- wiring ------------------------------------------------------------------
function fill(id, values, current, label) {
  const sel = $(id);
  for (const v of values) sel.append(el("option", { value: String(v), text: label(v) }));
  sel.value = String(current);
}

function wire() {
  fill("walk-depth", [2, 3, 4, 6, 8, 12], state.depth, (v) => `${v} levels down`);
  fill("walk-back", [0, 1, 2, 3], state.back, (v) => (v ? `${v} level${v > 1 ? "s" : ""} of lead-in`
    : "no lead-in"));
  fill("walk-beam", [2, 3, 4, 6, 8, 12, 0], state.beam,
    (v) => (v ? `${v} children per node` : "every child"));
  $("walk-depth").addEventListener("change", (e) => { state.depth = Number(e.target.value); load(); });
  $("walk-back").addEventListener("change", (e) => { state.back = Number(e.target.value); load(); });
  $("walk-beam").addEventListener("change", (e) => { state.beam = Number(e.target.value); load(); });
  $("walk-sort").addEventListener("change", (e) => { state.sort = e.target.value; load(); });
  $("walk-class").addEventListener("change", (e) => { state.headClass = e.target.value; load(); });
  $("walk-all").addEventListener("change", (e) => { state.all = e.target.checked; load(); });
  $("walk-q").addEventListener("input", debounce((e) => { state.q = e.target.value; load(); }, 250));
  $("walk-zoom-in").addEventListener("click", () => setZoom(state.zoom * 1.25));
  $("walk-zoom-out").addEventListener("click", () => setZoom(state.zoom / 1.25));
  $("walk-zoom-reset").addEventListener("click", () => setZoom(1));
  const roots = $("roots-panel");
  const btn = $("roots-collapse");
  let folded = localStorage.getItem("walk-roots-folded") !== "0";
  const applyFold = () => {
    roots.classList.toggle("folded", folded);
    btn.textContent = folded ? "▸" : "▾";
  };
  applyFold();
  btn.addEventListener("click", () => {
    folded = !folded;
    localStorage.setItem("walk-roots-folded", folded ? "1" : "0");
    applyFold();
  });
  window.addEventListener("hashchange", () => { readHash(); load(); });
}

function readHash() {
  const raw = decodeURIComponent(location.hash.slice(1)).replace(/^:/, "");
  state.root = raw.split(">").map((p) => p.trim()).filter(Boolean);
}

mountNav("walks");
wire();
readHash();
setZoom(state.zoom);
load();
mountFooter();
