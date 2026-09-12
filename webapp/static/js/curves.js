// Accuracy against the generalized mean of a chain's node pageviews, one line per effort rung and
// a slider on p: the left stop is `min_path_freq`, p=0 is `pv_geomean`, the right stop is the max.
// Every number here is the package's -- the join, the binning and the Wilson bounds are computed in
// `analysis/curves.py`, so this page and `plots.py acc-vs-geomean` cannot drift.
import {
  $, api, debounce, details, el, kv, mountFooter, mountNav, pct, whole,
} from "./core.js";

// The two endpoints are the min and the max, i.e. p = -+infinity; the interior comes from the API.
// The condition select's extra option: both ladders at once, matching the server's own name.
const BOTH = "both";

const PRESETS = [
  { label: "min", p: -Infinity },
  { label: "harmonic", p: -1 },
  { label: "geometric", p: 0 },
  { label: "arithmetic", p: 1 },
  { label: "max", p: Infinity },
];

const state = {
  runs: [], measures: {}, grid: [], pi: 0,
  hops: 0, split: "", model: "", condition: "", measure: "full", bins: "decade",
  zeros: "include",
};

const currentP = () => state.grid[state.pi];
// The run is narrowed one select at a time -- length, then pool, then model -- since one combined
// list ran to fourteen lines of `8-hop | single_successor_album_... | Qwen/Qwen3.5-9B`.
const atHops = () => state.runs.filter((r) => r.hops === state.hops);
const atSplit = () => atHops().filter((r) => r.split === state.split);
const theRun = () => atSplit().find((r) => r.model_tag === state.model);

// The p grid: the interior by `step`, bracketed by the two infinite stops the axis limits are.
function buildGrid(p) {
  const grid = [-Infinity];
  const steps = Math.round((p.max - p.min) / p.step);
  for (let i = 0; i <= steps; i += 1) grid.push(Number((p.min + i * p.step).toFixed(2)));
  grid.push(Infinity);
  return grid;
}

function nearestIndex(p) {
  if (p === -Infinity) return 0;
  if (p === Infinity) return state.grid.length - 1;
  let best = 1;
  for (let i = 1; i < state.grid.length - 1; i += 1) {
    if (Math.abs(state.grid[i] - p) < Math.abs(state.grid[best] - p)) best = i;
  }
  return best;
}

// --- the chart ---------------------------------------------------------------
// Plotly is themed off the page's own custom properties, so the chart follows the browser's dark
// mode like everything else here rather than staying on a hardcoded white canvas.
function theme() {
  const css = getComputedStyle(document.body);
  const v = (name) => css.getPropertyValue(name).trim();
  return { ink: v("--ink"), muted: v("--muted"), rule: v("--rule"), surface: v("--surface") };
}

function draw(out) {
  const t = theme();
  const traces = out.series.filter((s) => s.points.length).map((s) => ({
    type: "scatter",
    mode: "lines+markers",
    name: s.label || s.effort,
    x: s.points.map((p) => p.x),
    y: s.points.map((p) => p.y),
    error_y: {
      type: "data", symmetric: false, visible: true, color: s.color, thickness: 1, width: 3,
      array: s.points.map((p) => Math.max(0, p.hi - p.y)),
      arrayminus: s.points.map((p) => Math.max(0, p.y - p.lo)),
    },
    line: { color: s.color, width: 2 },
    marker: { color: s.color, size: 7, symbol: s.marker || "circle" },
    customdata: s.points.map((p) => [p.k, p.n]),
    hovertemplate: `%{y:.1%} of %{customdata[1]} items<br>${out.p_label} %{x:,.0f}`
      + `<extra>${s.label || s.effort}</extra>`,
  }));
  const axis = { gridcolor: t.rule, zerolinecolor: t.rule, linecolor: t.rule, tickcolor: t.muted };
  const layout = {
    margin: { l: 62, r: 16, t: 16, b: 54 },
    paper_bgcolor: t.surface,
    plot_bgcolor: t.surface,
    font: { color: t.ink, size: 12 },
    hovermode: "closest",
    showlegend: true,
    legend: { orientation: "h", y: 1.08, x: 0, bgcolor: "rgba(0,0,0,0)" },
    xaxis: { ...axis, type: "log",
      title: { text: `${out.p_label} over the ${out.nodes} chain nodes` } },
    yaxis: { ...axis, range: [0, 1], tickformat: ".0%", title: { text: out.measure_label } },
  };
  // `react` rather than `newPlot`, so dragging the slider keeps whatever zoom is set.
  window.Plotly.react($("c-plot"), traces, layout,
    { responsive: true, displaylogo: false, displayModeBar: "hover" });
}

// --- the read-outs -----------------------------------------------------------
const tile = (label, value, foot) => el("div", { class: "tile" },
  el("div", { class: "t-label", text: label }),
  el("div", { class: "t-value", text: value }),
  el("div", { class: "t-foot", text: foot }));

function renderTiles(out) {
  const joined = out.series.length ? Math.max(...out.series.map((s) => s.items)) : 0;
  const slopes = out.series.map((s) => s.slope).filter((s) => typeof s === "number");
  const mean = slopes.length ? slopes.reduce((a, b) => a + b, 0) / slopes.length : NaN;
  const rho = out.spearman_vs_geomean;
  $("c-tiles").replaceChildren(
    tile("items joined", whole(joined), `of ${whole(out.pool_items)} on this axis`),
    tile("rho vs pv_geomean", typeof rho === "number" ? rho.toFixed(3) : "-",
      rho === 1 ? "this IS the geomean axis" : "how far p has reordered the pool"),
    tile("accuracy per decade", Number.isFinite(mean)
      ? `${mean >= 0 ? "+" : ""}${mean.toFixed(3)}` : "-",
      out.condition === BOTH ? "mean OLS slope over both ladders"
        : "mean OLS slope over the rungs"));
}

function binTable(out) {
  const head = el("tr", null,
    el("th", { text: "rung" }), el("th", { class: "num", text: "bin" }),
    el("th", { class: "num", text: "items" }), el("th", { class: "num", text: "correct" }),
    el("th", { class: "num", text: "rate" }), el("th", { class: "num", text: "95% CI" }));
  const body = el("tbody");
  for (const s of out.series) {
    for (const p of s.points) {
      body.append(el("tr", null,
        el("td", null, el("span", { class: "tag", text: s.effort })),
        el("td", { class: "num", text: `1e${(Math.log10(p.x)).toFixed(1)}` }),
        el("td", { class: "num", text: whole(p.n) }),
        el("td", { class: "num", text: whole(p.k) }),
        el("td", { class: "num", text: pct(p.y) }),
        el("td", { class: "num", text: `${pct(p.lo)} to ${pct(p.hi)}` })));
    }
  }
  return el("div", { class: "tablewrap" }, el("table", null, el("thead", null, head), body));
}

function renderDetail(out) {
  const rows = [
    ["axis", `${out.p_label} over ${out.axes.join(", ")}`],
    ["pool", `${whole(out.pool_items)} items, ${whole(out.zero_items)} of them carrying a`
      + " zero-pageview node"],
    ["bins", `${out.bins.length - 1} edges, drawn where a bin holds ${out.min_bin}+ items`],
    ["rungs", out.series.map((s) => `${s.effort} ${whole(s.items)}`).join(" | ")],
    ["dropped as sparse", out.series.map((s) => `${s.effort} ${whole(s.sparse)}`).join(" | ")],
  ];
  for (const note of out.notes || []) rows.push(["note", note]);
  $("c-detail").replaceChildren(el("section", { class: "panel" },
    details("per-bin counts and what this axis dropped", kv(rows), binTable(out))));
}

// --- the controls ------------------------------------------------------------
// Each select is refilled from the one above it and keeps its value where that value survives, so
// changing the model does not throw away the pool you were looking at.
function fill(sel, options, current) {
  sel.replaceChildren();
  for (const o of options) sel.append(el("option", { value: o.value, text: o.text }));
  const kept = options.some((o) => o.value === String(current)) ? String(current)
    : (options[0] || {}).value;
  sel.value = kept;
  return kept;
}

function fillRuns() {
  const lengths = [...new Set(state.runs.map((r) => r.hops))].sort((a, b) => a - b);
  state.hops = Number(fill($("c-hops"), lengths.map(
    (h) => ({ value: String(h), text: `${h} hops` })), state.hops));
  const pools = [...new Set(atHops().map((r) => r.split))];
  state.split = fill($("c-split"), pools.map((d) => ({ value: d, text: d })), state.split);
  state.model = fill($("c-model"), atSplit().map(
    (r) => ({ value: r.model_tag, text: r.model })), state.model);
}

function fillConditions() {
  const run = theRun();
  const conditions = run ? run.conditions : {};
  const names = Object.keys(conditions);
  const options = names.map((c) => ({ value: c, text: `${c} | ${conditions[c].join(", ")}` }));
  // Both ladders on one axis, which only means anything where the pool has been swept twice.
  if (names.length > 1) options.push({ value: BOTH, text: "both, on one axis" });
  state.condition = fill($("c-cond"), options, state.condition);
}

function fillMeasures() {
  const sel = $("c-measure");
  const menu = state.measures[state.split] || [];
  sel.replaceChildren();
  for (const m of menu) sel.append(el("option", { value: m.key, text: m.label }));
  if (!menu.some((m) => m.key === state.measure)) state.measure = "full";
  sel.value = state.measure;
}

function renderP() {
  const p = currentP();
  $("c-p").value = String(state.pi);
  const named = PRESETS.find((x) => x.p === p);
  $("c-plabel").textContent = Number.isFinite(p)
    ? `p = ${p.toFixed(1)}${named ? ` - ${named.label} mean` : ""}`
    : `p = ${p > 0 ? "+inf" : "-inf"} - ${p > 0 ? "maximum" : "minimum (min_path_freq)"}`;
  for (const b of $("c-presets").children) b.classList.toggle("on", Number(b.dataset.p) === p);
}

// --- loading -----------------------------------------------------------------
let seq = 0;

async function load() {
  const mine = ++seq;
  $("c-count").textContent = "loading...";
  const p = currentP();
  const out = await api("curves/series", {
    split: state.split, model: state.model, condition: state.condition,
    measure: state.measure, bins: state.bins, zeros: state.zeros,
    // An infinity has to travel as the `inf` python's own float() reads back.
    p: Number.isFinite(p) ? p : `${p > 0 ? "" : "-"}inf`,
  }).catch((e) => ({ error: String(e) }));
  if (seq !== mine) return;
  if (out.error) { $("c-count").textContent = out.error; return; }
  draw(out);
  renderTiles(out);
  renderDetail(out);
  // Two ladders on one axis are curves, not rungs -- there are only five of those per condition.
  const drawn = out.conditions.length > 1
    ? `${out.series.length} curves over ${out.conditions.length} ladders`
    : `${out.series.length} rungs`;
  $("c-count").textContent = `${out.hops}-hop ${out.split} | ${out.model} | ${out.condition}`
    + ` | ${drawn} | ${out.measure_label}`;
}

const slide = debounce(load, 120);

async function boot() {
  const index = await api("curves/runs", {}).catch((e) => ({ error: String(e), runs: [] }));
  if (index.error || !index.runs.length) {
    $("c-count").textContent = index.error || "no swept pool has a pageview table to join to";
    return;
  }
  state.runs = index.runs;
  state.measures = index.measures;
  state.grid = buildGrid(index.p);
  state.pi = nearestIndex(0);
  $("c-p").max = String(state.grid.length - 1);
  // Land on the most completely swept pool -- the most rungs over the most conditions -- rather
  // than the first or the deepest, since a pool with one rung has no ladder to read.
  const rungs = (r) => Object.values(r.conditions).reduce((n, e) => n + e.length, 0);
  const first = index.runs.reduce((best, r) => (rungs(r) > rungs(best) ? r : best), index.runs[0]);
  state.hops = first.hops;
  state.split = first.split;
  state.model = first.model_tag;
  [state.condition] = Object.keys(first.conditions);
  $("c-presets").replaceChildren(...PRESETS.map((preset) => el("button", {
    type: "button", "data-p": String(preset.p), text: preset.label,
    onclick: () => { state.pi = nearestIndex(preset.p); renderP(); load(); },
  })));
  fillRuns();
  fillConditions();
  fillMeasures();
  renderP();
  load();
}

mountNav("curves");
function pick(id, apply) {
  $(id).addEventListener("change", (e) => {
    apply(e.target.value);
    // Refill downwards from whatever changed, since a narrower choice may no longer exist.
    fillRuns();
    fillConditions();
    fillMeasures();
    load();
  });
}

pick("c-hops", (v) => { state.hops = Number(v); });
pick("c-split", (v) => { state.split = v; });
pick("c-model", (v) => { state.model = v; });
$("c-cond").addEventListener("change", (e) => { state.condition = e.target.value; load(); });
$("c-measure").addEventListener("change", (e) => { state.measure = e.target.value; load(); });
$("c-bins").addEventListener("change", (e) => { state.bins = e.target.value; load(); });
$("c-zeros").addEventListener("change", (e) => { state.zeros = e.target.value; load(); });
$("c-p").addEventListener("input", (e) => {
  state.pi = Number(e.target.value);
  renderP();
  slide();
});
// The chart is the one thing here painting its own background, so it re-themes with the OS.
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => load());
boot();
mountFooter();
