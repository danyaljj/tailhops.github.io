
{
const DATA = "data/";
const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const SUP = {0:"⁰",1:"¹",2:"²",3:"³",4:"⁴",5:"⁵",6:"⁶",7:"⁷",8:"⁸",9:"⁹"};
const dec = d => `10${SUP[d]}–10${SUP[d+1]}`;
const DECS = [2,3,4,5,6,7], HOPS = [2,3,4,5,6,7,8,9,10,11,12];
const bins = ["100","1k","10k","100k","1M","10M","100M"];
const fmt = n => n >= 1e6 ? (n/1e6).toFixed(n >= 1e7 ? 0 : 1) + "M" : n >= 1e3 ? (n/1e3).toFixed(n >= 1e4 ? 0 : 1) + "k" : String(n);
// Keep precision in the data and format counts only at display time.
const compactCounts = document.currentScript.hasAttribute("data-compact-counts");
const shortCount = new Intl.NumberFormat("en-US", {notation:"compact", maximumFractionDigits:1});
const fmtCount = n => compactCounts ? shortCount.format(n).replace("K", "k") : n.toLocaleString("en-US");
const fmtCaption = text => compactCounts ? text.replace(/\b\d{1,3}(?:,\d{3})+\b/g, digits => fmtCount(Number(digits.replaceAll(",", "")))) : text;
// Blue scale for the accuracy map and entity pageviews.
const RAMP = ["#d8ecff","#a6d1f5","#68ace5","#3987ca","#165fa6","#002d72","#061b45"];
const INK = [0,0,0], PAPER = [255,255,255];
const hex = h => [1,3,5].map(i => parseInt(h.slice(i,i+2),16));
const lum = c => { const f = v => { v /= 255; return v <= 0.03928 ? v/12.92 : ((v+0.055)/1.055) ** 2.4; }; return 0.2126*f(c[0]) + 0.7152*f(c[1]) + 0.0722*f(c[2]); };
const ratio = (a, b) => { const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05); };
function ramp(t) {
  t = Math.max(0, Math.min(1, t)) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(t)), f = t - i, a = hex(RAMP[i]), b = hex(RAMP[i+1]);
  const c = a.map((v, k) => Math.round(v + (b[k] - v) * f));
  return {bg: `rgb(${c})`, fg: ratio(c, INK) >= ratio(c, PAPER) ? "#000" : "#fff"};
}
// Ranks are zero-based within a depth and across the full corpus, respectively.
// For equal pv_geomean scores use the first tied rank. Only the curve is sampled.
const linkedPlot = $("#explore #rank-plot");
let rankData, rankPage = [], plottedDepth = 2;
const rankOf = (r, h) => rankData.ranks[r.id][h ? 0 : 1];
const questionTag = i => 'Q<sub>' + (i+1) + '</sub>';
const scoreLabel = r => fmtCount(Math.round(r.pv)) + " views";

function spreadQuestions(rows, h) {
  // A release file is grouped by decade. Interleave ranges so the first
  // page, and subsequent pages, show questions across the distribution.
  const ranked = rows.slice().sort((a,b) => rankOf(a,h) - rankOf(b,h));
  const chosen = new Set();
  if (h === 2 && rows.length === Q[2].length) {
    // Same question structure, four different popularity levels.
    for (const id of ["31973d0b99d100f9","fbeb76b58fc2f681","8f3117e11e1e7186","ce2abcd8ee717553"]) {
      const question = rows.find(r => r.id === id);
      if (question) chosen.add(question);
    }
  } else {
    const n = rankData.curves[h || "all"].n;
    for (const target of [.03,.3,.6,.9]) {
      const closest = ranked.reduce((best,r) =>
        !best || Math.abs(rankOf(r,h)/n-target) < Math.abs(rankOf(best,h)/n-target) ? r : best, null);
      if (closest) chosen.add(closest);
    }
  }
  const rest = ranked.filter(r => !chosen.has(r));
  const stride = Math.ceil(rest.length / ex.per);
  for (let i=0; i<stride; i++) {
    for (let j=i; j<rest.length; j+=stride) chosen.add(rest[j]);
  }
  return [...chosen];
}

let zoomRanks = false;
function drawRankPage() {
  if (!rankData) return;
  const h = plottedDepth;
  const curve = rankData.curves[h || "all"];
  const width = linkedPlot.clientWidth, small = width < 530;
  if (!width) return;
  const points = rankPage.map((r,i) => ({r,i,rank:rankOf(r,h)})).sort((a,b) => a.rank-b.rank);
  const span = points.length ? points.at(-1).rank - points[0].rank : 0;
  const zoom = $("#rank-zoom");
  zoom.hidden = !span || span > .45 * curve.n;
  if (zoom.hidden) zoomRanks = false;
  zoom.textContent = zoomRanks ? "Show full curve" : "Zoom to questions";

  // Snap the zoom window to samples surrounding the selected ranks.
  let values = curve.values;
  if (zoomRanks) {
    const pad = Math.max(2, Math.ceil(span*.12));
    const low = Math.max(0,points[0].rank-pad);
    const high = Math.min(curve.n-1,points.at(-1).rank+pad);
    const start = values.findLastIndex(([i]) => i <= low);
    const end = values.findIndex(([i]) => i >= high);
    values = values.slice(start,end+1);
  }
  const first = values[0][0], last = values.at(-1)[0];
  const left = small ? 36 : 46, right = width-(zoomRanks ? 34 : 19);
  const x = i => left+(right-left)*(i-first)/(last-first);
  const height = small ? 185 : 225;
  const peak = values[0][1];
  const step = 10 ** Math.floor(Math.log10(peak));
  // Keep the full plot on the original square-root scale, even for short chains.
  const ceiling = zoomRanks ? Math.ceil(peak/step)*step : Math.ceil(Math.sqrt(peak/1e6))**2 * 1e6;
  const rise = v => height * Math.sqrt(v/ceiling);
  const split = 100 * curve.head / curve.n;
  const label = h ? fmtCount(curve.n)+' questions at '+h+' hops' : fmtCount(curve.n)+' questions across all depths';
  $("#tail-reading").textContent = label + '. The most popular ' + split.toFixed(1) + '% account for half of total popularity.';
  $("#rank-direction").textContent = zoomRanks
    ? "Zoomed range · Rank from most to least popular"
    : "Questions ranked from most to least popular";
  $("#rank-head").textContent = 'Head · '+split.toFixed(1)+'%';
  $("#rank-tail").textContent = 'Long tail · '+(100-split).toFixed(1)+'%';
  $("#rank-universe").textContent = label;

  // Let the count and legend wrap inside the plot before placing question labels.
  const legend = $(".rank-legend");
  legend.style.left = (left + (small ? 4 : 12))+"px";
  const labelStart = legend.offsetTop + legend.offsetHeight + 12;

  const columns = Math.max(1,Math.floor((right-left)/46));
  const rows = Math.ceil(points.length/columns);
  linkedPlot.classList.toggle("multi-row", rows > 1);
  const count = Math.min(columns,points.length);
  const slot = (right-left)/Math.max(1,count);
  linkedPlot.classList.toggle("narrow-scores", slot < 54);
  const captions = points.length <= 4 && slot >= 180 && points.every(p => p.r.q.length <= 62);
  const buttons = points.map(({r,i},j) => {
    const center = left+slot*(j%columns+.5);
    const active = r.id === ex.open;
    const score = scoreLabel(r);
    return `<button type="button" class="rank-pin" data-index="${i}" aria-pressed="${active}"
      aria-label="Question ${i+1}, ${score}. ${esc(r.q)}"
      style="left:${center}px;top:${labelStart+Math.floor(j/columns)*61}px;width:${Math.min(slot-3,236)}px">
      <span class="pin-id">${questionTag(i)}</span>
      ${captions ? `<span class="pin-question">${esc(r.q)}</span>` : ""}
      <span class="pin-score">${slot < 110 ? score.split(' ')[0] : score}</span>
    </button>`;
  }).join("");
  linkedPlot.innerHTML = buttons;
  const pins = [...linkedPlot.querySelectorAll(".rank-pin")];
  const labelEnd = Math.max(0,...pins.map(pin => pin.offsetTop+pin.offsetHeight));
  const highestDot = Math.max(0,...points.map(p => rise(p.r.pv)));
  const top = Math.max(14 + Math.max(0,rows-1)*61, labelEnd+22+highestDot-height);
  const bottom = top+height;
  const y = v => bottom-rise(v);
  const path = values.map(([i,v]) => x(i).toFixed(2)+','+y(v).toFixed(2)).join(' L');
  const boundary = Math.max(0, Math.min(100, 100*(curve.head-first)/(last-first)));
  let svg = `<svg viewBox="0 0 ${width} ${bottom+27}" aria-hidden="true">
    <defs><linearGradient id="question-fill"><stop offset="${boundary}%" stop-color="#455e8a"/><stop offset="${boundary}%" stop-color="#91c3ed"/></linearGradient></defs>`;
  let prev = 0;
  const ticks = [0];
  for (let v=1; v<ceiling; v*=10) {
    if (rise(v)-rise(prev) >= 21 && height-rise(v) >= 21) { ticks.push(v); prev=v; }
  }
  for (const v of [...ticks,ceiling]) {
    svg += `<path d="M${left} ${y(v)}H${right}" stroke="#cbddec" stroke-dasharray="3 4"/>
      <text x="${left-6}" y="${y(v)+4}" text-anchor="end">${fmtCount(v)}</text>`;
  }
  svg += `<path d="M${path} V${bottom} H${left}Z" fill="url(#question-fill)"/>
    <path d="M${path}" stroke="#002d72" stroke-width="1.7" fill="none"/>`;
  const intervals = small && zoomRanks ? 2 : 4;
  const precision = Math.max(0,Math.ceil(Math.log10((curve.n-1)*intervals/(100*(last-first))))+1);
  for (let j=0; j<=intervals; j++) {
    const rank = first+(last-first)*j/intervals;
    const percent = +(100*rank/(curve.n-1)).toFixed(precision);
    svg += `<text x="${x(rank)}" y="${bottom+20}" text-anchor="middle">${percent}%</text>`;
  }
  for (const [j,p] of points.entries()) {
    const pin = pins[j];
    const bx = pin.offsetLeft, by = pin.offsetTop+pin.offsetHeight+3;
    const px = x(p.rank), py = y(p.r.pv);
    svg += `<g data-point="${p.i}" class="${p.r.id === ex.open?'is-current':''}">
      <path fill="none" d="M${bx} ${by} V${labelEnd+6} L${px} ${py}" stroke-dasharray="3 3"/>
      <circle cx="${px}" cy="${py}" r="5.5" data-dot="${p.i}"/></g>`;
  }
  linkedPlot.insertAdjacentHTML('afterbegin',svg+'</svg>');
}

if (linkedPlot) {
  const tip = $("#rank-tip");
  $("#rank-zoom").addEventListener("click", () => {
    zoomRanks = !zoomRanks;
    tip.hidden = true;
    drawRankPage();
  });
  function markerFor(target) {
    if (target.hasAttribute('data-dot')) return linkedPlot.querySelector('[data-index="'+target.dataset.dot+'"]');
    return target.closest('button[data-index]');
  }
  function highlight(button) {
    const i = button?.dataset.index;
    for (const item of linkedPlot.querySelectorAll('[data-index],[data-point]')) {
      item.classList.toggle('is-highlighted', i != null && (item.dataset.index ?? item.dataset.point) === i);
    }
    tip.hidden = i == null || !button.classList.contains("rank-pin") || !!button.querySelector('.pin-question');
    if (tip.hidden) return;
    const r = rankPage[i];
    tip.textContent = r.q + ' · ' + scoreLabel(r);
    tip.style.top = (button.offsetTop+button.offsetHeight+6)+'px';
    tip.style.left = Math.max(0,Math.min(linkedPlot.clientWidth-tip.offsetWidth,button.offsetLeft-tip.offsetWidth/2))+'px';
  }
  for (const area of [linkedPlot, $("#x-list")]) {
    for (const event of ['pointerover','focusin']) area.addEventListener(event, e => highlight(markerFor(e.target)));
    for (const event of ['pointerleave','focusout']) area.addEventListener(event, () => highlight(null));
  }
  linkedPlot.addEventListener('click', e => {
    const pin = markerFor(e.target);
    if (pin) showQuestion(rankPage[pin.dataset.index].id, true);
  });
  let lastWidth = 0;
  new ResizeObserver(() => {
    if (linkedPlot.clientWidth === lastWidth) return;
    lastWidth = linkedPlot.clientWidth;
    tip.hidden = true;
    drawRankPage();
  }).observe(linkedPlot);
}

async function getJSON(url, onBytes) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  if (!res.body || !onBytes) return res.json();
  const reader = res.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const {done, value} = await reader.read();
    if (done) break;
    parts.push(value); got += value.length; onBytes(got);
  }
  const all = new Uint8Array(got); let o = 0;
  for (const p of parts) { all.set(p, o); o += p.length; }
  return JSON.parse(new TextDecoder().decode(all));
}

let S = null;
const model = k => S.models.find(m => m.key === k);
function cellValue(key, effort, h, d, metric) {
  const g = S.grids[key]?.[effort]?.[`${h}x${d}`];
  if (!g) return null;
  const n = g[0] + g[1] + g[2] + g[3];
  if (metric === "tok") return {v: g[4], n, label: fmt(g[4])};
  if (metric === "gain") {
    const c = S.grids.qwen_on_open?.[effort]?.[`${h}x${d}`];
    if (!c || key !== "qwen_open") return null;
    const v = 100 * (g[0] / n - c[0] / (c[0] + c[1] + c[2] + c[3]));
    return {v, n, label: (v > 0 ? "+" : "") + v.toFixed(0)};
  }
  const i = {acc: 0, declined: 2, none: 3}[metric];
  const v = 100 * g[i] / n;
  return {v, n, label: v < 1 && v > 0 ? "<1" : v.toFixed(0)};
}

async function setupEffortFlow() {
  const root = $("#effort-flow");
  const grid = $("#flow-grid");
  const panel = $("#flow-example");
  const labels = {incorrect:"Other incorrect", unfinished:"Unfinished", declined:"Declined again", correct:"Correct"};
  const colors = {incorrect:"#b52b49", unfinished:"#7951ae", declined:"#1867be", correct:"#107849"};
  const number = n => n.toLocaleString("en-US");
  let groups;
  try {
    groups = await getJSON("frameworks/effort-flow.json");
  } catch {
    $("#flow-description").textContent = "Could not load the paired responses.";
    return;
  }

  let selection, index;
  function showExample() {
    const {range, key, examples} = selection;
    const item = examples[index];
    $("#flow-example-title").textContent = `${range} · ${labels[key]} · Example ${index + 1} of ${examples.length}`;
    $("#flow-next").hidden = examples.length < 2;
    $("#flow-question").textContent = item.question;
    $("#flow-reference").textContent = item.reference;
    $("#flow-before").textContent = item.before;
    $("#flow-after").textContent = item.after ?? "No final answer";
  }

  function selectOutcome(choice, reveal = true) {
    selection?.button.setAttribute("aria-pressed", "false");
    selection?.ribbon.classList.remove("selected");
    selection = choice;
    index = 0;
    choice.button.setAttribute("aria-pressed", "true");
    choice.ribbon.classList.add("selected");
    panel.style.setProperty("--flow-color", colors[choice.key]);
    showExample();
    if (reveal) {
      const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
      panel.scrollIntoView({block:"nearest", behavior:reduce ? "instant" : "smooth"});
    }
  }

  $("#flow-legend").innerHTML = Object.entries(labels).map(([key, name]) =>
    `<span style="--outcome:${colors[key]}">${name}</span>`
  ).join("");

  const results = DECS.map((d, i) => {
    const group = groups[d];
    const total = Object.values(group).reduce((sum, item) => sum + item.count, 0);
    const share = count => (100 * count / total).toFixed(1) + "%";
    const range = `${bins[i]}–${bins[i+1]} pageviews`;
    const chart = document.createElement("div");
    chart.className = "flow-chart";
    chart.innerHTML = `
      <h4>${range}</h4>
      <div>${number(total)} declined at medium effort</div>
      <div class="flow-wrap">
        <svg aria-hidden="true" preserveAspectRatio="none" viewBox="0 0 200 200"></svg>
        <div class="flow-rows" role="group" aria-label="${range}, outcomes at highest effort"></div>
      </div>`;
    const svg = chart.querySelector("svg");
    const rows = chart.querySelector(".flow-rows");
    grid.append(chart);

    // Give every range the same total ribbon width and reserve space for small outcomes.
    const gap = 30, band = 200 - gap * Object.keys(labels).length;
    let start = (200 - band) / 2, top = 0;
    const tracks = [];
    for (const [key, name] of Object.entries(labels)) {
      const {count, examples} = group[key];
      const thickness = band * count / total;
      const end = top + gap / 2;
      tracks.push((gap + thickness) + "fr");
      const button = document.createElement("button");
      button.type = "button";
      button.disabled = !examples.length;
      button.dataset.outcome = key;
      button.setAttribute("aria-pressed", "false");
      button.setAttribute("aria-controls", panel.id);
      button.setAttribute("aria-label", `${name}, ${share(count)}, ${count} of ${total}`);
      button.title = `${number(count)} of ${number(total)}`;
      button.style.setProperty("--outcome", colors[key]);
      button.innerHTML = `<span>${name}</span><strong>${share(count)}</strong>`;
      rows.append(button);
      if (count) {
        const ribbon = document.createElementNS(svg.namespaceURI, "path");
        ribbon.setAttribute("fill", colors[key]);
        ribbon.setAttribute("d", `M0 ${start} C92 ${start} 108 ${end} 200 ${end}
          v${thickness} C108 ${end + thickness} 92 ${start + thickness} 0 ${start + thickness}Z`);
        svg.append(ribbon);
        const choice = {range, key, examples, button, ribbon};
        button.addEventListener("click", () => selectOutcome(choice));
        ribbon.addEventListener("click", () => button.click());
        if (!selection && examples.length) selectOutcome(choice, false);
      }
      start += thickness;
      top += gap + thickness;
    }
    rows.style.gridTemplateRows = tracks.join(" ");
    return share(group.correct.count);
  });

  $("#flow-description").innerHTML = `We identified likely declines in saved answers by matching phrases such as “I cannot.” At its highest effort, Qwen answered <strong>${results[0]}</strong> of those questions correctly in the rarest range and <strong>${results.at(-1)}</strong> in the most popular range.`;
  $("#flow-next").addEventListener("click", () => {
    index = (index + 1) % selection.examples.length;
    showExample();
  });
  root.hidden = false;
}

// The explorer.
function selectEffort(effort = "") {
  const m = model($("#x-model").value);
  $("#x-effort").innerHTML = '<option value="">All</option>' + m.efforts.map(e => `<option value="${e}">${linkedPlot ? effortLabels[e] : e}</option>`).join("");
  $("#x-effort").value = effort;
  const flip = $("#x-out option[value=flip]");
  flip.disabled = !m.efforts.includes("none");
  if (flip.disabled && flip.selected) $("#x-out").value = "all";
}
const Q = {};
const ex = {page: 0, open: null, per: 4};
async function loadHops(hs, id) {
  const need = hs.filter(h => !Q[h]);
  let done = 0;
  for (const h of need) {
    if (id !== request) return;
    $("#x-prog").textContent = `Loading ${h}-hop questions (${done + 1} of ${need.length})…`;
    Q[h] = await getJSON(`${DATA}q${h}.json`, b => { if (id === request) $("#x-prog").textContent = `Loading ${h}-hop questions (${done + 1} of ${need.length}): ${(b/1e6).toFixed(1)} MB`; });
    done++;
  }
  if (id === request) $("#x-prog").textContent = "";
}
const effortsOf = k => model(k).efforts;
function verdict(r, key) {
  const a = r.r[key];
  if (!a) return null;
  const effs = effortsOf(key).filter(e => a[e]);
  return {effs, a, any: effs.some(e => a[e][1]), all: effs.length && effs.every(e => !a[e][1]), flip: a.none && a.none[1] && effs.filter(e => e !== "none").every(e => !a[e][1])};
}
function filtered() {
  const h = +$("#x-hops").value, d = +$("#x-dec").value, key = $("#x-model").value, out = $("#x-out").value;
  const effort = $("#x-effort").value;
  const q = $("#x-q").value.trim().toLowerCase();
  const pool = (h ? [h] : HOPS).flatMap(x => Q[x] || []);
  return pool.filter(r => {
    if (effort && !r.r[key]?.[effort]) return false;
    if (d && r.d !== d) return false;
    if (q && !(r.q.toLowerCase().includes(q) || r.a.some(a => a.toLowerCase().includes(q)) || r.c.includes(q) || r.n.some(n => n[0].toLowerCase().includes(q)))) return false;
    if (out !== "all") {
      const v = verdict(r, key);
      if (!v || !v.effs.length) return false;
      if (out === "someright" && !v.any) return false;
      if (out === "allwrong" && !v.all) return false;
      if (out === "flip" && !v.flip) return false;
    }
    return true;
  });
}
function chainHTML(nodes) {
  return `<div class="th-chain">` + nodes.map((n, i) => {
    const pv = n[1];
    const w = pv == null ? 0 : Math.max(4, 12 * Math.log10(Math.max(pv, 1)));
    const col = pv == null ? "transparent" : ramp(Math.log10(Math.max(pv, 1)) / 8).bg;
    const link = n[2] ? `<a href="https://www.wikidata.org/wiki/${esc(n[2])}" target="_blank" rel="noopener noreferrer" title="${esc(n[2])} on Wikidata">${esc(n[0])}</a>` : esc(n[0]);
    return (i ? `<span class="th-arrow" aria-hidden="true">→</span>` : "") +
      `<div class="th-node${i === nodes.length - 1 ? " gold" : ""}">${link}<div class="pv">${pv == null ? "no article" : `<i style="width:${w}px;background:${col}"></i>${fmt(pv)} views`}</div></div>`;
  }).join("") + `</div>`;
}
const effortLabels = {none:"Off", low:"Low", medium:"Medium", high:"High", xhigh:"XHigh", max:"Max"};
const outcomes = {
  right: ["✓", "Correct"], wrong: ["×", "Incorrect"],
  none: ["–", "No answer"], untested: ["·", "Not run"]
};
function outcome(x) {
  return !x ? "untested" : x[0] == null ? "none" : x[1] ? "right" : "wrong";
}
function resultIcon(status) {
  const [symbol, label] = outcomes[status];
  return `<span class="result-icon is-${status}" role="img" aria-label="${label}">${symbol}</span>`;
}
function questionRow(r, key, index) {
  const chosen = $("#x-effort").value;
  const answers = r.r[key];
  const levels = model(key).efforts;
  const marks = answers ? levels.map(e => {
    const x = answers[e];
    const status = outcome(x);
    const hint = [effortLabels[e], outcomes[status][1], x?.[0]].filter(Boolean).join(" · ");
    return `<span class="effort-mark${e === chosen ? " chosen" : ""}" title="${esc(hint)}">
      ${effortLabels[e]}${resultIcon(status)}</span>`;
  }).join("") : "Not run on this model";
  const effort = chosen || levels.filter(e => answers?.[e]).at(-1);
  const prediction = answers?.[effort];
  return `<div class="th-qrow">
    <button type="button" data-id="${esc(r.id)}" data-index="${index}" aria-expanded="false">
      <span class="rank-row-label">${questionTag(index)}</span>
      <span class="th-qt">${esc(r.q)}</span>
      <span class="th-meta">
        <span>${r.h} hops · ${scoreLabel(r)}</span>
        <span>Answer <b>${esc(r.a.join(" · "))}</b></span>
        ${prediction ? `<span class="quick-answer">Model (${effortLabels[effort]}) <b>${esc(prediction[0] ?? "No answer")}</b></span>` : ""}
        ${r.g ? '<span class="answer-warning">Conflicting reference answers</span>' : ""}
      </span>
      <span class="effort-marks"><span class="is-sr-only">${esc(model(key).label)} reasoning effort</span>${marks}</span>
      <span class="row-caret" aria-hidden="true"></span>
    </button>
  </div>`;
}
function factChain(r) {
  return `<ol class="fact-chain">${r.n.map(([name, views, qid], i) => {
    const entity = qid ? `<a href="https://www.wikidata.org/wiki/${esc(qid)}" target="_blank" rel="noopener noreferrer">${esc(name)}</a>` : esc(name);
    return `<li>${i ? `<div class="hop-question">${esc(r.s[i-1])}</div>` : ""}
      <div class="hop-entity">${entity}<span>${views == null ? "No article" : fmt(views)+" views"}</span></div>
    </li>`;
  }).join("")}</ol>`;
}
function modelResponses(r, m, selected) {
  const answers = r.r[m.key];
  const runs = m.efforts.map(e => answers[e]).filter(Boolean);
  const correct = runs.filter(x => x[1]).length;
  return `<details class="model-responses"${selected ? " open" : ""}>
    <summary><span>${esc(m.label)}</span><span>${correct} of ${runs.length} correct</span><span class="row-caret" aria-hidden="true"></span></summary>
    <dl>${m.efforts.map(e => {
      const x = answers[e];
      const status = outcome(x);
      return `<div${selected && e === $("#x-effort").value ? ' class="chosen"' : ""}>
        <dt>${effortLabels[e]}</dt>
        <dd>${resultIcon(status)}<span>${esc(x?.[0] ?? outcomes[status][1])}</span></dd>
      </div>`;
    }).join("")}</dl>
  </details>`;
}
function questionDetails(r) {
  const key = $("#x-model").value;
  const others = S.models.filter(m => m.key !== key && r.r[m.key]);
  return `<div class="th-detail">
    <div class="question-columns">
      <section><h4>Chain of facts</h4>${factChain(r)}</section>
      <section><h4>Model answers by effort</h4>
        ${r.r[key] ? modelResponses(r, model(key), true) : `<p class="th-mini">${esc(model(key).label)} was not run on this question.</p>`}
        ${others.map(m => modelResponses(r, m, false)).join("")}
      </section>
    </div>
    <details class="record-info">
      <summary>Dataset identifiers</summary>
      <div>Chain <code>${esc(r.c)}</code></div><div>Question ID <code>${esc(r.id)}</code></div>
    </details>
  </div>`;
}

// Expand in place so focus stays on the same question while its details change.
let questionFrame;
function showQuestion(id, fromChart = false) {
  cancelAnimationFrame(questionFrame);
  ex.open = id;
  $("#rank-tip").hidden = true;
  const panels = [];
  let selected, closingAbove = 0;
  for (const button of document.querySelectorAll("#x-list .th-qrow > button")) {
    const index = button.dataset.index;
    const open = button.dataset.id === id;
    button.setAttribute("aria-expanded", open);
    linkedPlot.querySelector(`[data-index="${index}"]`).setAttribute("aria-pressed", open);
    linkedPlot.querySelector(`[data-point="${index}"]`).classList.toggle("is-current", open);
    if (open) selected = button;
    let panel = button.nextElementSibling;
    const start = panel?.getBoundingClientRect().height || 0;
    if (!panel && open) {
      panel = document.createElement("div");
      panel.className = "question-details";
      panel.innerHTML = questionDetails(rankPage[index]);
      button.after(panel);
    }
    if (!panel) continue;
    panel.inert = !open;
    if (!selected) closingAbove += start;
    panels.push({panel, start, end: open ? panel.firstElementChild.offsetHeight : 0});
  }

  // Account for a previous answer folding up above the new one. Only move
  // the viewport for a list click when the question or its answer is cut off.
  const origin = window.scrollY;
  let distance = 0;
  if (selected) {
    if (fromChart) selected.focus({preventScroll:true});
    const rect = selected.getBoundingClientRect();
    const top = $(".section-nav").getBoundingClientRect().bottom + 20;
    const target = fromChart ? top : Math.max(top, Math.min(rect.top, innerHeight - rect.height - 180));
    distance = rect.top - target - closingAbove;
  }

  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const duration = fromChart ? 500 : 360;
  const began = performance.now();
  let lastScroll = origin;
  function step(now) {
    if (!panels[0]?.panel.isConnected) return;
    const t = reduce ? 1 : Math.min(1, (now-began)/duration);
    const progress = t*t*(3-2*t);
    for (const {panel,start,end} of panels) {
      if (t === 1) {
        if (end) panel.removeAttribute("style");
        else panel.remove();
      } else {
        const height = start+(end-start)*progress;
        panel.style.height = height+"px";
        panel.style.opacity = Math.min(1, height/140);
      }
    }
    // Let the reader take over if they scroll during the transition.
    if (Math.abs(window.scrollY-lastScroll) > 1) distance = 0;
    if (distance) {
      window.scrollTo({top:origin+distance*progress, behavior:"instant"});
      lastScroll = window.scrollY;
    }
    if (t < 1) questionFrame = requestAnimationFrame(step);
  }
  step(began);
}

let current = [];
let request = 0;
async function drawList(reset = true) {
  const id = ++request;
  const h = +$("#x-hops").value;
  if (linkedPlot) {
    $("#evaluation-heading").textContent = "Explore the evaluation set " + (h ? `at ${h} hops` : "across all depths");
  }
  try {
    if (linkedPlot && !rankData) rankData = await getJSON("frameworks/question-ranks.json");
    await loadHops(h ? [h] : HOPS, id);
  }
  catch {
    if (id === request) {
      $("#x-prog").textContent = "Questions could not load. Change a filter to try again.";
      $("#x-count").textContent = $("#x-list").innerHTML = $("#x-pager").innerHTML = "";
      current = [];
      if (linkedPlot) { plottedDepth = h; rankPage = []; drawRankPage(); }
    }
    return;
  }
  if (id !== request) return;
  if (reset) {
    ex.page = 0;
    ex.open = null;
    current = linkedPlot ? spreadQuestions(filtered(), h) : filtered();
  }
  const key = $("#x-model").value, pages = Math.max(1, Math.ceil(current.length / ex.per));
  ex.page = Math.min(ex.page, pages - 1);
  $("#x-count").textContent = fmtCount(current.length) + " matching questions";
  const slice = current.slice(ex.page * ex.per, (ex.page + 1) * ex.per);
  if (linkedPlot) {
    $("#result-key").innerHTML = `<strong>${esc(model(key).label)}</strong>` +
      Object.keys(outcomes).map(status => `<span>${resultIcon(status)}${outcomes[status][1]}</span>`).join("");
    zoomRanks = false;
    plottedDepth = h;
    rankPage = slice;
    $("#rank-tip").hidden = true;
    drawRankPage();
  }
  $("#x-list").innerHTML = slice.length ? slice.map((r,i) => questionRow(r, key, i)).join("") : `<p class="th-text" style="padding:1rem 0">No questions match.</p>`;
  $("#x-pager").innerHTML = `<button type="button" id="x-prev" ${ex.page ? "" : "disabled"}>← Previous</button><span class="th-progress">${fmtCount(current.length)} questions · page ${ex.page + 1} of ${pages}</span><button type="button" id="x-next" ${ex.page < pages - 1 ? "" : "disabled"}>Next →</button><label class="page-size">Per page <select id="x-page-size">${[4,10,20].map(n => `<option${n === ex.per ? " selected" : ""}>${n}</option>`).join("")}</select></label>`;
}

// The failure gallery.
const KIND = {closed: "Closed-book", ladder: "Prefix ladder: every hop asked alone", open: "Open-book, with web search"};
function marked(text, phrase) {
  const t = esc(text), p = esc(phrase);
  return p && t.includes(p) ? t.replace(p, `<mark>${p}</mark>`) : t;
}
function cardHTML(f) {
  const mlabel = f.model === "qwen_open" ? "Qwen3.8-27B + search" : model(f.model)?.label ?? f.model;
  let body = "";
  if (f.kind === "ladder") {
    body = `<div class="qq">${esc(f.question)}</div>
      <div class="th-hops">${f.hops.map(h => `<div><span class="y" aria-label="right">✓</span><span>${esc(h[0])} <b>${esc(h[2])}</b></span></div>`).join("")}
      <div><span class="n" aria-label="wrong">✗</span><span>Composed: <b>${esc(f.answer ?? "no answer")}</b>; gold <b>${esc(f.gold[0])}</b></span></div></div>`;
  } else {
    body = `<div class="qq">${esc(f.question)}</div>
      <div class="th-mini">${f.hops} hops · ${dec(f.decade)} views · ${f.nodes.map(n => esc(n[0])).join(" → ")}</div>
      <dl class="th-vs"><dt>Gold</dt><dd class="g">${esc(f.gold[0])}</dd><dt>${esc(mlabel)}, ${esc(f.effort)}</dt><dd class="x">${esc(f.answer ?? "no answer")}${f.tokens ? ` <span class="th-mini">after ${fmtCount(f.tokens)} reasoning tokens</span>` : ""}</dd></dl>`;
    if (f.others) {
      const m = model(f.model);
      body += `<div class="th-mini">${m.efforts.filter(e => f.others[e]).map(e => { const x = f.others[e]; return `${e}: <span style="color:${x[0] == null ? "var(--color-muted)" : x[1] ? "var(--th-right)" : "var(--th-wrong)"}">${esc(x[0] ?? "no answer")}</span>`; }).join(" · ")}</div>`;
    }
    for (const q of f.quotes || []) body += `<blockquote>${esc(q)}</blockquote>`;
    if (f.tail) body += `<div class="th-mini">Last characters of a ${fmtCount(f.trace_chars)}-character reasoning trace:</div><blockquote>${esc(f.tail)}</blockquote>`;
    if (f.searches) body += `<div class="th-hops">${f.searches.map((s, i) => `<div><span class="th-mini">${i + 1}</span><span><code>${esc(s.query)}</code>${s.hits.length ? `<blockquote style="margin-top:4px">${marked(s.hits[0].snippet, f.gold[0])}</blockquote>` : ""}</span></div>`).join("")}</div>`;
  }
  return `<article class="th-card"><div class="k">${esc(KIND[f.kind])} · ${esc(mlabel)}</div><h3>${esc(f.title)}</h3>${body}<p class="cap">${esc(fmtCaption(f.caption))}</p></article>`;
}

function setupResultViews(controls) {
  function show(button){
    for(const option of controls.children){
      const active=option===button;
      option.setAttribute("aria-pressed",active);
      document.getElementById(option.getAttribute("aria-controls")).hidden=!active;
    }
  }
  for(const button of controls.children)button.onclick=()=>show(button);
  controls.hidden=false;
  function openView() {
    const active = [...controls.children].find(button => "#"+button.getAttribute("aria-controls") === location.hash);
    if (active) {
      show(active);
      controls.scrollIntoView({block:"start",behavior:"instant"});
    }
  }
  show(controls.firstElementChild);
  openView();
  window.addEventListener("hashchange",openView);
}

// The four examples illustrate different ways a chain can break. Keep the
// original questions, answers and excerpts in failures.json.
function failureStudies(examples) {
  const missing = examples.find(f => f.id === "037493697c3ce214");
  const composed = examples.find(f => f.kind === "ladder" && f.question.includes("Richard of Conisburgh"));
  const reasoning = examples.find(f => f.id === "a9db7271728b7dce");
  const search = examples.find(f => f.id === "c33d74662266fc95");
  const featured = [missing,composed,reasoning,search];
  if (!featured.every(Boolean)) return examples.map(cardHTML).join("");
  const more = examples.filter(f => !featured.includes(f));

  function path(steps) {
    return `<ol class="failure-path">${steps.map(([label,value,status]) =>
      `<li><span>${label}</span><b>${status ? resultIcon(status) : ""}${esc(value)}</b></li>`).join("")}</ol>`;
  }
  function efforts(f) {
    return `<ul class="failure-efforts">${model(f.model).efforts.map(e => {
      const answer = f.others[e];
      return `<li><span>${e === "xhigh" ? "Highest" : effortLabels[e]}</span><b>${resultIcon(outcome(answer))}${esc(answer[0])}</b></li>`;
    }).join("")}</ul>`;
  }
  function feature(f, portrait, alt, title, question, visual, explanation, link, evidence) {
    const run = f === reasoning ? "All efforts" : (f.effort === "xhigh" ? "Highest" : effortLabels[f.effort]) + " effort";
    return `<article class="failure-study box">
      <header><img loading="lazy" src="example-images/${portrait}.jpg" width="68" height="68" alt="${alt}">
        <div><h3>${title}</h3><span>${esc(model(f.model).label)} · ${run}</span></div>
      </header>
      <p class="study-question">${esc(question)}</p>
      ${visual}
      <p>${explanation}</p>
      <details><summary>${link}</summary>${evidence}</details>
    </article>`;
  }

  const recall = feature(missing, "moriconi", "Valeria Moriconi",
    "When a fact is missing", missing.question,
    path([["Starting point",missing.nodes[0][0]],["Partner",missing.nodes[1][0],"right"],["Partner’s father","Couldn’t recall","wrong"]]),
    `GPT-6-Astra identified the right partner but couldn’t name his father. It replied, “${esc(missing.answer)}” The answer was <strong>${esc(missing.gold[0])}</strong>.`,
    "Compare answers across effort levels", efforts(missing));

  const family = feature(composed, "edward-ii", "Edward II of England",
    "Three correct hops, one wrong answer", composed.question,
    path([...composed.hops.map((hop,i) => [["Father","Grandfather","Great-grandfather"][i],hop[2].replace(" of England","").split(",")[0],"right"]),
      ["Full question",composed.answer.replace(" of England",""),"wrong"]]),
    "Qwen answered all three questions correctly when we asked them separately. When we combined them, it went one generation past <strong>Edward II</strong> and answered <strong>Edward I</strong>.",
    "See the three individual questions", `<ol>${composed.hops.map(([question,,answer]) =>
      `<li>${esc(question)} <strong>${esc(answer)}</strong></li>`).join("")}</ol>`);

  const guess = feature(reasoning, "thiago", "Thiago Alcântara",
    "When extra reasoning hurts", reasoning.question,
    efforts(reasoning),
    "With thinking off, Qwen answered <strong>Brazil</strong>. At every higher effort, it identified Zinedine Zidane as Thiago’s father and answered France. Thiago’s father is the Brazilian footballer Mazinho.",
    "Read the reasoning excerpt", reasoning.quotes.map(q => `<blockquote>${marked(q,"Zinedine Zidane")}</blockquote>`).join(""));

  const retrieval = feature(search, "babur", "Babur",
    "One step too far, even with search",
    "Who was Mirza Jahangir’s ancestor 11 generations back on his father’s side?",
    path([["Starting point",search.nodes[0][0]],["10th generation",search.nodes[10][0]],["11th generation",search.gold[0],"right"],["Qwen’s answer",search.answer,"wrong"]]),
    "A search result named <strong>Babur</strong>, the ancestor the question asked for. Qwen then searched for Babur’s father and returned his name, one generation too far.",
    "See the original question and searches", `<p>${esc(search.question)}</p><ol>${search.searches.map(s =>
      `<li><code>${esc(s.query)}</code>${s.hits.length ? `<blockquote>${marked(s.hits[0].snippet,search.gold[0])}</blockquote>` : ""}</li>`).join("")}</ol>`);

  return recall + family + guess + retrieval +
    `<details class="more-failures"><summary>More examples (${more.length})</summary>
      <div class="th-gallery">${more.map(cardHTML).join("")}</div>
    </details>`;
}

// Compare the end points of the effort range, for each popularity range.
// Astra's max run only covers about 600 questions, so use low and high.
function setupPopularityComparison(figure, search = false) {
  const selector = figure.querySelector("select");
  const plot = figure.querySelector(".pop-plot");
  const hatch = figure.id + "-hatch";

  function draw() {
    const width = plot.clientWidth;
    if (!width) return;
    const key = search ? "qwen" : figure.dataset.model;
    const astra = key === "astra";
    const empty = key === "glimmer" || key === "gptoss";
    const first = astra ? "low" : "none";
    const last = astra ? "high" : model(key).efforts.at(-1);
    const names = search ? ["With web search","Without search"] : [last === "high" ? "High effort" : "Highest effort",
      astra ? "Low effort" : empty ? "Empty reasoning" : "Thinking off"];
    const runs = search
      ? [["qwen_open",selector.value],["qwen_on_open",selector.value]]
      : [[key,last],[key,first]];
    const series = runs.map(([run,e]) => DECS.map(d => cellValue(run,e,0,d,"acc")));
    const percent = v => v.toFixed(1)+"%";
    const change = i => {
      const diff = series[0][i].v - series[1][i].v;
      return (diff < 0 ? "−" : "+")+Math.abs(diff).toFixed(1);
    };
    const small = width < 430;
    const height = Math.min(310,Math.max(208,width*.43));
    const left = small ? 44 : 52, right = width-(small ? 53 : 68);
    const step = (right-left)/(DECS.length-1);
    const max = search ? 80 : 100;
    const x = i => left+i*step, y = v => 15+height*(1-v/max);
    const paths = series.map(row => row.map(({v},i) => [x(i),y(v)]));
    figure.querySelector(".pop-legend").innerHTML = names.map(name => `<span>${name}</span>`).join("");
    let svg = `<svg viewBox="0 0 ${width} ${height+80}" aria-hidden="true">
      <defs><pattern id="${hatch}" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(35)">
        <rect width="6" height="6" fill="var(--gap-fill)"/><path d="M0 0V6" stroke="var(--gap-stroke)" stroke-width="1.6"/>
      </pattern></defs>`;
    for (let v=0; v<=max; v+=20) {
      svg += `<text x="${left-8}" y="${y(v)+4}" text-anchor="end">${v}%</text>
        <path d="M${left} ${y(v)}H${width-4}" stroke="#c9d9e9" stroke-dasharray="${v?'4 4':'none'}"/>`;
    }
    svg += `<polygon points="${paths[0].concat([...paths[1]].reverse()).join(" ")}" fill="url(#${hatch})"/>`;
    const gap = paths[1].at(-1)[1]-paths[0].at(-1)[1];
    for (const j of [1,0]) {
      const points = paths[j];
      const offset = (j ? 1 : -1)*Math.max(0,(21-gap)/2);
      const markers = points.map(([cx,cy]) => `<circle cx="${cx}" cy="${cy}" r="${j ? 5 : 4.5}"
        fill="${j?'white':'currentColor'}" stroke="${j?'currentColor':'white'}" stroke-width="${j?2:1.5}"/>`);
      svg += `<g class="${j?'pop-low':'pop-high'}">
        <polyline points="${points.join(" ")}" fill="none" stroke="currentColor" stroke-width="2.6"
          stroke-linejoin="round" stroke-dasharray="${j?'6 4':'none'}"/>
        ${markers.join("")}
        <text x="${right+8}" y="${points.at(-1)[1]+offset+5}">${percent(series[j].at(-1).v)}</text>
      </g>`;
    }
    DECS.forEach((d,i) => {
      svg += `<text x="${x(i)}" y="${height+40}" text-anchor="middle">${bins[i]}${d===7?"+":""}</text>`;
    });
    svg += `<text x="${width/2}" y="${height+68}" text-anchor="middle">${small?"Wikipedia pageviews":"Popularity by Wikipedia pageviews"} →</text></svg>`;
    plot.innerHTML = svg+'<div class="pop-tip" hidden></div>';
    const tip = plot.querySelector(".pop-tip");
    DECS.forEach((d,i) => {
      const button = document.createElement("button");
      button.type = "button";
      const details = [bins[i]+"–"+bins[i+1]+" pageviews", ...series.map((row,j) =>
        names[j]+" · "+percent(row[i].v)+" ("+fmtCount(row[i].n)+" questions)")];
      button.setAttribute("aria-label",details.join(". "));
      button.style.left = x(i)+"px";
      button.style.width = Math.min(step,2*x(i),2*(width-x(i)))+"px";
      const reveal = () => {
        tip.textContent = details.join("\n");
        tip.hidden = false;
        tip.style.left = Math.min(width-tip.offsetWidth,Math.max(0,x(i)-tip.offsetWidth/2))+"px";
        tip.style.top = series[0][i].v > max/2 ? (height-tip.offsetHeight+10)+"px" : "12px";
      };
      button.onfocus = button.onpointerenter = button.onclick = reveal;
      button.onblur = button.onpointerleave = () => tip.hidden = true;
      button.onkeydown = e => { if (e.key === "Escape") tip.hidden = true; };
      plot.append(button);
    });
    const insight = figure.querySelector(".pop-insight");
    if (search) {
      insight.innerHTML = `With web search, accuracy changed by <strong>${change(0)} percentage points</strong> on the rarest questions and <strong>${change(5)} points</strong> on the most popular.`;
    } else {
      insight.innerHTML = `<span>Rarest <strong>${change(0)} points</strong></span><span>Most popular <strong>${change(5)} points</strong></span>`;
    }
  }
  selector?.addEventListener("change",draw);
  new ResizeObserver(draw).observe(plot);
}

// Show all effort levels together for the rarest questions in the paired sample.
function setupSearchChart() {
  const controls = $("#search-metric");
  const efforts = [["none","Off"],["low","Low"],["medium","Medium"],["xhigh","Highest"]];
  const series = [["qwen_open","with-web"],["qwen_on_open","without-web"]].map(([key,style]) => ({
    style,
    points: efforts.map(([effort]) => {
      const {v} = cellValue(key,effort,0,2,"acc");
      return {percent:v, count:S.grids[key][effort]["0x2"][0]};
    })
  }));
  const percent = value => Number(value.toFixed(1))+"%";
  $("#search-table tbody").innerHTML = efforts.map(([,name],i) => {
    const cells = series.map(({points}) => `<td>${points[i].count} correct (${percent(points[i].percent)})</td>`);
    return `<tr><th scope="row">${name}</th>${cells.join("")}</tr>`;
  }).join("");

  function show(unit) {
    for (const button of controls.children) button.setAttribute("aria-pressed", button.dataset.unit === unit);
    const isRate = unit === "percent";
    const format = isRate ? percent : String;
    const max = isRate ? 30 : 120;
    const x = i => i*100/(efforts.length-1);
    const y = point => 100*(1-point[unit]/max);
    const lines = series.map(({points}) => points.map((p,i) => x(i)+","+y(p)));
    const ticks = [0,1,2,3].map(i => `<div class="search-grid" style="bottom:${i*100/3}%"><span>${format(i*max/3)}</span></div>`);
    const paths = series.map(({style},i) => `<polyline class="${style}" vector-effect="non-scaling-stroke" points="${lines[i].join(" ")}"/>`);
    const markers = series.map(({points,style}) => points.map((p,i) =>
      `<span class="search-point ${style}" style="left:${x(i)}%;top:${y(p)}%"><b>${format(p[unit])}</b></span>`).join(""));
    const labels = efforts.map(([,name],i) => `<span class="search-level" style="left:${x(i)}%">${name}</span>`);
    $("#search-chart").innerHTML = `<div class="search-lines">
      ${ticks.join("")}
      <svg viewBox="0 0 100 100" preserveAspectRatio="none">
        <defs><linearGradient id="search-fill" x2="0" y2="1">
          <stop stop-color="#26b6ad" stop-opacity=".2"/><stop offset="1" stop-color="#449de6" stop-opacity=".06"/>
        </linearGradient></defs>
        <polygon fill="url(#search-fill)" points="${lines[0].join(" ")} ${lines[1].reverse().join(" ")}"/>
        ${paths.join("")}
      </svg>
      ${markers.join("")}${labels.join("")}
    </div><div class="search-axis">Reasoning effort</div>`;
  }
  controls.addEventListener("click", event => {
    const button = event.target.closest("button");
    if (button) show(button.dataset.unit);
  });
  show("percent");
}

function setupSearchStudy() {
  setupSearchChart();
  const figure = $("#search-study");
  figure.hidden = false;
  if (location.hash === "#search-study") figure.scrollIntoView({behavior:"instant"});
}

function drawData() {
  $("#d-total").textContent = fmtCount(S.corpus_questions);
}

for (const btn of document.querySelectorAll(".th-copy")) {
  btn.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(document.getElementById(btn.dataset.copy).textContent); btn.textContent = "Copied"; }
    catch { btn.textContent = "Select and copy"; }
    setTimeout(() => btn.textContent = "Copy", 1600);
  });
}

async function start() {
  try { S = await getJSON(`${DATA}summary.json`); }
  catch (e) {
    const message = document.createElement("p");
    message.textContent = "Could not load the results.";
    $("#map").append(message);
    return;
  }
  const closed = S.models.filter(m => m.condition === "closed");
  const separateSearch = !!$("#search-views");
  const options = models => models.map(m => `<option value="${m.key}">${esc(m.label)}</option>`).join("");
  $("#x-model").innerHTML = options(S.models);
  setupEffortFlow();
  $("#x-hops").innerHTML += HOPS.map(h => `<option value="${h}">${h}</option>`).join("");
  $("#x-dec").innerHTML += DECS.map(d => `<option value="${d}">${dec(d)}</option>`).join("");
  drawData(); selectEffort();
  setupSearchStudy();
  if (separateSearch) {
    for (const figure of document.querySelectorAll("#accuracy-popularity figure")) setupPopularityComparison(figure);
    setupPopularityComparison($("#search-popularity"), true);
    setupAccuracyComparison($("#accuracy-3d"), closed, cellValue);
    setupAccuracyComparison($("#search-3d"), [
      {...model("qwen"), key:"qwen_on_open", label:"Qwen without search"},
      {...model("qwen_open"), label:"Qwen with web search"}
    ], cellValue);
    setupResultViews($("#map .result-views"));
    setupResultViews($("#search-views"));
  }

  $("#x-model").addEventListener("change", () => selectEffort());
  for (const id of ["#x-effort", "#x-hops", "#x-dec", "#x-model", "#x-out"]) $(id).addEventListener("change", () => { ex.open = null; drawList(); });
  let t; $("#x-q").addEventListener("input", () => { clearTimeout(t); t = setTimeout(() => drawList(), 250); });
  $("#x-list").addEventListener("click", e => {
    if (e.target.closest("a")) return;
    const b = e.target.closest(".th-qrow>button"); if (!b) return;
    const next = ex.open === b.dataset.id ? null : b.dataset.id;
    if (linkedPlot) showQuestion(next);
    else { ex.open = next; drawList(false); }
  });
  $("#x-pager").addEventListener("change", e => {
    if (e.target.id !== "x-page-size") return;
    ex.per = Number(e.target.value);
    ex.open = null;
    drawList();
    (linkedPlot || $("#x-list")).scrollIntoView();
  });
  $("#x-pager").addEventListener("click", e => {
    if (e.target.id === "x-prev") ex.page--; else if (e.target.id === "x-next") ex.page++; else return;
    ex.open = null; drawList(false); (linkedPlot || $("#x-list")).scrollIntoView({block: "start"});
  });
  $("#x-rand").addEventListener("click", async () => {
    await drawList();
    if (!current.length) return;
    const r = current[Math.floor(Math.random() * current.length)];
    ex.page = Math.floor(current.indexOf(r) / ex.per);
    ex.open = linkedPlot ? null : r.id;
    await drawList(false);
    if (linkedPlot) return showQuestion(r.id, true);
    document.querySelector(`.th-qrow>button[data-id="${CSS.escape(r.id)}"]`)?.scrollIntoView({block: "center"});
  });
  $("#x-hops").value = "2";
  drawList();

  try {
    const examples = await getJSON(`${DATA}failures.json`);
    const container = $("#f-cards");
    container.innerHTML = container.classList.contains("failure-studies") ? failureStudies(examples) : examples.map(cardHTML).join("");
  }
  catch (e) { $("#f-cards").innerHTML = `<p class="th-progress">Could not load the examples.</p>`; }
}
start();
}
