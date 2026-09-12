// Every chain the batch has measured, ranked by its real pool — one board per length, longest
// first. It reads `measured*.csv` and nothing else: no estimate appears on this page.
import {
  $, api, bar, compact, debounce, el, moreColumns, mountFooter, mountNav, pct, whole,
} from "./core.js";

const state = { q: "", hops: 0, minPool: 0, clean: false, more: () => false };

const COLS = [
  { key: "n", label: "#", always: true },
  { key: "chain", label: "chain", always: true },
  { key: "pool", label: "pool", always: true },
  { key: "answers", label: "answers", always: true },
  { key: "retention", label: "vs prefix" },
  { key: "bridges", label: "bridges" },
  { key: "top5", label: "top-5" },
  { key: "collide", label: "collide" },
  { key: "note", label: "note", always: true },
];

const shown = () => COLS.filter((c) => c.always || state.more());

function chainCell(row) {
  return el("td", null, el("div", { class: "chaincell" },
    el("span", { class: "labels", text: row.labels.join(" › ") }),
    el("span", { class: "pids", text: row.pids.join(">") })));
}

function noteCell(row) {
  const td = el("td");
  for (const f of row.flags || []) td.append(el("span", { class: "tag bad", text: f }));
  for (const k of row.known || []) {
    td.append(el("span", { class: k.built ? "tag ok" : "tag", text: k.key }));
  }
  return td;
}

// Over 100% is a real reading, not a bug: a last hop can merge intermediates onto one answer, so
// MORE heads survive the unambiguous-gold rule. Those rows say so.
function retentionCell(row) {
  const td = el("td", { class: "num" });
  if (typeof row.retention !== "number") { td.textContent = "—"; return td; }
  td.textContent = pct(row.retention);
  if (row.retention > 1) {
    td.append(el("span", { class: "tag warn", title:
      "The last hop merges intermediates onto one answer, so more heads pin a unique gold — a "
      + "thin answer axis, not a bigger pool.", text: "thin answers" }));
  }
  return td;
}

function renderFrontier(lb) {
  const box = $("fcards");
  box.replaceChildren();
  for (const f of lb.frontier) {
    box.append(el("div", {
      class: "fcard", title: f.labels.join(" › "),
      onclick: () => { location.href = `/#${f.pids.join(">")}`; },
    },
      el("div", { class: "f-hops", text: `${f.n_hops} hops` }),
      el("div", { class: "f-best", text: compact(f.best) }),
      bar(f.best, lb.frontier.reduce((m, x) => Math.max(m, x.best), 0)),
      el("div", { class: "f-note", text: `${whole(f.measured)} measured` })));
  }
}

function renderBoards(lb) {
  const box = $("boards");
  box.replaceChildren();
  if (!lb.groups.length) {
    box.append(el("section", { class: "panel" },
      el("p", { class: "empty", text: "nothing measured matches these filters" })));
    return;
  }
  for (const g of lb.groups) {
    const head = el("tr");
    for (const c of shown()) {
      head.append(el("th", { class: c.key === "n" ? "rank" : "", text: c.label }));
    }
    const body = el("tbody");
    const top = g.rows.reduce((m, r) => Math.max(m, r.pool), 0);
    g.rows.forEach((row, i) => {
      const tr = el("tr", { onclick: () => { location.href = `/#${row.pids.join(">")}`; } });
      tr.append(el("td", { class: "rank", text: String(i + 1) }));
      tr.append(chainCell(row));
      tr.append(el("td", { class: "num" }, el("div", { text: whole(row.pool) }), bar(row.pool, top)));
      tr.append(el("td", { class: "num", text: whole(row.answers) }));
      if (state.more()) {
        tr.append(retentionCell(row));
        tr.append(el("td", { class: "num", text: whole(row.bridges) }));
        tr.append(el("td", { class: "num", text: pct(row.top5_bridge_share) }));
        tr.append(el("td", { class: "num", text: pct(row.colliding_head_frac) }));
      }
      tr.append(noteCell(row));
      body.append(tr);
    });
    box.append(el("section", { class: "panel" },
      el("div", { class: "panel-head" },
        el("h2", { text: `${g.n_hops} hops` }),
        el("span", { class: "hint", text:
          `${whole(g.measured)} measured · median ${whole(g.median)}`
          + (g.errors ? ` · ${whole(g.errors)} endpoint failures` : "") })),
      el("div", { class: "tablewrap" },
        el("table", null, el("thead", null, head), body))));
  }
}

function renderHopFilter(lb) {
  const sel = $("top-hops");
  if (sel.dataset.filled) return;
  sel.dataset.filled = "1";
  sel.append(el("option", { value: "0", text: "every length" }));
  for (const g of lb.groups) {
    sel.append(el("option", { value: String(g.n_hops), text: `${g.n_hops} hops` }));
  }
}

let seq = 0;

async function load(reload) {
  const mine = ++seq;
  $("top-count").textContent = reload ? "re-reading every measured*.csv…" : "loading…";
  const lb = await api("leaderboard", {
    q: state.q, hops: state.hops, min_pool: state.minPool,
    clean: state.clean ? 1 : 0, reload: reload ? 1 : 0,
  }).catch((e) => ({ error: String(e), groups: [], frontier: [] }));
  if (seq !== mine) return;
  if (lb.error) { $("top-count").textContent = lb.error; return; }
  renderHopFilter(lb);
  renderFrontier(lb);
  renderBoards(lb);
  $("top-count").textContent =
    `${whole(lb.matched)} chains measured of ${whole(lb.total)} rows`
    + (lb.unaskable_hidden ? ` · ${whole(lb.unaskable_hidden)} crossing an unaskable relation hidden`
      : "");
}

mountNav("pools");
state.more = moreColumns("pools", () => load(false));
$("top-q").addEventListener("input", debounce((e) => { state.q = e.target.value; load(false); }, 250));
$("top-hops").addEventListener("change", (e) => { state.hops = Number(e.target.value); load(false); });
$("top-min").addEventListener("input", debounce((e) => {
  state.minPool = Number(e.target.value) || 0; load(false);
}, 300));
$("top-clean").addEventListener("change", (e) => { state.clean = e.target.checked; load(false); });
$("top-reload").addEventListener("click", () => load(true));
load(false);
mountFooter();
