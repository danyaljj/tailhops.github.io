// What all three pages share: the fetch, the DOM helper, the formatters, and the one progress bar
// every long job draws.

export const $ = (id) => document.getElementById(id);

export async function api(path, params) {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params || {})) {
    if (v !== "" && v !== undefined && v !== null) q.set(k, v);
  }
  const res = await fetch(`/api/${path}?${q}`);
  const data = await res.json();
  if (data.error && !res.ok) throw new Error(data.error);
  return data;
}

// --- formatting --------------------------------------------------------------
export function compact(n) {
  if (typeof n !== "number" || Number.isNaN(n)) return "—";
  const a = Math.abs(n);
  if (a >= 1e9) return `${(n / 1e9).toFixed(1)}B`;
  if (a >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (a >= 1e4) return `${Math.round(n / 1e3)}k`;
  if (a >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return String(Math.round(n));
}

export const whole = (n) => (typeof n === "number" && Number.isFinite(n)
  ? Math.round(n).toLocaleString() : "—");

export const pct = (x) => (typeof x !== "number" || Number.isNaN(x)
  ? "—" : `${(x * 100).toFixed(x < 0.01 && x > 0 ? 2 : 1)}%`);

// A ratio keeps its decimals where `compact` would round the fanout gate's 4.0 away.
export const ratio = (x) => (typeof x === "number" && Number.isFinite(x) ? x.toFixed(2) : "—");

export const clock = (s) => (s < 60 ? `${s}s`
  : `${Math.floor(s / 60)}m${String(Math.round(s) % 60).padStart(2, "0")}`);

export function el(tag, attrs, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "text") node.textContent = v;
    else if (k === "html") node.innerHTML = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) node.setAttribute(k, v);
  }
  for (const kid of kids) if (kid) node.append(kid);
  return node;
}

// Log-scaled, since every pool axis in this repo is read in log space.
export function barWidth(value, top) {
  if (!value || !top || value <= 0) return 0;
  return Math.max(2, Math.round(100 * (Math.log10(value) / Math.log10(Math.max(top, 10)))));
}

export const bar = (value, top) => el("div", { class: "bar" },
  el("i", { style: `width:${barWidth(value, top)}%` }));

export function debounce(fn, ms) {
  let t;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

// --- the progress bar every long job draws -----------------------------------
// A job reports the phase it is in, the units it has counted off inside that phase, and the time
// left at the pace it has actually run at, so the bar tracks work rather than a clock.
export function progress(job, opts) {
  const o = opts || {};
  if (!job || job.state !== "running") return null;
  const frac = typeof job.fraction === "number" ? job.fraction : 0;
  const left = typeof job.eta_s === "number" ? job.eta_s : null;
  // A counted phase says how much of ITSELF is done, which is the number that moves while one
  // long step runs; "typical" is kept only where nothing has been timed or counted yet.
  const count = job.total
    ? ` · ${whole(job.done)}/${whole(job.total)} ${job.unit || ""}`.trimEnd() : "";
  const basis = job.measured ? "" : " (typical)";
  return el("div", { class: `prog${o.small ? " small" : ""}` },
    el("div", { class: "prog-track" },
      el("i", { style: `width:${Math.max(2, Math.round(frac * 100))}%` })),
    el("div", { class: "prog-note" },
      el("span", { class: "prog-phase",
        text: `${job.phase_i || 0}/${job.phases || 0} · ${job.phase || "queued"}${count}` }),
      el("span", { class: "prog-eta",
        text: left === null ? clock(job.elapsed || 0)
          : `~${clock(left)} left${basis} · ${clock(job.elapsed || 0)} in` })),
    job.queued ? el("div", { class: "prog-note muted",
      text: `${job.queued} other job${job.queued === 1 ? "" : "s"} waiting on the endpoint` })
      : null);
}

// --- the shell ---------------------------------------------------------------
// The three pages are three documents, so the nav is a link set and the current one is marked.
export function mountNav(current) {
  for (const a of document.querySelectorAll("nav.pages a")) {
    if (a.dataset.page === current) a.classList.add("on");
  }
  // Old links carried the page in the hash; keep them landing where they used to.
  const hash = location.hash.slice(1);
  if (current === "compose" && (hash === "top" || hash.startsWith("walks"))) {
    location.replace(hash === "top" ? "/pools" : `/walks#${hash.slice(6).replace(/^:/, "")}`);
  }
}

// Every page says what the two instruments are, so a mismatched popularity axis is visible here
// rather than as a build that fails on every title.
export async function mountFooter() {
  const foot = $("foot-note");
  if (!foot) return null;
  let meta;
  try {
    meta = await api("meta", {});
  } catch (err) {
    foot.textContent = String(err);
    return null;
  }
  const pv = meta.pageviews || {};
  const local = /^https?:\/\/(localhost|127\.0\.0\.1)/.test(meta.endpoint || "");
  foot.replaceChildren(
    el("span", { class: local ? "tag ok" : "tag bad",
      text: local ? "queries local" : "ENDPOINT NOT LOCAL" }),
    el("span", { text: `graph ${meta.endpoint}` }),
    el("span", { class: pv.stocked ? "" : "warn",
      text: `popularity ${pv.agent} ${pv.window}`
        + (pv.fallback_agents && pv.fallback_agents.length
          ? ` \u2192 ${pv.fallback_agents.join(", ")}` : "")
        + (pv.stocked ? "" : " — the local cache holds NO titles under this agent"
          + (pv.other_agents && pv.other_agents.length
            ? `; it holds ${pv.other_agents.join(", ")}` : "")) }),
    el("span", { text: `${whole(meta.properties)} properties · ${whole(meta.measured)} measured` }));
  return meta;
}

// One place decides whether the extra columns are on, and it is remembered per browser.
export function moreColumns(key, onChange) {
  const box = $("more-cols");
  if (!box) return () => false;
  const stored = localStorage.getItem(`more-${key}`) === "1";
  box.checked = stored;
  box.addEventListener("change", () => {
    localStorage.setItem(`more-${key}`, box.checked ? "1" : "0");
    onChange();
  });
  return () => box.checked;
}

export function bindCollapse(btnId, key, target, cls, closedByDefault) {
  const btn = $(btnId);
  const box = $(target);
  if (!btn || !box) return;
  const stored = localStorage.getItem(key);
  let closed = stored === null ? !!closedByDefault : stored === "1";
  const apply = () => {
    box.classList.toggle(cls, closed);
    btn.textContent = closed ? "▸" : "▾";
  };
  apply();
  btn.addEventListener("click", () => {
    closed = !closed;
    localStorage.setItem(key, closed ? "1" : "0");
    apply();
  });
}

// A disclosure holding everything the hard cut took off the first screen.
export function details(summary, ...kids) {
  return el("details", { class: "more" }, el("summary", { text: summary }), ...kids);
}

export function kv(rows) {
  const dl = el("dl", { class: "kv" });
  for (const [k, v, title] of rows) {
    if (v === null || v === undefined || v === "") continue;
    dl.append(el("dt", { text: k, title: title || "" }),
              v instanceof Node ? el("dd", null, v) : el("dd", { text: String(v) }));
  }
  return dl;
}
