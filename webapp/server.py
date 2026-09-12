"""A dependency-free JSON API plus four static pages over `webapp.engine`, run from the repo root
as `python -m webapp.server`.
"""

from __future__ import annotations

import argparse
import json
import math
import mimetypes
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import requests

from comptail.config import CLOSED_BOOK, WDQS_ENUM_URL
from comptail.data import relgraph
from webapp import engine, progress

STATIC_DIR = Path(__file__).parent / "static"

# One document per page, so a browser parses only the page it asked for.
PAGES = {"/": "index.html", "": "index.html", "/pools": "pools.html", "/walks": "walks.html",
         "/curves": "curves.html"}

# Loaded once at startup and read-only thereafter, so the threading server needs no lock.
GRAPH: engine.Graph
LABELS: engine.ClassLabels
# Chains being measured right now, guarded because the request threads all read it.
RUNNING: dict[tuple[str, ...], dict] = {}
# What each chain's last finished job produced, kept because a build's report outlives its job.
FINISHED: dict[tuple[tuple[str, ...], str], dict] = {}
LOCK = threading.Lock()
# One job at a time: QLever is a shared endpoint whose queries have been seen to 502 behind a heavy
# scan, and the pageviews endpoint is throttled per client anyway.
WORKER = threading.Semaphore(1)
# The mined walks cost ~25 s and ~560 MB to index, so they are built on first use by the one page
# that needs them and every later request reads the same tree.
WALKS: engine.Walks | None = None
WALKS_LOCK = threading.Lock()
# The index build reports the same phases a job does, so the walks page draws the same bar.
WALKS_JOB: dict = {"state": "none"}
# One sweep joined to its pageview table, kept per (split, model, condition) because the slider
# re-reads it on every step and the biggest join is 17,360 rows.
RUNS: dict[tuple[str, str, str], engine.Run] = {}
# What is plottable at all, scanned off the results tree and re-read only when asked.
RUN_INDEX: list[dict] | None = None
# `(measured rows folded, median seconds and entries per chain length)`, the prior a measure job's
# bar is scaled by, kept because folding 331k rows is a tenth of a second and a button press is not.
DEPTH_SECONDS: tuple[int, dict[int, tuple[float, int]]] = (-1, {})


def walks_index() -> engine.Walks:
    """The mined prefix tree, built on first use and kept for the life of the process."""
    global WALKS
    with WALKS_LOCK:
        if WALKS is None:
            started = time.time()
            job = progress.Job(phases=progress.phases_for("walks"), started=started,
                               marks=[], units={})
            with LOCK:
                WALKS_JOB.update({"state": "running", "started": started, "job": job})
            built = engine.load_walks(on_phase=_reporter(job))
            print(f"[webapp] indexed {len(built.rows):,} mined walks over "
                  f"{len(built.class_rows):,} head classes in {time.time() - started:.0f}s",
                  file=sys.stderr, flush=True)
            WALKS = built
            with LOCK:
                WALKS_JOB.update({"state": "done", "seconds": round(time.time() - started)})
    return WALKS


def walks_state(start: bool = False) -> dict:
    """The index build as the same phase/eta record every other long job reports, started on the
    first ask so the walks page draws a bar instead of blocking on its first request.
    """
    with LOCK:
        job = dict(WALKS_JOB)
    if start and job.get("state") == "none":
        threading.Thread(target=walks_index, daemon=True).start()
        # The thread sets its own state; reporting it queued here avoids racing that first write.
        now = time.time()
        queued = progress.Job(phases=progress.phases_for("walks"), started=now, marks=[], units={})
        return {"state": "running", "elapsed": 0, **progress.state(queued, now)}
    if job.get("state") != "running":
        return {"state": job.get("state", "none"), "seconds": job.get("seconds", 0)}
    now = time.time()
    return {"state": "running", "elapsed": round(now - job["started"]),
            **progress.state(job["job"], now)}


def curve_run(split: str, model_tag: str, condition: str) -> engine.Run:
    """One joined sweep, read once and kept for the life of the process."""
    key = (split, model_tag, condition)
    with LOCK:
        run = RUNS.get(key)
    if run is None:
        # Deliberately outside the lock: a 17k-row join takes about a second and two browsers
        # asking at once should not serialize behind each other.
        run = engine.load_run(split, model_tag, condition)
        with LOCK:
            RUNS[key] = run
    return run


def curve_index(reload: bool = False) -> list[dict]:
    """Every (model, split, condition) with both a sweep and a pageview table to join it to."""
    global RUN_INDEX
    with LOCK:
        if RUN_INDEX is not None and not reload:
            return RUN_INDEX
    found = engine.available_runs()
    with LOCK:
        RUN_INDEX = found
    return found


def _reporter(job: progress.Job) -> progress.PhaseReporter:
    """The callback a package job reports through, under the lock the request threads read it
    with.
    """
    def report(name: str, done: int = 0, total: int = 0, unit: str = "") -> None:
        with LOCK:
            job.enter(name, time.time())
            job.count(name, done, total, unit)
    return report


def run_job(pids: list[str], mode: str, opts: dict) -> None:
    """Run one job on a worker thread and fold whatever it produced back into the graph."""
    key = tuple(pids)
    session = requests.Session()
    outcome: dict = {}
    with LOCK:
        phase = _reporter(RUNNING[key]["job"])

    try:
        with WORKER:
            with LOCK:
                RUNNING[key]["queued_behind"] = 0
            if mode == "build":
                # The spec was resolved in the request thread, so a bad one is a 400 and not a
                # stderr line nobody sees.
                spec = opts["spec"]
                built = engine.build_split(spec, session=session, keep=opts["keep"],
                                             overwrite=opts["overwrite"], on_phase=phase,
                                             zero_missing=opts["zero_missing"])
                outcome = {"build": built}
                print(f"[webapp] built {spec.key}: {built['items']:,} items -> "
                      f"{built['pool']['path']}, freq {built['freq_status']}",
                      file=sys.stderr, flush=True)
            elif mode == "screen":
                report = engine.screen_chain(engine.spec_for(GRAPH, pids, LABELS),
                                             sample_n=opts["sample_n"], session=session,
                                             on_phase=phase)
                with LOCK:
                    # Re-read rather than patch, so the app and the CLI see one report.
                    GRAPH.known = engine.known_chains()
                outcome = {"screen": {"per_cell": report["per_cell"],
                                      "failures": report["failures"]}}
                print(f"[webapp] screened {'>'.join(pids)}: per_cell={report['per_cell']:,.0f} "
                      f"{report['failures'] or 'PASS'}", file=sys.stderr, flush=True)
            else:
                result = engine.measure_chain(engine.spec_for(GRAPH, pids, LABELS), session,
                                              on_phase=phase)
                with LOCK:
                    # Append rather than rewrite, so a batch job's rows cannot be clobbered, and
                    # re-read so its rows show up here as they land.
                    engine.append_measurement(result)
                    GRAPH.measured = engine.load_all_measurements()
                print(f"[webapp] measured {'>'.join(pids)}: pool={result.pool:,} "
                      f"in {result.seconds:.1f}s {result.error}", file=sys.stderr, flush=True)
    except Exception as exc:  # noqa: BLE001 — a failed job must not take the server with it
        outcome = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"[webapp] {mode} failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    finally:
        with LOCK:
            RUNNING.pop(key, None)
            # Kept per chain and mode, since a build writes a file the browser cannot otherwise
            # learn the outcome of once the job is gone.
            FINISHED[(key, mode)] = {"mode": mode, "at": time.time(), **outcome}
        session.close()


def job_state(job: dict) -> dict:
    """A running job as its phase, the share of the work it has counted off, and what is left of it
    at the pace this job has actually run at.
    """
    now = time.time()
    return {"state": "running", "mode": job["mode"], "elapsed": round(now - job["started"]),
            "queued": max(len(RUNNING) - 1, 0),
            **progress.state(job["job"], now)}


def depth_seconds() -> dict[int, tuple[float, int]]:
    """What a measure has actually cost at each chain length, folded off the measured set once and
    re-folded when it grows.
    """
    global DEPTH_SECONDS
    # The dict is rebound whole rather than mutated, so a reader needs no lock and a fold this
    # long must not hold one.
    rows = GRAPH.measured
    if DEPTH_SECONDS[0] != len(rows):
        DEPTH_SECONDS = (len(rows), engine.seconds_by_hops(rows.values()))
    return DEPTH_SECONDS[1]


def _start(pids: list[str], mode: str, opts: dict) -> dict:
    """Queue one job for a chain and report it as running, whatever the job is."""
    # A build's length is set by its pool, so the phase table is scaled by whatever was measured.
    measured = GRAPH.measured.get(tuple(pids))
    rows = measured.rows if measured is not None and not measured.error else 0
    # A measure's length is set by the chain's DEPTH, which the corpus of finished measurements
    # already prices — its own last run where it has one, its depth's median otherwise.
    full = measured is not None and not (measured.error or measured.partial)
    typical = (progress.typical_seconds(len(pids), depth_seconds(),
                                        measured.seconds if full else 0.0)
               if mode == "structure" else 0.0)
    started = time.time()
    job = {"mode": mode, "started": started,
           "job": progress.Job(phases=progress.phases_for(mode, rows, typical), started=started,
                               marks=[], units={},
                               # The one denominator a job cannot count for itself: a single
                               # enumeration query says nothing about how many rows are coming,
                               # and this chain's own measurement already recorded that.
                               expected={"enumerate": rows})}
    with LOCK:
        RUNNING[tuple(pids)] = job
    threading.Thread(target=run_job, daemon=True, args=(pids, mode, opts)).start()
    return job_state(job)


def measure_state(pids: list[str]) -> dict:
    """Whatever is known about one chain: a job in flight, or the measurement already on disk."""
    key = tuple(pids)
    with LOCK:
        job = RUNNING.get(key)
        if job:
            return job_state(job)
        result = GRAPH.measured.get(key)
    if result is None:
        return {"state": "none"}
    return {"state": "error" if result.error else "done",
            "measurement": engine.measurement_row(result)}


def build_state(pids: list[str]) -> dict:
    """A build in flight, or whatever the last one on this chain reported."""
    key = tuple(pids)
    with LOCK:
        job = RUNNING.get(key)
        if job:
            return job_state(job)
        last = FINISHED.get((key, "build"))
    if last is None:
        return {"state": "none"}
    return {"state": "error" if "error" in last else "done", "last": last}


def build_route(pids: list[str], params: dict[str, list[str]]) -> dict:
    """Report what a build of this chain would write, and run it once nothing blocks it."""
    try:
        spec = engine.build_spec_for(GRAPH, pids, LABELS, _str(params, "spec"))
    except ValueError as exc:
        return {"error": str(exc)}
    keep = {name for name in _str(params, "keep").replace(",", " ").split()}
    if unknown := sorted(keep - engine.KEEPABLE):
        return {"error": f"unknown screen(s) to keep {unknown}"}
    blockers = engine.build_blockers(GRAPH, pids, spec)
    state = build_state(pids)
    info = {
        "key": spec.key, "hops": spec.n_hops, "registered": engine.is_registered(spec),
        "choices": [s.key for s in engine.registered_specs(pids)],
        "question": spec.question_tmpl, "sub_questions": list(spec.sub_q_tmpls),
        "generic": engine.generic_relations(spec), "pool": engine.pool_state(spec.key),
        "blockers": blockers, "keepable": sorted(engine.KEEPABLE), **state,
    }
    if not _flag(params, "run") or state["state"] == "running":
        return info
    # A waivable blocker needs its own flag on the request, so nothing is overwritten or built on
    # unreviewed templates by a stray click.
    standing = [b for b in blockers if not (b["waiver"] and _flag(params, b["waiver"]))]
    if standing:
        return {**info, "error": "; ".join(f"{b['reason']}: {b['detail']}" for b in standing)}
    return {**info, **_start(pids, "build", {
        "spec": spec, "keep": keep, "overwrite": _flag(params, "overwrite"),
        # Opt-in and counted: a title the local dump never saw reads as a zero rather than
        # refusing the whole popularity table.
        "zero_missing": _flag(params, "zero_missing")})}


def _pids(params: dict[str, list[str]]) -> list[str]:
    """The chain a request names, as the `P57>P69` form the UI keeps in its URL."""
    raw = (params.get("relations") or [""])[0]
    return [p for p in raw.replace(",", ">").split(">") if p]


def _int(params: dict[str, list[str]], name: str, default: int) -> int:
    try:
        return int((params.get(name) or [str(default)])[0])
    except ValueError:
        return default


def _float(params: dict[str, list[str]], name: str, default: float) -> float:
    """A slider value, `inf`/`-inf` included: the p grid's endpoints are the min and the max."""
    try:
        return float((params.get(name) or [str(default)])[0])
    except ValueError:
        return default


def _flag(params: dict[str, list[str]], name: str) -> bool:
    return (params.get(name) or ["0"])[0] in ("1", "true", "yes")


def _str(params: dict[str, list[str]], name: str, default: str = "") -> str:
    return (params.get(name) or [default])[0]


def _unknown(pids: list[str]) -> list[str]:
    return [p for p in pids if p not in GRAPH.props]


def route(path: str, params: dict[str, list[str]]) -> dict:
    """Answer one API request, every route taking the chain in the same `relations` form."""
    if path == "/api/meta":
        return {
            "properties": len(GRAPH.props),
            "usable": len(GRAPH.usable()),
            "askable": len(relgraph.askable(GRAPH.usable())),
            "measured": sum(p.counted for p in GRAPH.props.values()),
            "thresholds": engine.thresholds(),
            # What the two instruments actually are, so a mismatched popularity axis is a line
            # here rather than a build that fails on every title.
            "endpoint": WDQS_ENUM_URL,
            "pageviews": engine.pageview_axis(),
            "known": [{"relations": ">".join(k), **v}
                      for k, entries in GRAPH.known.items() for v in entries],
        }
    if path == "/api/properties":
        # Paged by default: the whole list is ~460 KB, and the composer is driven by its search box.
        found = engine.search_properties(GRAPH, _str(params, "q"), _int(params, "limit", 200),
                                         usable_only=not _flag(params, "all"),
                                         askable=not _flag(params, "unaskable"))
        return {**found, "usable": len(GRAPH.usable()),
                "askable": len(relgraph.askable(GRAPH.usable())), "total": len(GRAPH.props)}

    if path == "/api/leaderboard":
        # A batch shard appends to its own part file while this process runs, so a reload is the
        # only way to see its rows without a restart.
        if _flag(params, "reload"):
            with LOCK:
                GRAPH.measured = engine.load_all_measurements()
        return engine.leaderboard(
            GRAPH,
            limit=_int(params, "limit", engine.LEADERBOARD_LIMIT),
            query=_str(params, "q"),
            sort=_str(params, "sort", "pool"),
            clean=_flag(params, "clean"),
            hops=_int(params, "hops", 0),
            min_pool=_int(params, "min_pool", 0),
            askable=not _flag(params, "unaskable"),
        )

    if path == "/api/property":
        pid = _str(params, "pid")
        if pid not in GRAPH.props:
            return {"error": f"unknown property {pid!r}"}
        subj = engine.signature(GRAPH, pid, "subj")
        obj = engine.signature(GRAPH, pid, "obj")
        labels = LABELS.resolve([c["qid"] for c in subj + obj])
        return {
            "property": engine.property_row(GRAPH, GRAPH.props[pid]),
            "subj_classes": _labelled(subj, labels),
            "obj_classes": _labelled(obj, labels),
        }

    # Above the chain guard, like the walk routes: a curve names a split, never a chain.
    if path == "/api/curves/runs":
        runs = curve_index(reload=_flag(params, "reload"))
        return {"runs": runs, "p": {"min": engine.P_MIN, "max": engine.P_MAX,
                                    "step": engine.P_STEP},
                "zeros": list(engine.ZERO_MODES), "min_bin": engine.CURVE_MIN_BIN,
                "measures": {r["split"]: engine.measures_for(r["split"]) for r in runs}}

    if path == "/api/curves/series":
        split, model = _str(params, "split"), _str(params, "model")
        condition = _str(params, "condition", CLOSED_BOOK)
        if not split or not model:
            return {"error": "a curve needs a split and a model"}
        # Checked against the index rather than caught off the read, so a pool with no sweep, no
        # pageview table or no such condition reads as one sentence instead of an ENOENT path.
        known = [r for r in curve_index() if r["split"] == split and r["model_tag"] == model]
        if not known:
            return {"error": f"nothing plottable for {split!r} under {model!r} -- a curve needs "
                             "both a sweep and a pageview table"}
        available = list(known[0]["conditions"])
        # `both` puts the two ladders on one axis, hue carrying the condition -- the webapp's read
        # of what `plots.py acc-vs-geomean-conditions` renders.
        wanted = available if condition == engine.BOTH else [condition]
        if missing := [c for c in wanted if c not in available]:
            return {"error": f"{split} has no {missing[0]} sweep under {model}; it has "
                             f"{', '.join(available)}"}
        runs = [curve_run(split, model, c) for c in wanted]
        wanted = _str(params, "measure", "full")
        chosen = [m for m in engine.measures_for(split) if m["key"] == wanted]
        if not chosen:
            return {"error": f"unknown measure {wanted!r} for {split}"}
        bins = _str(params, "bins", engine.CURVE_BINS)
        return engine.curve(
            runs,
            # An empty `p` is the two endpoints the slider carries, i.e. the min and the max.
            p=_float(params, "p", 0.0),
            measure=chosen[0],
            bins=bins if bins == "decade" else _int(params, "bins", 12),
            min_bin=_int(params, "min_bin", engine.CURVE_MIN_BIN),
            zeros=_str(params, "zeros", "include"),
        )

    # Above the chain guard, since the index build names no chain and the forest names no root.
    if path == "/api/walks/status":
        return walks_state(start=_flag(params, "start"))

    if path == "/api/walks":
        root = _pids(params)
        if unknown := _unknown(root):
            return {"error": f"unknown properties {unknown}"}
        return engine.walks(
            walks_index(), GRAPH, root=root,
            head_class=_str(params, "class"),
            depth=_int(params, "depth", engine.WALK_DEPTH),
            beam=_int(params, "beam", engine.WALK_BEAM),
            # Levels of lead-in, i.e. the hops that arrive at the root rather than leave it.
            back=_int(params, "back", engine.WALK_BACK),
            sort=_str(params, "sort", "answers"),
            # The mining gates are on by default, since a board that showed what a `count` drops
            # would rank paths no pool can be built from.
            gated=not _flag(params, "all"),
            query=_str(params, "q"),
        )

    # The tree draws what the beam had room for; this is everything under the same root, paged.
    if path == "/api/walks/board":
        root = _pids(params)
        if unknown := _unknown(root):
            return {"error": f"unknown properties {unknown}"}
        return engine.walk_board(
            walks_index(), GRAPH, root=root,
            head_class=_str(params, "class"),
            sort=_str(params, "sort", "hops"),
            hops=_int(params, "hops", 0),
            limit=_int(params, "limit", engine.WALK_BOARD_LIMIT),
            offset=max(0, _int(params, "offset", 0)),
            gated=not _flag(params, "all"),
            query=_str(params, "q"),
        )

    pids = _pids(params)
    unknown = _unknown(pids)
    if not pids or unknown:
        return {"error": f"unknown propert{'y' if len(unknown) == 1 else 'ies'} {unknown}"
                if unknown else "no chain given"}

    if path == "/api/chain":
        return engine.chain_detail(GRAPH, pids)
    if path == "/api/spec":
        spec = engine.spec_for(GRAPH, pids, LABELS)
        return {
            "key": spec.key, "question": spec.question_tmpl,
            "sub_questions": list(spec.sub_q_tmpls), "prefixes": list(spec.prefix_q_tmpls),
            "node_names": list(spec.node_names), "terminal_literal": spec.terminal_literal,
            "source": engine.spec_source(spec),
            "generic": [p for p in spec.relations if p not in engine.relgraph.PHRASINGS],
        }
    if path == "/api/measure":
        state = measure_state(pids)
        mode = _str(params, "mode", "structure")
        # Starting is a GET so the whole app stays one verb; it is idempotent per chain.
        if _flag(params, "run") and state["state"] != "running":
            return _start(pids, mode, {"sample_n": _int(params, "sample_n",
                                                        engine.SCREEN_SAMPLE_N)})
        return state
    if path == "/api/build":
        return build_route(pids, params)
    if path in ("/api/next", "/api/prev"):
        rank = engine.rank_next if path == "/api/next" else engine.rank_prev
        return {"rows": rank(
            GRAPH, pids,
            limit=_int(params, "limit", engine.DEFAULT_LIMIT),
            rejected=_flag(params, "rejected"),
            query=_str(params, "q"),
            sort=_str(params, "sort", engine.DEFAULT_SORT),
        )}
    return {"error": f"unknown route {path!r}"}


def _labelled(rows: list[dict], labels: dict[str, str]) -> list[dict]:
    return [{**r, "label": labels.get(r["qid"], "")} for r in rows]


def _finite(value: object) -> object:
    """Null out the NaNs an unscreened candidate carries, since `JSON.parse` rejects them."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    return value


class Handler(BaseHTTPRequestHandler):
    """Static files out of `static/`, everything under `/api/` out of `route`."""

    server_version = "comptail-relgraph"

    def do_GET(self) -> None:  # noqa: N802 — the name is BaseHTTPRequestHandler's
        url = urlparse(self.path)
        if url.path.startswith("/api/"):
            try:
                body = route(url.path, parse_qs(url.query))
            except Exception as exc:  # noqa: BLE001 — a bad chain is a JSON error, not a 500 page
                body = {"error": f"{type(exc).__name__}: {exc}"}
            payload = json.dumps(_finite(body), allow_nan=False).encode()
            self._send(payload, "application/json", 400 if "error" in body else 200)
            return
        self._static(url.path)

    def _static(self, path: str) -> None:
        # A page is an extensionless path, so a link is `/walks` rather than `/walks.html`.
        name = PAGES.get(path.rstrip("/") or "/", path.lstrip("/"))
        target = (STATIC_DIR / name).resolve()
        # A request may not walk out of `static/`, which is the whole of this server's authority.
        if not target.is_file() or STATIC_DIR.resolve() not in target.parents:
            self._send(b"not found", "text/plain", 404)
            return
        kind = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        self._send(target.read_bytes(), kind, 200)

    def _send(self, body: bytes, kind: str, status: int) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: object) -> None:
        """Log to stderr without the default's reverse DNS lookup on every request."""
        print(f"[webapp] {fmt % args}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=9980)
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address, left on loopback so an ssh tunnel is the only way in")
    ap.add_argument("--offline", action="store_true",
                    help="never fetch class labels, leaving cached ones and bare QIDs")
    ap.add_argument("--allow-remote-endpoint", action="store_true",
                    help="permit a non-local QLever, which is the one way a query leaves this host")
    args = ap.parse_args()

    # Every measure/screen/build query goes to this endpoint, so a stale env is the one way this
    # app reaches the network at all — it is a refusal to start rather than a warning nobody reads.
    local = WDQS_ENUM_URL.startswith(("http://localhost", "http://127.0.0.1"))
    if not local and not args.allow_remote_endpoint:
        sys.exit(f"[webapp] endpoint={WDQS_ENUM_URL} is not local — set COMPTAIL_WDQS_ENUM_URL to "
                 "your QLever instance, e.g. http://localhost:7001, or pass "
                 "--allow-remote-endpoint to send every query off this host")
    print(f"[webapp] endpoint={WDQS_ENUM_URL}", file=sys.stderr)

    global GRAPH, LABELS
    print("[webapp] loading the relation graph…", file=sys.stderr)
    GRAPH = engine.load()
    LABELS = engine.ClassLabels(online=not args.offline)
    axis = engine.pageview_axis()
    print(f"[webapp] {len(GRAPH.props):,} properties, {len(GRAPH.usable()):,} usable, "
          f"{sum(p.counted for p in GRAPH.props.values()):,} measured", file=sys.stderr)
    print(f"[webapp] popularity axis={axis['agent']} {axis['window']}"
          + (f" (falling back to {', '.join(axis['fallback_agents'])})"
             if axis["fallback_agents"] else "")
          + ("" if axis["stocked"] else "  *** the local cache holds NO titles under this agent"
             + (f"; it holds {', '.join(axis['other_agents'])} — set COMPTAIL_PAGEVIEWS_AGENT "
                "to read the dump" if axis["other_agents"] else "") + " ***"),
          file=sys.stderr)
    print(f"[webapp] http://{args.host}:{args.port}/", file=sys.stderr, flush=True)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[webapp] stopped", file=sys.stderr)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
