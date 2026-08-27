"""A dependency-free JSON API plus static page over `webapp.engine`, run from the repo root as
`python -m webapp.server`.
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

from comptail.config import WDQS_ENUM_URL
from comptail.data import relgraph
from webapp import engine

STATIC_DIR = Path(__file__).parent / "static"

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
# The mined walks cost ~25 s and ~560 MB to index, so they are built once and every later request
# reads the same tree; the lock is what makes a second caller wait rather than build it twice.
WALKS: engine.Walks | None = None
WALKS_LOCK = threading.Lock()


def walks_index() -> engine.Walks:
    """The mined prefix tree, built on first use and kept for the life of the process."""
    global WALKS
    with WALKS_LOCK:
        if WALKS is None:
            started = time.time()
            built = engine.load_walks()
            print(f"[webapp] indexed {len(built.rows):,} mined walks over "
                  f"{len(built.class_rows):,} head classes in {time.time() - started:.0f}s",
                  file=sys.stderr, flush=True)
            WALKS = built
    return WALKS


def run_job(pids: list[str], mode: str, opts: dict) -> None:
    """Run one job on a worker thread and fold whatever it produced back into the graph, `pids`
    being the chain for every mode but `combination`, whose key names the whole shape.
    """
    key = tuple(pids)
    session = requests.Session()
    outcome: dict = {}
    try:
        with WORKER:
            with LOCK:
                RUNNING[key]["phase"] = "running"
            if mode == "combination":
                # The legs travel in `opts`, since the whole question is what is measured here and
                # the job key is only the shape it is filed under.
                result = engine.measure_parallel(opts["combinator"], opts["legs"], session)
                with LOCK:
                    engine.append_parallel(result)
                    GRAPH.parallel = engine.load_all_parallel()
                outcome = {"combination": engine.combination_row(result)}
                print(f"[webapp] measured {result.combinator} {result.legs}: pool={result.pool:,} "
                      f"in {result.seconds:.1f}s {result.error}", file=sys.stderr, flush=True)
            elif mode == "build":
                # The spec was resolved in the request thread, so a bad one is a 400 and not a
                # stderr line nobody sees.
                spec = opts["spec"]
                built = engine.build_dataset(spec, session=session, keep=opts["keep"],
                                             overwrite=opts["overwrite"])
                outcome = {"build": built}
                print(f"[webapp] built {spec.key}: {built['items']:,} items -> "
                      f"{built['pool']['path']}, {built['freq_rows']:,} pageview rows",
                      file=sys.stderr, flush=True)
            elif mode == "screen":
                report = engine.screen_chain(engine.spec_for(GRAPH, pids, LABELS),
                                             sample_n=opts["sample_n"], session=session)
                with LOCK:
                    # Re-read rather than patch, so the app and the CLI see one report.
                    GRAPH.known = engine.known_chains()
                outcome = {"screen": {"per_cell": report["per_cell"],
                                      "failures": report["failures"]}}
                print(f"[webapp] screened {'>'.join(pids)}: per_cell={report['per_cell']:,.0f} "
                      f"{report['failures'] or 'PASS'}", file=sys.stderr, flush=True)
            else:
                result = engine.measure_chain(engine.spec_for(GRAPH, pids, LABELS), session)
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


def combination_key(legs: list[list[str]], combinator: str) -> list[str]:
    """The `RUNNING`/`FINISHED` key a combination job is filed under, which names the whole shape
    rather than one leg so a leg's own measurement can run beside it.
    """
    return [combinator, "|".join(">".join(leg) for leg in legs)]


def combination_route(legs: list[list[str]], params: dict[str, list[str]]) -> dict:
    """Whatever is known about one combination: a job in flight, or the row already on disk."""
    combinator = _str(params, "combinator", "compare")
    try:
        combo = engine.Combinator(combinator)
    except ValueError:
        return {"error": f"unknown combinator {combinator!r}"}
    if len(legs) < 2:
        return {"error": "a combination needs at least two legs"}
    key = combination_key(legs, combo.value)
    with LOCK:
        job = RUNNING.get(tuple(key))
        known = GRAPH.parallel.get(("|".join(">".join(leg) for leg in legs), combo.value))
    if job:
        return {"state": "running", "mode": job["mode"],
                "elapsed": round(time.time() - job["started"]),
                "queued": max(len(RUNNING) - 1, 0)}
    if _flag(params, "run"):
        return _start(key, "combination", {"legs": legs, "combinator": combo})
    if known is None:
        return {"state": "none"}
    return {"state": "error" if known.error else "done",
            "combination": engine.combination_row(known)}


def measure_state(pids: list[str]) -> dict:
    """Whatever is known about one chain: a job in flight, or the measurement already on disk."""
    key = tuple(pids)
    with LOCK:
        job = RUNNING.get(key)
        if job:
            return {"state": "running", "mode": job["mode"],
                    "elapsed": round(time.time() - job["started"]),
                    "queued": max(len(RUNNING) - 1, 0)}
        result = GRAPH.measured.get(key)
    if result is None:
        return {"state": "none"}
    return {"state": "error" if result.error else "done",
            "measurement": engine.measurement_row(result)}


def _start(pids: list[str], mode: str, opts: dict) -> dict:
    """Queue one job for a chain and report it as running, whatever the job is."""
    with LOCK:
        RUNNING[tuple(pids)] = {"mode": mode, "started": time.time(), "phase": "queued"}
    threading.Thread(target=run_job, daemon=True, args=(pids, mode, opts)).start()
    return {"state": "running", "mode": mode, "elapsed": 0, "queued": max(len(RUNNING) - 1, 0)}


def build_state(pids: list[str]) -> dict:
    """A build in flight, or whatever the last one on this chain reported."""
    key = tuple(pids)
    with LOCK:
        job = RUNNING.get(key)
        if job:
            return {"state": "running", "mode": job["mode"],
                    "elapsed": round(time.time() - job["started"]),
                    "queued": max(len(RUNNING) - 1, 0)}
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
    return {**info, **_start(pids, "build", {"spec": spec, "keep": keep,
                                             "overwrite": _flag(params, "overwrite")})}



def _pids(params: dict[str, list[str]]) -> list[str]:
    """The chain a request names, as the `P57>P69` form the UI keeps in its URL."""
    raw = (params.get("relations") or [""])[0]
    return [p for p in raw.replace(",", ">").split(">") if p]


def _legs(params: dict[str, list[str]]) -> list[list[str]]:
    """The legs a parallel request names, as the `P57>P19|P50>P569` form the UI keeps in its URL."""
    raw = (params.get("legs") or [""])[0]
    return [leg for part in raw.split("|")
            if (leg := [p for p in part.replace(",", ">").split(">") if p])]


def _int(params: dict[str, list[str]], name: str, default: int) -> int:
    try:
        return int((params.get(name) or [str(default)])[0])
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
            "calibration": engine.calibration(GRAPH),
            "known": [{"relations": ">".join(k), **v}
                      for k, entries in GRAPH.known.items() for v in entries],
        }
    if path == "/api/properties":
        # No limit by default: all 1,846 hop-capable properties are ~460 KB and the point is that
        # nothing is hidden.
        found = engine.search_properties(GRAPH, _str(params, "q"), _int(params, "limit", 0),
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

    # Placed above the chain guard, since the forest view names no chain at all.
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

    # Placed above the chain guard, since a parallel request names legs rather than one chain.
    if path in ("/api/parallel", "/api/parallel/measure"):
        legs = _legs(params)
        unknown = _unknown([p for leg in legs for p in leg])
        if not legs or unknown:
            return {"error": f"unknown properties {unknown}" if unknown else "no legs given"}
        if path == "/api/parallel/measure":
            return combination_route(legs, params)
        combinator = _str(params, "combinator", "compare")
        try:
            return engine.parallel_detail(GRAPH, legs, combinator, LABELS,
                                          _str(params, "order", "min"))
        except ValueError as exc:
            return {"error": str(exc)}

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
        # The other legs travel with the request, so a branch restricts what is offered here.
        legs = _legs(params)
        branch = (engine.branch_from(legs, _int(params, "focus", 0),
                                     _str(params, "combinator", "compare"))
                  if len(legs) > 1 and not _unknown([p for leg in legs for p in leg]) else None)
        return {"rows": rank(
            GRAPH, pids,
            limit=_int(params, "limit", engine.DEFAULT_LIMIT),
            rejected=_flag(params, "rejected"),
            query=_str(params, "q"),
            sort=_str(params, "sort", engine.DEFAULT_SORT),
            branch=branch,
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
        name = "index.html" if path in ("/", "") else path.lstrip("/")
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
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address, left on loopback so an ssh tunnel is the only way in")
    ap.add_argument("--offline", action="store_true",
                    help="never fetch class labels, leaving cached ones and bare QIDs")
    args = ap.parse_args()

    # Every measure/screen/build query goes to this endpoint, same as the slurm jobs — printed
    # loudly here because the webapp has no other place a stale env leaves a visible trace.
    local = WDQS_ENUM_URL.startswith(("http://localhost", "http://127.0.0.1"))
    print(f"[webapp] endpoint={WDQS_ENUM_URL}"
          + ("" if local else "  *** NOT LOCAL — set COMPTAIL_WDQS_ENUM_URL to your QLever "
                               "instance, e.g. http://localhost:7001, or every query leaves the "
                               "host ***"), file=sys.stderr)

    global GRAPH, LABELS
    print("[webapp] loading the relation graph…", file=sys.stderr)
    GRAPH = engine.load()
    LABELS = engine.ClassLabels(online=not args.offline)
    print(f"[webapp] {len(GRAPH.props):,} properties, {len(GRAPH.usable()):,} usable, "
          f"{sum(p.counted for p in GRAPH.props.values()):,} measured", file=sys.stderr)
    print(f"[webapp] http://{args.host}:{args.port}/", file=sys.stderr, flush=True)
    # Indexed in the background so the walks page is usually ready by the time it is opened, the
    # request path waiting on the same lock when it is not.
    threading.Thread(target=walks_index, daemon=True).start()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[webapp] stopped", file=sys.stderr)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
