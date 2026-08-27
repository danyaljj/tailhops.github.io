"""Pageview totals rebuilt from Wikimedia's monthly dumps, so the popularity axis costs no API
calls.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

from comptail.config import (
    CACHE_DIR,
    PAGEVIEWS_END,
    PAGEVIEWS_PROJECT,
    PAGEVIEWS_START,
    PAGEVIEWS_USER_AGENT,
)
from comptail.freq.cache import CountCache

# Wikimedia's per-article monthly dump, split by agent class rather than by project.
DUMP_URL = (
    "https://dumps.wikimedia.org/other/pageview_complete/monthly/"
    "{year}/{year}-{month}/pageviews-{ym}-{agent}.bz2"
)
# The three agent classes whose sum is the REST API's `all-agents`.
AGENTS = ("user", "spider", "automated")
# Wikimedia stopped publishing the spider dump after this month, so see CLAUDE.md on `all-agents`.
SPIDER_LAST_MONTH = "202302"
# The dumps host admits about this many concurrent connections before it 429s.
DEFAULT_JOBS = 3
DUMP_DIR = CACHE_DIR / "pvdump"
# A real month of enwiki is hundreds of MB, so anything this small means the filter matched
# nothing.
MIN_PART_BYTES = 1_000_000
# Row layout is `wiki_code title page_id access count daily`, so a title never contains a space.
# A null page_id is NOT a validity flag — every mobile-app row has one — so it must not be filtered.
_FILTER_AWK = (
    'NF >= 5 && $1 == wiki { n[$2] += $5 }'
    ' END { for (t in n) print t "\\t" n[t] }'
)
# Collapse a merged run of one title, which is what turns 108 sorted parts into one total.
_SUM_AWK = (
    'BEGIN { FS = OFS = "\\t" }'
    ' $1 != prev { if (NR > 1) print prev, n; prev = $1; n = 0 }'
    ' { n += $2 }'
    ' END { if (NR > 0) print prev, n }'
)


def months(start: str = PAGEVIEWS_START, end: str = PAGEVIEWS_END) -> list[str]:
    """Every `YYYYMM` in the inclusive window, which is exactly the set of dumps to fetch."""
    year, month = int(start[:4]), int(start[4:6])
    end_year, end_month = int(end[:4]), int(end[4:6])
    out: list[str] = []
    while (year, month) <= (end_year, end_month):
        out.append(f"{year:04d}{month:02d}")
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return out


@dataclass(frozen=True)
class Part:
    """One dump file and the sorted `title<TAB>count` table it is filtered down to."""

    ym: str
    agent: str
    root: Path = DUMP_DIR

    @property
    def url(self) -> str:
        return DUMP_URL.format(year=self.ym[:4], month=self.ym[4:6], ym=self.ym, agent=self.agent)

    @property
    def path(self) -> Path:
        return self.root / f"part-{self.ym}-{self.agent}.tsv.gz"

    @property
    def tmp_path(self) -> Path:
        """Where the pipeline writes, so a killed fetch never leaves a truncated part in place."""
        return Path(str(self.path) + ".tmp")

    @property
    def done(self) -> bool:
        return self.path.exists() and self.path.stat().st_size > 0


def plan(
    start: str = PAGEVIEWS_START,
    end: str = PAGEVIEWS_END,
    agents: Sequence[str] = AGENTS,
    root: Path = DUMP_DIR,
) -> list[Part]:
    """Every part the window needs, month-major so a partial fetch covers whole months first."""
    return [Part(ym, agent, root) for ym in months(start, end) for agent in agents]


def unpublished(parts: Sequence[Part]) -> list[Part]:
    """The parts Wikimedia never published, which is the spider dump past `SPIDER_LAST_MONTH`."""
    return [p for p in parts if p.agent == "spider" and p.ym > SPIDER_LAST_MONTH]


def _gzip_reader() -> str:
    """`pigz` where it exists, since the merge decompresses ~365 GB of parts."""
    return "pigz" if shutil.which("pigz") else "gzip"


def _gzip_writer(level: int = 1) -> str:
    return f"pigz -{level} -p 4" if shutil.which("pigz") else f"gzip -{level}"


def fetch_command(
    part: Part,
    wiki: str = PAGEVIEWS_PROJECT,
    user_agent: str = PAGEVIEWS_USER_AGENT,
    sort_mem: str = "4G",
) -> str:
    """The streaming pipeline for one part, which never lands the raw dump on disk."""
    tmp = shlex.quote(str(part.tmp_path))
    return (
        "set -o pipefail; "
        f"curl -sS --fail --retry 5 --retry-delay 10 --retry-all-errors "
        f"-A {shlex.quote(user_agent)} {shlex.quote(part.url)}"
        " | bzip2 -dc"
        f" | gawk -v wiki={shlex.quote(wiki)} {shlex.quote(_FILTER_AWK)}"
        f" | LC_ALL=C sort -t$'\\t' -k1,1 -S {shlex.quote(sort_mem)}"
        f" | {_gzip_writer()} > {tmp}"
    )


def fetch_part(
    part: Part,
    wiki: str = PAGEVIEWS_PROJECT,
    user_agent: str = PAGEVIEWS_USER_AGENT,
    sort_mem: str = "4G",
    min_bytes: int = MIN_PART_BYTES,
) -> int:
    """Run one part's pipeline, renaming into place only on success, and return its byte size."""
    part.path.parent.mkdir(parents=True, exist_ok=True)
    cmd = fetch_command(part, wiki, user_agent, sort_mem)
    proc = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    if proc.returncode != 0:
        part.tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"{part.ym}/{part.agent} failed: {proc.stderr.strip()[:400]}")
    size = part.tmp_path.stat().st_size
    if size < min_bytes:
        part.tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"{part.ym}/{part.agent} is implausibly small ({size} bytes) — check the wiki code"
        )
    part.tmp_path.rename(part.path)
    return size


def fetch_all(
    parts: Sequence[Part],
    jobs: int = DEFAULT_JOBS,
    wiki: str = PAGEVIEWS_PROJECT,
    user_agent: str = PAGEVIEWS_USER_AGENT,
    sort_mem: str = "4G",
) -> list[Part]:
    """Fetch every missing part, returning the ones that failed so a rerun retries only those."""
    todo = [p for p in parts if not p.done]
    print(f"[pvdump] {len(parts) - len(todo)}/{len(parts)} parts already on disk, "
          f"fetching {len(todo)} with {jobs} jobs", file=sys.stderr, flush=True)
    failed: list[Part] = []

    def _one(part: Part) -> None:
        started = time.monotonic()
        try:
            size = fetch_part(part, wiki, user_agent, sort_mem)
        except RuntimeError as exc:
            failed.append(part)
            print(f"[pvdump] FAIL {part.ym}/{part.agent}: {exc}", file=sys.stderr, flush=True)
            return
        print(f"[pvdump] {part.ym}/{part.agent} -> {size / 1e6:.0f} MB "
              f"in {time.monotonic() - started:.0f}s", file=sys.stderr, flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(_one, todo))
    return failed


def merge_command(parts: Sequence[Part], dst: Path, sort_mem: str = "8G") -> str:
    """Sum the sorted parts with `sort -m`, so peak memory is flat in the number of parts."""
    reader = _gzip_reader()
    inputs = " ".join(f"<({reader} -dc {shlex.quote(str(p.path))})" for p in parts)
    # Without a batch size >= the input count sort merges in passes, spooling tens of GB to TMPDIR.
    batch = max(len(parts), 16)
    return (
        "set -o pipefail; "
        f"LC_ALL=C sort -m -t$'\\t' -k1,1 --batch-size={batch} -S {shlex.quote(sort_mem)} {inputs}"
        f" | gawk {shlex.quote(_SUM_AWK)}"
        f" | {_gzip_writer(6)} > {shlex.quote(str(dst) + '.tmp')}"
    )


def merge_parts(parts: Sequence[Part], dst: Path, sort_mem: str = "8G") -> Path:
    """Merge every part into one `title<TAB>total` table over the whole window."""
    missing = [p for p in parts if not p.done]
    if missing:
        raise RuntimeError(f"{len(missing)} parts missing, e.g. {missing[0].path.name}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(dst) + ".tmp")
    proc = subprocess.run(["bash", "-c", merge_command(parts, dst, sort_mem)],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"merge failed: {proc.stderr.strip()[:400]}")
    tmp.rename(dst)
    return dst


def normalize_title(raw: str) -> str:
    """The dump's title as the pageviews cache keys it: percent-decoded, underscores as spaces."""
    return unquote(raw, errors="replace").replace("_", " ")


def iter_merged(path: Path) -> Iterator[tuple[str, int]]:
    """Stream the merged table as `(raw title, total)` pairs."""
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            raw, _, count = line.rstrip("\n").partition("\t")
            if raw and count:
                yield raw, int(count)


def normalized_totals(rows: Iterable[tuple[str, int]]) -> dict[str, int]:
    """Sum under normalized titles, since one page can appear both encoded and literal."""
    out: dict[str, int] = {}
    for raw, count in rows:
        title = normalize_title(raw)
        out[title] = out.get(title, 0) + count
    return out


def agent_label(agents: Sequence[str] = AGENTS) -> str:
    """The cache's agent slot for an agent set, which is the API's own name only when all three."""
    return "all-agents" if set(agents) == set(AGENTS) else "+".join(sorted(agents))


def cache_index(
    project: str = PAGEVIEWS_PROJECT,
    start: str = PAGEVIEWS_START,
    end: str = PAGEVIEWS_END,
    agents: Sequence[str] = AGENTS,
) -> str:
    """The pageviews cache's index slot, whose agent half must name what was actually summed."""
    return f"pageviews|{project}|all-access|{agent_label(agents)}|{start}-{end}"


def _existing(cache: CountCache, index: str) -> dict[str, int]:
    prefix = f"{index}|views|"
    return {
        json.loads(key[len(prefix):])["title"]: int(value)
        for key, value in cache.items_with_prefix(prefix)
    }


@dataclass
class Comparison:
    """How the dump totals line up with whatever the REST API already put in the cache."""

    compared: int = 0
    agreed: int = 0
    absent: int = 0
    examples: list[tuple[str, int, int]] = field(default_factory=list)

    @property
    def agreement(self) -> float:
        return self.agreed / self.compared if self.compared else float("nan")


def compare_against_api(
    totals: dict[str, int], cache: CountCache, index: str, n_examples: int = 10
) -> Comparison:
    """Check the rebuild against the API rows already on disk, which is free ground truth."""
    out = Comparison()
    for title, prior in _existing(cache, index).items():
        total = totals.get(title)
        if total is None:
            out.absent += 1
            continue
        out.compared += 1
        if total == prior:
            out.agreed += 1
        elif len(out.examples) < n_examples:
            out.examples.append((title, prior, total))
    return out


def verify_against_api(
    totals: dict[str, int],
    agents: Sequence[str] = AGENTS,
    n: int = 200,
    seed: int = 0,
    start: str = PAGEVIEWS_START,
    end: str = PAGEVIEWS_END,
    cache_dir: Path | None = None,
) -> Comparison:
    """Check a sample of the rebuild against live API calls, summing one client per agent."""
    from comptail.freq.pageviews import PageviewsClient

    # A throwaway cache, or a verify run after `load` would read the dump's own number back.
    scratch = Path(cache_dir or tempfile.mkdtemp(prefix="pvdump-verify-")) / "verify.sqlite"
    clients = [
        PageviewsClient(start=start, end=end, agent=a, cache=CountCache(scratch)) for a in agents
    ]
    titles = random.Random(seed).sample(list(totals), min(n, len(totals)))
    out = Comparison()
    for title in titles:
        live = sum(c.views(title) for c in clients)
        out.compared += 1
        if live == totals[title]:
            out.agreed += 1
        elif len(out.examples) < 10:
            out.examples.append((title, live, totals[title]))
    for client in clients:
        client.close()
    return out


def load_into_cache(
    totals: dict[str, int],
    cache: CountCache,
    index: str,
    overwrite: bool = False,
    batch: int = 100_000,
) -> int:
    """Write the totals under the pageviews cache's own key, returning how many rows were
    written.
    """
    existing = set() if overwrite else set(_existing(cache, index))
    written = 0
    pending: list[tuple[str, int]] = []
    for title, total in totals.items():
        if title in existing:
            continue
        pending.append((CountCache.make_key(index, "views", {"title": title}), total))
        if len(pending) >= batch:
            written += cache.put_many(pending)
            pending = []
    return written + cache.put_many(pending)


def _add_window_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--start", default=PAGEVIEWS_START, help="first YYYYMM of the window")
    ap.add_argument("--end", default=PAGEVIEWS_END, help="last YYYYMM of the window")
    ap.add_argument("--root", type=Path, default=DUMP_DIR, help="where parts are kept")
    ap.add_argument("--agents", nargs="+", default=list(AGENTS), choices=list(AGENTS),
                    help="agent classes to sum; `spider` is unpublished past 202302")


def _merged_path(root: Path, start: str, end: str, agents: Sequence[str]) -> Path:
    """The merged table names its agent set, since two agent choices are two different axes."""
    return root / f"enwiki-pageviews-{start}-{end}-{'+'.join(sorted(agents))}.tsv.gz"


def _refuse_unpublished(parts: Sequence[Part]) -> None:
    """Fail in a second rather than five hours in, and name the two complete alternatives."""
    gaps = unpublished(parts)
    if not gaps:
        return
    raise SystemExit(
        f"{len(gaps)} spider dumps in this window were never published (from "
        f"{gaps[0].ym}); Wikimedia stopped after {SPIDER_LAST_MONTH}, so `all-agents` cannot be "
        "rebuilt here. Re-run with --agents user, or --agents user automated."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_status = sub.add_parser("status", help="which parts are on disk")
    _add_window_args(p_status)

    p_fetch = sub.add_parser("fetch", help="stream every dump into a filtered part")
    _add_window_args(p_fetch)
    p_fetch.add_argument("--jobs", type=int, default=DEFAULT_JOBS,
                         help="concurrent downloads; the dumps host 429s past ~3")
    p_fetch.add_argument("--sort-mem", default="4G", help="per-part sort buffer")
    p_fetch.add_argument("--dry-run", action="store_true", help="print the plan and stop")

    p_merge = sub.add_parser("merge", help="sum the parts into one table")
    _add_window_args(p_merge)
    p_merge.add_argument("--sort-mem", default="8G", help="merge sort buffer")

    p_verify = sub.add_parser("verify", help="check a sample of the rebuild against live API calls")
    _add_window_args(p_verify)
    p_verify.add_argument("-n", type=int, default=200, help="titles to sample")
    p_verify.add_argument("--seed", type=int, default=0, help="sampling seed")

    p_load = sub.add_parser("load", help="write the totals into the pageviews cache")
    _add_window_args(p_load)
    p_load.add_argument("--cache", type=Path, default=CACHE_DIR / "pageviews.sqlite")
    p_load.add_argument("--overwrite", action="store_true",
                        help="replace API-fetched rows too, rather than only filling gaps")
    p_load.add_argument("--dry-run", action="store_true", help="compare but do not write")
    args = ap.parse_args()

    parts = plan(args.start, args.end, agents=args.agents, root=args.root)
    if args.cmd == "status":
        done = [p for p in parts if p.done]
        merged = _merged_path(args.root, args.start, args.end, args.agents)
        print(f"[pvdump] {len(done)}/{len(parts)} parts under {args.root} "
              f"(agents: {agent_label(args.agents)})")
        for part in parts:
            if not part.done:
                flag = " [never published]" if part in set(unpublished(parts)) else ""
                print(f"  missing {part.ym}/{part.agent}{flag}")
        print(f"[pvdump] merged table {'present' if merged.exists() else 'absent'}: {merged}")
        return

    _refuse_unpublished(parts)
    if args.cmd == "fetch":
        if args.dry_run:
            for part in parts:
                print(f"{'have' if part.done else 'need'}  {part.url}")
            return
        failed = fetch_all(parts, jobs=args.jobs, sort_mem=args.sort_mem)
        if failed:
            print(f"[pvdump] {len(failed)} parts failed — rerun to retry only those",
                  file=sys.stderr)
            raise SystemExit(1)
        print(f"[pvdump] all {len(parts)} parts present", file=sys.stderr)
        return

    if args.cmd == "merge":
        dst = _merged_path(args.root, args.start, args.end, args.agents)
        started = time.monotonic()
        merge_parts(parts, dst, args.sort_mem)
        print(f"[pvdump] merged {len(parts)} parts -> {dst} "
              f"({dst.stat().st_size / 1e6:.0f} MB, {time.monotonic() - started:.0f}s)",
              file=sys.stderr)
        return

    src = _merged_path(args.root, args.start, args.end, args.agents)
    if not src.exists():
        raise SystemExit(f"no merged table at {src} — run `merge` first")
    index = cache_index(start=args.start, end=args.end, agents=args.agents)
    totals = normalized_totals(iter_merged(src))

    if args.cmd == "verify":
        got = verify_against_api(totals, args.agents, args.n, args.seed, args.start, args.end)
        print(f"[pvdump] {got.agreed}/{got.compared} sampled titles match the API exactly "
              f"({got.agreement:.2%})")
        for title, live, total in got.examples:
            print(f"  disagree {title!r}: api={live:,} dump={total:,}")
        raise SystemExit(0 if got.agreed == got.compared else 1)

    cache = CountCache(args.cache)
    cmp_ = compare_against_api(totals, cache, index)
    print(f"[pvdump] {len(totals):,} titles; checked {cmp_.compared:,} against API rows, "
          f"{cmp_.agreement:.4%} exact, {cmp_.absent:,} API titles absent from the dump")
    for title, prior, total in cmp_.examples:
        print(f"  disagree {title!r}: api={prior:,} dump={total:,}")
    if args.dry_run:
        return
    written = load_into_cache(totals, cache, index, overwrite=args.overwrite)
    print(f"[pvdump] wrote {written:,} rows into {args.cache}", flush=True)
    cache.close()


if __name__ == "__main__":
    main()
