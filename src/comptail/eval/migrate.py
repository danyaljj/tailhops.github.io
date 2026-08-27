"""One-shot rewrite of result and trace files from the retired 2-hop field names to the N-hop
schema, keeping each original as `<name>.pre-nhop-<ts>`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path

from comptail.config import DATA_DIR
from comptail.eval.runner import FULL_HOP

# The composed question's retired label, rewritten to `FULL_HOP` in every trace file.
OLD_FULL_HOP = "2hop"

# A file written this recently is assumed to be an in-flight run, which `--force` overrides.
FRESH_SECONDS = 600


def migrate_result(d: dict) -> dict:
    """One result row in the N-hop schema, synthesizing `correct_hops` from the retired a/b pair."""
    if "correct_full" in d:
        return d
    hops = d.get("correct_hops")
    if hops is None:
        hops = [bool(d["correct_a"]), bool(d["correct_b"])]
    out = {k: v for k, v in d.items() if k not in ("correct_2hop", "correct_a", "correct_b",
                                                   "conf_2hop", "correct_hops",
                                                   "correct_prefixes")}
    out["correct_full"] = bool(d["correct_2hop"])
    out["correct_hops"] = [bool(x) for x in hops]
    out["correct_prefixes"] = [bool(x) for x in d.get("correct_prefixes", [])]
    out["conf_full"] = d.get("conf_2hop")
    return out


def migrate_trace(d: dict) -> dict:
    """One trace row with the composed hop relabelled, everything else untouched."""
    hops = d.get("hops")
    if not isinstance(hops, list):
        return d
    for hop in hops:
        if isinstance(hop, dict) and hop.get("which") == OLD_FULL_HOP:
            hop["which"] = FULL_HOP
    return d


def _check_projection(d: dict, path: Path, lineno: int) -> None:
    """Reject a row whose retired a/b pair disagrees with its own `correct_hops`."""
    hops = d.get("correct_hops")
    if hops is None or "correct_a" not in d or len(hops) < 2:
        return
    if (bool(d["correct_a"]), bool(d["correct_b"])) != (bool(hops[0]), bool(hops[1])):
        raise ValueError(
            f"{path}:{lineno}: correct_a/correct_b disagree with correct_hops[:2] — "
            "refusing to migrate a file whose two accounts already conflict"
        )


def _first_row(path: Path) -> dict | None:
    """The file's first non-blank row, or None when it holds none."""
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                return json.loads(line)
    return None


def needs_migration(path: Path) -> bool:
    """Whether the file's first row still carries a retired field, keyed on the retired name."""
    d = _first_row(path)
    if d is None:
        return False
    if path.name.startswith("traces_"):
        return any(h.get("which") == OLD_FULL_HOP for h in d.get("hops", []))
    return "correct_2hop" in d


def migrate_file(path: Path, *, backup: bool = True) -> int:
    """Rewrite one jsonl in place via a temp file, returning the number of rows migrated."""
    is_trace = path.name.startswith("traces_")
    fn = migrate_trace if is_trace else migrate_result
    tmp = path.with_suffix(path.suffix + ".nhop-tmp")
    n = 0
    try:
        with path.open(encoding="utf-8") as src, tmp.open("w", encoding="utf-8") as dst:
            for lineno, line in enumerate(src, 1):
                if not line.strip():
                    continue
                d = json.loads(line)
                if not is_trace:
                    _check_projection(d, path, lineno)
                dst.write(json.dumps(fn(d), ensure_ascii=False) + "\n")
                n += 1
    except BaseException:
        # Leave the original as the only copy rather than a half-written twin beside it.
        tmp.unlink(missing_ok=True)
        raise
    if backup:
        path.rename(path.with_name(f"{path.name}.pre-nhop-{time.strftime('%Y%m%d-%H%M%S')}"))
    tmp.rename(path)
    return n


def find_files(root: Path) -> Iterator[Path]:
    """Every result and trace jsonl under `root`, backups excluded."""
    for path in sorted(root.rglob("*.jsonl")):
        if path.name.startswith(("results_", "traces_", "judged_")):
            yield path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DATA_DIR / "results",
                    help="tree to scan for results_*.jsonl / traces_*.jsonl")
    ap.add_argument("--apply", action="store_true",
                    help="actually rewrite; without it this only reports what would change")
    ap.add_argument("--force", action="store_true",
                    help=f"migrate even files touched in the last {FRESH_SECONDS}s "
                         "(i.e. in-flight runs)")
    ap.add_argument("--no-backup", action="store_true",
                    help="overwrite in place instead of keeping <name>.pre-nhop-<ts>")
    args = ap.parse_args()

    if not args.root.exists():
        sys.exit(f"no such tree: {args.root}")

    stale, fresh, done = [], [], 0
    for path in find_files(args.root):
        if not needs_migration(path):
            done += 1
            continue
        if not args.force and time.time() - path.stat().st_mtime < FRESH_SECONDS:
            fresh.append(path)
        else:
            stale.append(path)

    print(f"already in the N-hop schema: {done}")
    for path in fresh:
        print(f"SKIP (written <{FRESH_SECONDS}s ago, run still writing?): {path}")
    for path in stale:
        print(f"{'migrate' if args.apply else 'would migrate'}: {path}")

    if not args.apply:
        print(f"\n{len(stale)} file(s) to migrate — re-run with --apply")
        return

    rows = 0
    for path in stale:
        rows += migrate_file(path, backup=not args.no_backup)
    print(f"\nmigrated {len(stale)} file(s), {rows} row(s)")
    if fresh:
        sys.exit(f"{len(fresh)} file(s) skipped as in-flight — re-run after those jobs finish")


if __name__ == "__main__":
    main()
