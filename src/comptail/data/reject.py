"""The one-shot rewrite of the `reject` cell in every skeleton file, once a relation is ruled
unaskable.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from comptail.config import ROOT
from comptail.data import relgraph

# Every skeleton file the cross product and its `extend` passes write, gzipped or not.
_SKELETON_GLOBS = ("skeletons.csv", "skeletons.csv.gz", "skeletons-*hop.csv",
                   "skeletons-*hop.csv.gz")
_BACKUP_MARKER = ".pre-unaskable-"


@dataclass
class Rewrite:
    """One skeleton file's worth of newly rejected rows, by reason."""

    path: Path
    rows: int = 0
    reasons: Counter[str] = field(default_factory=Counter)

    @property
    def changed(self) -> int:
        return sum(self.reasons.values())


def skeleton_files(root: Path | None = None) -> list[Path]:
    """Every skeleton file on disk, backups excluded, shortest chain first."""
    base = root or relgraph.RELGRAPH_DIR
    found = {p for pat in _SKELETON_GLOBS for p in base.glob(pat)
             if _BACKUP_MARKER not in p.name}
    return sorted(found, key=lambda p: (len(p.name), p.name))


def new_reject(row: dict[str, str]) -> str:
    """The unaskable reason a VIABLE row should now carry, empty when it should keep its own."""
    # Only viable rows are rewritten: every junction of one was clean, so the unaskable check that
    # now runs first is the only reason a fresh enumeration could produce — see "Conventions".
    if row.get("reject"):
        return ""
    return relgraph.unaskable(row["relations"].split(">"))


def plan_file(path: Path) -> Rewrite:
    """Count the rows one file would newly reject, without writing anything."""
    out = Rewrite(path=path)
    with relgraph._open_r(path) as fh:
        for row in csv.DictReader(fh):
            out.rows += 1
            if reason := new_reject(row):
                out.reasons[reason.split(":")[-1]] += 1
    return out


def apply_file(path: Path, *, backup: bool, stamp: str) -> Rewrite:
    """Rewrite one file's `reject` cells in place, through a temp file so a kill cannot truncate."""
    out = plan_file(path)
    if not out.changed:
        return out
    if backup:
        shutil.copy2(path, path.with_name(f"{path.name}{_BACKUP_MARKER}{stamp}"))
    tmp = path.with_name(f"{path.name}.rewriting")
    gz = path.suffix == ".gz"
    with relgraph._open_r(path) as src, relgraph._open_w(tmp, gz=gz) as dst:
        reader = csv.DictReader(src)
        names = reader.fieldnames or []
        writer = csv.DictWriter(dst, fieldnames=names)
        writer.writeheader()
        for row in reader:
            if reason := new_reject(row):
                row["reject"] = reason
            writer.writerow(row)
    tmp.replace(path)
    return out


def _show(path: Path) -> str:
    """A path relative to the repo root when it sits inside it, for a readable plan."""
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def print_plan(plans: list[Rewrite]) -> None:
    """The per-file table of what would change, reasons named rather than totalled."""
    print(f"{'file':<34} {'rows':>12} {'newly rejected':>15}  reasons")
    for p in plans:
        reasons = ", ".join(f"{k} {v:,}" for k, v in p.reasons.most_common())
        print(f"{_show(p.path):<34} {p.rows:>12,} {p.changed:>15,}  {reasons or '-'}")


def print_sweep(found: dict[str, tuple[str, relgraph.Property]]) -> None:
    """The label sweep's pending properties as a paste-ready `UNASKABLE` block."""
    if not found:
        print("no property outside UNASKABLE matches the label rules")
        return
    print(f"# {len(found)} properties the label rules rule unaskable that UNASKABLE does not "
          "carry yet")
    for pid, (reason, prop) in sorted(found.items(), key=lambda kv: -kv[1][1].n_rows):
        print(f'    "{pid}": "{reason}",  # {prop.label}  ({prop.n_rows:,} rows)')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true", help="write; default is a dry run")
    ap.add_argument("--no-backup", action="store_true",
                    help=f"skip the {_BACKUP_MARKER}<ts> copy of every rewritten file")
    ap.add_argument("--dir", type=Path, default=None, help="where the skeleton files live")
    ap.add_argument("--sweep", action="store_true",
                    help="sweep the property labels for relations UNASKABLE does not carry yet")
    args = ap.parse_args()

    if args.sweep:
        print_sweep(relgraph.sweep_unaskable(relgraph.load_properties().values()))
        return

    paths = skeleton_files(args.dir)
    if not paths:
        raise SystemExit(f"no skeleton files under {_show(args.dir or relgraph.RELGRAPH_DIR)}")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if not args.apply:
        plans = [plan_file(p) for p in paths]
        print_plan(plans)
        print(f"\n{sum(p.changed for p in plans):,} rows would be newly rejected across "
              f"{len(paths)} files — pass --apply to write")
        return

    done = [apply_file(p, backup=not args.no_backup, stamp=stamp) for p in paths]
    print_plan(done)
    record = (args.dir or relgraph.RELGRAPH_DIR) / f"unaskable-manifest-{stamp}.json"
    record.write_text(json.dumps(
        [{"path": str(p.path), "rows": p.rows, "reasons": dict(p.reasons)} for p in done],
        indent=2))
    print(f"\n{sum(p.changed for p in done):,} rows newly rejected, recorded in {_show(record)}")


if __name__ == "__main__":
    main()
