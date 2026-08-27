"""The one-shot move from the flat `wd_*` layout to `data/{n}-hop/{pool}/`, rewriting the slug
wherever an artifact embeds it.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from comptail.config import DATA_DIR, FIGURES_DIR, ROOT
from comptail.data.naming import (
    LEGACY_SLUGS,
    VARIANT_SUFFIXES,
    hop_dir,
    variant_of,
)
from comptail.data.paths import RESULTS_DIRNAME, pool_dir

# Screener candidates retired by the same rename, which were never built into pools.
LEGACY_CANDIDATES: dict[str, str] = {
    "wd_album_performer_birthplace": "album_performer_birthplace",
    "wd_composition_composer_birthplace": "composition_composer_birthplace",
    "wd_artwork_creator_birthplace": "artwork_creator_birthplace",
    "wd_film_director_school": "film_director_school_year",
}
# The flat filename prefixes the old layout used, each becoming a file inside the pool directory.
_FLAT_KINDS = ("items", "freq_table", "results", "traces", "judged")
# A slug embedded in json, as either a whole value or an `item_id` prefix.
_SLUG_IN_JSON = re.compile(r'"(wd_[a-z0-9_]+)(["\-])')
# Columns that carry a bare slug in a csv or parquet table.
_SLUG_COLUMNS = ("dataset", "key", "candidate")
# The formats whose contents embed a slug; anything else is moved and left alone.
_REWRITABLE = (".jsonl", ".json", ".csv", ".parquet")
# Superseded snapshots of an earlier migration, moved but never rewritten.
_BACKUP_MARKER = ".pre-"


def slug_map() -> dict[str, str]:
    """Every retired slug and its replacement, each pool followed by its subsets, longest first so
    a prefix never shadows a longer name.
    """
    out: dict[str, str] = {}
    for old, new in {**LEGACY_SLUGS, **LEGACY_CANDIDATES}.items():
        out[old] = new
        for suffix in VARIANT_SUFFIXES:
            out[old + suffix] = new + suffix
    return dict(sorted(out.items(), key=lambda kv: -len(kv[0])))


SLUGS = slug_map()


def longest_match(text: str) -> str | None:
    """The retired slug `text` starts with, longest first."""
    return next((old for old in SLUGS if text.startswith(old)), None)


def rename_in_name(name: str) -> str:
    """A filename with the first retired slug it contains replaced."""
    for old, new in SLUGS.items():
        if old in name:
            return name.replace(old, new)
    return name


def rewritable(path: Path) -> bool:
    """Whether a moved file's contents should be rewritten, sparing an earlier migration's
    snapshots.
    """
    return path.suffix in _REWRITABLE and _BACKUP_MARKER not in path.name


@dataclass(frozen=True)
class Move:
    """One artifact's old and new location."""

    src: Path
    dst: Path


def _variant_suffix(dataset: str) -> str:
    """The filename tail a subset carries inside its pool directory."""
    variant = variant_of(dataset)
    return f"_{variant}" if variant else ""


def current_pools() -> list[str]:
    """Pool slugs that are already correct, which still have to move into the hop layout."""
    from comptail.data import chain_pools, twohop_pools

    pools = [*twohop_pools(), *chain_pools()]
    return sorted(pools, key=len, reverse=True)


def split_slug(rest: str) -> tuple[str, str] | None:
    """`(new slug, filename tail)` for a flat file, whether its slug was retired or already
    correct.
    """
    old = longest_match(rest)
    if old is not None:
        return SLUGS[old], rest[len(old):]
    for pool in current_pools():
        for variant in ("", *VARIANT_SUFFIXES):
            slug = pool + variant
            if rest.startswith(slug):
                return slug, rest[len(slug):]
    return None


def plan_flat_files(data_dir: Path) -> list[Move]:
    """The `data/items_*.jsonl` / `data/freq_table_*` files, into their pool directories."""
    moves: list[Move] = []
    for path in sorted(data_dir.glob("*")):
        if path.is_dir():
            continue
        kind = next((k for k in _FLAT_KINDS if path.name.startswith(k + "_")), None)
        if kind is None:
            continue
        split = split_slug(path.name[len(kind) + 1:])
        if split is None:
            continue
        new, tail = split
        dest = pool_dir(new, root=data_dir) / f"{kind}{_variant_suffix(new)}{tail}"
        moves.append(Move(path, dest))
    return moves


def plan_results(data_dir: Path) -> list[Move]:
    """Each sweep directory into `results/{model}/{n}-hop/{dataset}/`."""
    moves: list[Move] = []
    root = data_dir / RESULTS_DIRNAME
    if not root.is_dir():
        return moves
    for model_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for run_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
            if re.fullmatch(r"\d+-hop", run_dir.name):
                continue
            old = longest_match(run_dir.name)
            if old is not None:
                new_name, hop = SLUGS[old] + run_dir.name[len(old):], hop_dir(SLUGS[old])
            else:
                continue
            moves.append(Move(run_dir, model_dir / hop / new_name))
    return moves


def plan_figures(figures_dir: Path) -> list[Move]:
    """Every figure directory and filename carrying a retired slug, deepest first so a parent is
    renamed after its children.
    """
    if not figures_dir.is_dir():
        return []
    paths = sorted(figures_dir.rglob("*"), key=lambda p: (-len(p.parts), p.name))
    return [
        Move(p, p.with_name(rename_in_name(p.name)))
        for p in paths if rename_in_name(p.name) != p.name
    ]


def in_place_tables(data_dir: Path) -> list[Path]:
    """Tables that keep their location but still name a retired slug in a column."""
    return [p for p in (data_dir / "screen_report.csv",) if p.is_file()]


def _legacy_slug(text: str) -> str:
    """The pre-rename `relgraph.slug`, kept here because reading an old generated key means
    reproducing the rule that wrote it.
    """
    out = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return f"n_{out}" if not out or out[0].isdigit() else out


def _split_generated_key(key: str, relations: str, labels: dict[str, str]) -> str | None:
    """The head name inside an old generated key, by stripping the relation labels it ends with,
    or None when the key was not written by that generator.
    """
    pids = re.findall(r"P\d+", relations)
    if not pids or any(pid not in labels for pid in pids):
        return None
    tail = "_" + "_".join(_legacy_slug(labels[pid]) for pid in pids)
    if not key.startswith("wd_") or not key.endswith(tail):
        return None
    return key[len("wd_"):-len(tail)]


def generated_key_map(rows: list[dict], labels: dict[str, str]) -> dict[str, str]:
    """Old generated candidate keys mapped to what the generator names them now, leaving out any
    name two different skeletons would claim so a rerun re-screens rather than mis-matches.
    """
    from comptail.data.relgraph import slug

    renamed: dict[str, str] = {}
    claimed: dict[str, set[str]] = {}
    for row in rows:
        key, relations = row.get("key", ""), row.get("relations", "")
        head = _split_generated_key(key, relations, labels)
        if head is None:
            continue
        pids = re.findall(r"P\d+", relations)
        names = [slug(head.replace("_", " ")), *(slug(labels[pid]) for pid in pids)]
        new = "_".join(names)
        renamed[key] = new
        claimed.setdefault(new, set()).add(relations)
    return {old: new for old, new in renamed.items() if len(claimed[new]) == 1}


def rewrite_screen_report(path: Path) -> int:
    """The screen report's `key` column: retired pool slugs remapped, and the generated candidate
    keys regenerated under the current naming.
    """
    from comptail.data.relgraph import load_properties

    labels = {pid: prop.label for pid, prop in load_properties().items()}
    df = _swap_frame(pd.read_csv(path))
    generated = generated_key_map(df.to_dict("records"), labels)
    df["key"] = df["key"].map(lambda v: generated.get(v, v))
    df.to_csv(path, index=False)
    return len(generated)


def rewrite_json_lines(path: Path) -> int:
    """Rewrite every embedded slug in a json or jsonl file, returning the lines touched."""
    tmp = path.with_name(path.name + ".rename-tmp")
    touched = 0

    def swap(m: re.Match[str]) -> str:
        return f'"{SLUGS.get(m.group(1), m.group(1))}{m.group(2)}'

    with path.open(encoding="utf-8") as fin, tmp.open("w", encoding="utf-8") as fout:
        for line in fin:
            new = _SLUG_IN_JSON.sub(swap, line)
            touched += new != line
            fout.write(new)
    tmp.replace(path)
    return touched


def _swap_item_id(value: object) -> object:
    """One `{dataset}-{qid}` id with its retired prefix replaced."""
    if not isinstance(value, str) or "-" not in value:
        return value
    head, _, rest = value.partition("-")
    return f"{SLUGS[head]}-{rest}" if head in SLUGS else value


def _swap_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The slug columns and the `item_id` prefix, remapped in a loaded table."""
    for column in _SLUG_COLUMNS:
        if column in df.columns:
            df[column] = df[column].map(lambda v: SLUGS.get(v, v))
    if "item_id" in df.columns:
        df["item_id"] = df["item_id"].map(_swap_item_id)
    return df


def rewrite_table(path: Path) -> int:
    """Rewrite the slug columns of a csv or parquet table, returning its row count."""
    if path.suffix == ".parquet":
        df = _swap_frame(pd.read_parquet(path))
        df.to_parquet(path, index=False)
    else:
        df = _swap_frame(pd.read_csv(path))
        df.to_csv(path, index=False)
    return len(df)


def rewrite_file(path: Path) -> int:
    """Dispatch one artifact to the reader that understands its format."""
    return rewrite_table(path) if path.suffix in (".csv", ".parquet") else rewrite_json_lines(path)


def apply_move(move: Move, *, backup: bool, stamp: str) -> int:
    """Move one path, then rename and rewrite whatever it now holds, returning files rewritten."""
    move.dst.parent.mkdir(parents=True, exist_ok=True)
    move.src.rename(move.dst)
    targets = [move.dst] if move.dst.is_file() else sorted(move.dst.rglob("*"))
    done = 0
    for path in targets:
        if not path.is_file():
            continue
        renamed = path.with_name(rename_in_name(path.name))
        if renamed != path:
            path.rename(renamed)
            path = renamed
        if not rewritable(path):
            continue
        if backup:
            shutil.copy2(path, path.with_name(f"{path.name}.pre-rename-{stamp}"))
        rewrite_file(path)
        done += 1
    return done


def _show(path: Path) -> str:
    """A path relative to the repo root when it sits inside it, for a readable plan."""
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true", help="write; default is a dry run")
    ap.add_argument("--no-backup", action="store_true",
                    help="skip the .pre-rename-<ts> copy of every rewritten file")
    ap.add_argument("--no-figures", action="store_true", help="leave figures/ alone")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = ap.parse_args()

    moves = plan_flat_files(args.data_dir) + plan_results(args.data_dir)
    if not args.no_figures:
        moves += plan_figures(args.figures_dir)
    in_place = in_place_tables(args.data_dir)
    if not moves and not in_place:
        print("nothing to rename — the tree is already in the hop layout")
        return

    for move in moves:
        print(f"  {_show(move.src)}\n    -> {_show(move.dst)}")
    for path in in_place:
        print(f"  {_show(path)}\n    -> rewritten in place")
    if not args.apply:
        print(f"\n{len(moves)} moves, {len(in_place)} in-place rewrites — pass --apply to write")
        return

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    manifest, rewritten, regenerated = [], 0, 0
    for move in moves:
        rewritten += apply_move(move, backup=not args.no_backup, stamp=stamp)
        manifest.append({"src": str(move.src), "dst": str(move.dst)})
    for path in in_place:
        if not args.no_backup:
            shutil.copy2(path, path.with_name(f"{path.name}.pre-rename-{stamp}"))
        regenerated += rewrite_screen_report(path)
        rewritten += 1
    record = args.data_dir / f"rename-manifest-{stamp}.json"
    record.write_text(json.dumps(manifest, indent=2))
    print(f"\n{len(moves)} moves, {rewritten} files rewritten "
          f"({regenerated} generated candidate keys), recorded in {_show(record)}")


if __name__ == "__main__":
    main()
