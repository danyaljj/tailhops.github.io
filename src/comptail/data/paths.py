"""Where a split's artifacts live — `data/{n}-hop/{pool}/`, so the tree sorts by chain length
then by name and every stage resolves a path the same way.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from comptail.config import CLOSED_BOOK, DATA_DIR, model_tag
from comptail.data.naming import base_split, check_not_legacy, hop_dir, variant_of

# The sweep tree's root under `data/`, kept out of the hop sort because it partitions by model
# first.
RESULTS_DIRNAME = "results"


def _suffix(split: str) -> str:
    """The filename tail a subset carries, e.g. `_stratified`, empty for the whole pool."""
    variant = variant_of(split)
    return f"_{variant}" if variant else ""


def pool_dir(split: str, *, create: bool = False, root: Path | str | None = None) -> Path:
    """The directory holding every artifact of the pool a split belongs to, under `root` when a
    caller supplies its own data directory.
    """
    check_not_legacy(split)
    path = Path(root or DATA_DIR) / hop_dir(split) / base_split(split)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def items_path(split: str, *, create: bool = False, root: Path | str | None = None) -> Path:
    """The frozen item file, e.g. `data/2-hop/work_author_birthplace/items_stratified.jsonl`."""
    return pool_dir(split, create=create, root=root) / f"items{_suffix(split)}.jsonl"


def freq_table_base(split: str, *, create: bool = False, root: Path | str | None = None) -> Path:
    """The pageview table's path without an extension, since the builder writes two formats."""
    return pool_dir(split, create=create, root=root) / f"freq_table{_suffix(split)}"


def freq_table_path(
    split: str, ext: str = "csv", *, create: bool = False, root: Path | str | None = None
) -> Path:
    """The pageview table beside its items, in either of the two formats the pipeline writes."""
    return freq_table_base(split, create=create, root=root).with_suffix(f".{ext}")


def splits_with_freq_table(root: Path | str | None = None) -> list[str]:
    """Every split slug that already has a pageview table, subsets included, in path order."""
    base = Path(root or DATA_DIR)
    out = []
    for csv_path in sorted(base.glob("*-hop/*/freq_table*.csv")):
        variant = csv_path.stem[len("freq_table"):]
        out.append(csv_path.parent.name + variant)
    return out


def results_path(split: str, *, create: bool = False, root: Path | str | None = None) -> Path:
    """The flat results file of an unladdered run, which sits in the pool directory."""
    return pool_dir(split, create=create, root=root) / f"results_{split}.jsonl"


def variant_items_path(
    pool: str, suffix: str, *, create: bool = False, root: Path | str | None = None
) -> Path:
    """A subset's items file named by an arbitrary `--out-suffix`, which need not be a known
    variant.
    """
    return pool_dir(pool, create=create, root=root) / f"items_{suffix}.jsonl"


def variant_freq_base(
    pool: str, suffix: str, *, create: bool = False, root: Path | str | None = None
) -> Path:
    """The same for a subset's pageview table, extension left to the caller."""
    return pool_dir(pool, create=create, root=root) / f"freq_table_{suffix}"


def results_dir(
    split: str,
    model: str,
    effort: str | None,
    *,
    condition: str = CLOSED_BOOK,
    root: Path | str | None = None,
) -> Path:
    """One run's directory, mirroring the data tree's hop-then-name sort under the model slug."""
    check_not_legacy(split)
    return (
        Path(root or DATA_DIR) / RESULTS_DIRNAME / model_tag(model) / hop_dir(split) / split
        / condition / (effort or "default")
    )


# The subdirectory a rung's depth ladder files under, kept INSIDE the rung so every existing
# `{effort}/run_meta.json` completeness glob is untouched by it.
DEPTH_DIRNAME = "depth"


def depth_dir(
    split: str,
    model: str,
    effort: str | None,
    depth: int,
    *,
    condition: str = CLOSED_BOOK,
    create: bool = False,
    root: Path | str | None = None,
) -> Path:
    """One truncation depth of a rung's chain, under that rung's own run directory."""
    if depth < 1:
        raise ValueError(f"depth must be at least 1, got {depth}")
    path = (
        results_dir(split, model, effort, condition=condition, root=root)
        / DEPTH_DIRNAME / str(depth)
    )
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def depth_results_path(
    split: str,
    model: str,
    effort: str | None,
    depth: int,
    *,
    condition: str = CLOSED_BOOK,
    create: bool = False,
    root: Path | str | None = None,
) -> Path:
    """Where one depth's results are frozen, named like every other results file."""
    run = depth_dir(
        split, model, effort, depth, condition=condition, create=create, root=root
    )
    return run / f"results_{split}.jsonl"


# The hop screen's tree, one model-independent sub-question list with one answer set per model.
HOPSCREEN_DIRNAME = "hopscreen"


def hopscreen_root(*, create: bool = False, root: Path | str | None = None) -> Path:
    """The hop screen's root, where the model-independent unique sub-question list lives."""
    path = Path(root or DATA_DIR) / HOPSCREEN_DIRNAME
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def hopscreen_dir(model: str, *, create: bool = False, root: Path | str | None = None) -> Path:
    """One model's screened answers and known vectors, under the same slug as the sweep tree."""
    path = hopscreen_root(root=root) / model_tag(model)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def hop_known_path(
    split: str, model: str, *, create: bool = False, root: Path | str | None = None
) -> Path:
    """One split's per-item known vector, sorted by hop like every other artifact."""
    check_not_legacy(split)
    path = hopscreen_dir(model, root=root) / "known" / hop_dir(split) / f"{split}.csv"
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    return path


def out_path_for(
    split: str,
    backend: str,
    model: str,
    effort: str | None,
    *,
    condition: str = CLOSED_BOOK,
    root: Path | str | None = None,
) -> Path:
    """Where one run's results are written, the sweep tree for a laddered run and a flat file in
    the pool directory otherwise.
    """
    if backend == "openai" or effort is not None:
        run = results_dir(split, model, effort, condition=condition, root=root)
        return run / f"results_{split}.jsonl"
    return results_path(split, root=root)


# What `main` can print, so a slurm file asks for a path instead of rebuilding the layout in bash.
_KINDS = {
    "pool": lambda ds: pool_dir(ds),
    "items": items_path,
    "freq": freq_table_path,
    "freq-parquet": lambda ds: freq_table_path(ds, "parquet"),
    "results": results_path,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=[*_KINDS, "run-glob", "depth-glob"])
    ap.add_argument("split")
    ap.add_argument("--condition", default=CLOSED_BOOK)
    ap.add_argument("--effort", default="*")
    ap.add_argument("--depth", default="*", help="depth-glob only: one truncation depth, or '*'")
    ap.add_argument("--relative", action="store_true", help="print relative to the repo root")
    args = ap.parse_args()

    if args.kind == "depth-glob":
        # The depth ladder's counterpart to run-glob, which the depth sweep's tail gates on.
        path = (
            DATA_DIR / RESULTS_DIRNAME / "*" / hop_dir(args.split) / args.split
            / args.condition / args.effort / DEPTH_DIRNAME / args.depth
        )
    elif args.kind == "run-glob":
        # A glob over every model, which is how the sweep tails check a ladder for completeness.
        path = (
            DATA_DIR / RESULTS_DIRNAME / "*" / hop_dir(args.split) / args.split
            / args.condition / args.effort
        )
    else:
        path = _KINDS[args.kind](args.split)
    print(path.relative_to(Path(DATA_DIR).parent) if args.relative else path)


if __name__ == "__main__":
    main()
