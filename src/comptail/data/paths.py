"""Where a dataset's artifacts live — `data/{n}-hop/{pool}/`, so the tree sorts by chain length
then by name and every stage resolves a path the same way.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from comptail.config import CLOSED_BOOK, DATA_DIR, model_tag
from comptail.data.naming import base_dataset, check_not_legacy, hop_dir, variant_of

# The sweep tree's root under `data/`, kept out of the hop sort because it partitions by model
# first.
RESULTS_DIRNAME = "results"


def _suffix(dataset: str) -> str:
    """The filename tail a subset carries, e.g. `_stratified`, empty for the whole pool."""
    variant = variant_of(dataset)
    return f"_{variant}" if variant else ""


def pool_dir(dataset: str, *, create: bool = False, root: Path | str | None = None) -> Path:
    """The directory holding every artifact of the pool a dataset belongs to, under `root` when a
    caller supplies its own data directory.
    """
    check_not_legacy(dataset)
    path = Path(root or DATA_DIR) / hop_dir(dataset) / base_dataset(dataset)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def items_path(dataset: str, *, create: bool = False, root: Path | str | None = None) -> Path:
    """The frozen item file, e.g. `data/2-hop/work_author_birthplace/items_stratified.jsonl`."""
    return pool_dir(dataset, create=create, root=root) / f"items{_suffix(dataset)}.jsonl"


def freq_table_base(dataset: str, *, create: bool = False, root: Path | str | None = None) -> Path:
    """The pageview table's path without an extension, since the builder writes two formats."""
    return pool_dir(dataset, create=create, root=root) / f"freq_table{_suffix(dataset)}"


def freq_table_path(
    dataset: str, ext: str = "csv", *, create: bool = False, root: Path | str | None = None
) -> Path:
    """The pageview table beside its items, in either of the two formats the pipeline writes."""
    return freq_table_base(dataset, create=create, root=root).with_suffix(f".{ext}")


def results_path(dataset: str, *, create: bool = False, root: Path | str | None = None) -> Path:
    """The flat results file of an unladdered run, which sits in the pool directory."""
    return pool_dir(dataset, create=create, root=root) / f"results_{dataset}.jsonl"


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
    dataset: str,
    model: str,
    effort: str | None,
    *,
    condition: str = CLOSED_BOOK,
    root: Path | str | None = None,
) -> Path:
    """One run's directory, mirroring the data tree's hop-then-name sort under the model slug."""
    check_not_legacy(dataset)
    return (
        Path(root or DATA_DIR) / RESULTS_DIRNAME / model_tag(model) / hop_dir(dataset) / dataset
        / condition / (effort or "default")
    )


# The subdirectory a rung's depth ladder files under, kept INSIDE the rung so every existing
# `{effort}/run_meta.json` completeness glob is untouched by it.
DEPTH_DIRNAME = "depth"


def depth_dir(
    dataset: str,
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
        results_dir(dataset, model, effort, condition=condition, root=root)
        / DEPTH_DIRNAME / str(depth)
    )
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def depth_results_path(
    dataset: str,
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
        dataset, model, effort, depth, condition=condition, create=create, root=root
    )
    return run / f"results_{dataset}.jsonl"


def out_path_for(
    dataset: str,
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
        run = results_dir(dataset, model, effort, condition=condition, root=root)
        return run / f"results_{dataset}.jsonl"
    return results_path(dataset, root=root)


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
    ap.add_argument("dataset")
    ap.add_argument("--condition", default=CLOSED_BOOK)
    ap.add_argument("--effort", default="*")
    ap.add_argument("--depth", default="*", help="depth-glob only: one truncation depth, or '*'")
    ap.add_argument("--relative", action="store_true", help="print relative to the repo root")
    args = ap.parse_args()

    if args.kind == "depth-glob":
        # The depth ladder's counterpart to run-glob, which the depth sweep's tail gates on.
        path = (
            DATA_DIR / RESULTS_DIRNAME / "*" / hop_dir(args.dataset) / args.dataset
            / args.condition / args.effort / DEPTH_DIRNAME / args.depth
        )
    elif args.kind == "run-glob":
        # A glob over every model, which is how the sweep tails check a ladder for completeness.
        path = (
            DATA_DIR / RESULTS_DIRNAME / "*" / hop_dir(args.dataset) / args.dataset
            / args.condition / args.effort
        )
    else:
        path = _KINDS[args.kind](args.dataset)
    print(path.relative_to(Path(DATA_DIR).parent) if args.relative else path)


if __name__ == "__main__":
    main()
