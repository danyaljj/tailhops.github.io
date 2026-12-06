"""Where a split's files live: `data/{n}-hop/{split}/`, sorted by chain length and then by name."""

from __future__ import annotations

from pathlib import Path

from comptail.config import DATA_DIR
from comptail.data.naming import base_split, check_not_legacy, hop_dir, variant_of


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
    """The pageview table beside its items, as csv or parquet."""
    return freq_table_base(split, create=create, root=root).with_suffix(f".{ext}")


def splits_with_freq_table(root: Path | str | None = None) -> list[str]:
    """Every split slug that already has a pageview table, subsets included, in path order."""
    base = Path(root or DATA_DIR)
    out = []
    for csv_path in sorted(base.glob("*-hop/*/freq_table*.csv")):
        variant = csv_path.stem[len("freq_table"):]
        out.append(csv_path.parent.name + variant)
    return out


def audit_dir(*, create: bool = False, root: Path | str | None = None) -> Path:
    """Where the split-level audit writes its table, beside the hop directories it reads."""
    path = Path(root or DATA_DIR) / "audit"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path
