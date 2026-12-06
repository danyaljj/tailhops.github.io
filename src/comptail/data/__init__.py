"""Building the chains: graph queries, the chain specs, and the items each split holds."""

from __future__ import annotations

from pathlib import Path


def load_pool_items(split: str, path: str | Path | None = None) -> list:
    """One split's items, as chains or as the older two-hop items, whichever its file holds."""
    from comptail.data.paths import items_path
    from comptail.data.split import load_items, load_multihop_items, sniff_item_kind

    source = Path(path) if path is not None else items_path(split)
    if sniff_item_kind(source) == "chain":
        return load_multihop_items(source)
    return load_items(source)
