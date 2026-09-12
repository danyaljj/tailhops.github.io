"""The selectable splits, derived from the chain registries so a new spec needs no list edit."""

from __future__ import annotations

from collections.abc import Iterable

from comptail.data.naming import DEFAULT_SPLIT as DEFAULT_SPLIT
from comptail.data.naming import base_split, n_hops

# A pool's variant subsets are discovered on disk, so a split is selectable exactly when its
# items file exists.
_ITEMS_GLOB = "items*.jsonl"


def _tree_order(slugs: Iterable[str]) -> list[str]:
    """Slugs in the data tree's own order — chain length first, then name."""
    return sorted(slugs, key=lambda s: (n_hops(s), s))


def twohop_pools() -> list[str]:
    """The pools whose items load as `TwoHopItem`s."""
    from comptail.data.templated import SCHEMAS

    return _tree_order(SCHEMAS)


def chain_pools() -> list[str]:
    """The pools whose items load as `MultiHopItem`s, at any chain length."""
    from comptail.data.chains import CHAIN_SPECS

    return _tree_order(CHAIN_SPECS)


def graph_pools() -> list[str]:
    """The pools whose items load as `GraphItem`s, i.e. the parallel-composition splits."""
    from comptail.data.graphs import GRAPH_SPECS

    return _tree_order(GRAPH_SPECS)


def built_variants(pool: str) -> list[str]:
    """Every split slug of `pool` with an items file on disk, the pool itself included."""
    from comptail.data.paths import pool_dir

    directory = pool_dir(pool)
    if not directory.is_dir():
        return []
    return [
        pool + path.name.removeprefix("items").removesuffix(".jsonl")
        for path in sorted(directory.glob(_ITEMS_GLOB))
    ]


def selectable(pools: list[str]) -> list[str]:
    """The pools plus whichever of their subsets have been built, for an argparse `choices`."""
    out: list[str] = []
    for pool in pools:
        out.append(pool)
        out += [slug for slug in built_variants(pool) if slug != pool]
    return out


# The templated 2-hop splits; `--split all` expands to the pools, never to their subsets.
SPLITS: list[str] = selectable(twohop_pools())
BASE_SPLITS: list[str] = twohop_pools()

# The N-hop chain splits, kept out of `SPLITS` because those slugs load `TwoHopItem`s.
CHAIN_SPLITS: list[str] = selectable(chain_pools())

# The parallel-composition splits, kept apart again because their slugs load `GraphItem`s.
GRAPH_SPLITS: list[str] = selectable(graph_pools())


def on_disk_pools() -> list[str]:
    """Every split with a frozen items file under `data/*-hop/`, registered or not — a webapp
    build never joins `CHAIN_SPECS`/`GRAPH_SPECS`/`SCHEMAS`, so `SPLITS`/`CHAIN_SPLITS`/
    `GRAPH_SPLITS` alone undercount the real selectable set (see `item_kind`).
    """
    from pathlib import Path

    from comptail.config import DATA_DIR

    out = []
    for path in Path(DATA_DIR).glob(f"*-hop/*/{_ITEMS_GLOB}"):
        variant = path.stem[len("items"):]
        out.append(path.parent.name + variant)
    return _tree_order(set(out))


def is_chain_split(split: str) -> bool:
    """Whether a slug's items load as `MultiHopItem`s, subsets resolving to their pool."""
    return base_split(split) in chain_pools()


def is_graph_split(split: str) -> bool:
    """Whether a slug's items load as `GraphItem`s, subsets resolving to their pool."""
    return base_split(split) in graph_pools()


def item_kind(split: str, source: str | object | None = None) -> str:
    """'graph'/'chain'/'twohop': the item shape a split actually holds, sniffed from its own
    file first because a webapp-built split's slug can go unregistered even though its content
    is real; registry membership is only a fallback for an empty or unreadable file."""
    from pathlib import Path

    from comptail.data.split import sniff_item_kind

    if isinstance(source, (str, Path)):
        kind = sniff_item_kind(source)
        if kind in ("graph", "chain", "twohop"):
            return kind
    if is_graph_split(split):
        return "graph"
    if is_chain_split(split):
        return "chain"
    return "twohop"


def load_pool_items(split: str, path: str | object | None = None) -> list:
    """One split's items as whichever type its file on disk actually holds."""
    from comptail.data.paths import items_path
    from comptail.data.split import load_graph_items, load_items, load_multihop_items

    source = path if path is not None else items_path(split)
    kind = item_kind(split, source)
    if kind == "graph":
        return list(load_graph_items(source))  # type: ignore[arg-type]
    if kind == "chain":
        return list(load_multihop_items(source))  # type: ignore[arg-type]
    return list(load_items(source))  # type: ignore[arg-type]
