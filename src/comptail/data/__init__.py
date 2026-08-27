"""The selectable datasets, derived from the chain registries so a new spec needs no list edit."""

from __future__ import annotations

from collections.abc import Iterable

from comptail.data.naming import DEFAULT_DATASET as DEFAULT_DATASET
from comptail.data.naming import base_dataset, n_hops

# A pool's variant subsets are discovered on disk, so a dataset is selectable exactly when its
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
    """The pools whose items load as `GraphItem`s, i.e. the parallel-composition datasets."""
    from comptail.data.graphs import GRAPH_SPECS

    return _tree_order(GRAPH_SPECS)


def built_variants(pool: str) -> list[str]:
    """Every dataset slug of `pool` with an items file on disk, the pool itself included."""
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


# The templated 2-hop datasets; `--dataset all` expands to the pools, never to their subsets.
DATASETS: list[str] = selectable(twohop_pools())
BASE_DATASETS: list[str] = twohop_pools()

# The N-hop chain datasets, kept out of `DATASETS` because those slugs load `TwoHopItem`s.
CHAIN_DATASETS: list[str] = selectable(chain_pools())

# The parallel-composition datasets, kept apart again because their slugs load `GraphItem`s.
GRAPH_DATASETS: list[str] = selectable(graph_pools())


def is_chain_dataset(dataset: str) -> bool:
    """Whether a slug's items load as `MultiHopItem`s, subsets resolving to their pool."""
    return base_dataset(dataset) in chain_pools()


def is_graph_dataset(dataset: str) -> bool:
    """Whether a slug's items load as `GraphItem`s, subsets resolving to their pool."""
    return base_dataset(dataset) in graph_pools()


def load_pool_items(dataset: str, path: str | object | None = None) -> list:
    """One dataset's items as whichever type its slug declares, so no caller re-derives the
    shape.
    """
    from comptail.data.dataset import load_graph_items, load_items, load_multihop_items
    from comptail.data.paths import items_path

    source = path if path is not None else items_path(dataset)
    if is_graph_dataset(dataset):
        return list(load_graph_items(source))  # type: ignore[arg-type]
    if is_chain_dataset(dataset):
        return list(load_multihop_items(source))  # type: ignore[arg-type]
    return list(load_items(source))  # type: ignore[arg-type]
