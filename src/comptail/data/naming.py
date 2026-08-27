"""The one definition of a dataset slug — the chain's node names joined by underscore, so the
name states the chain and its token count states the hop count.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

# Variant subsets a pool carries on top of itself, longest first so `_stratified_mini` wins.
VARIANT_SUFFIXES: tuple[str, ...] = ("_stratified_mini", "_stratified", "_sample", "_mini")
# Words a node may not be named, since a slug ending in one is read as a variant of a smaller pool.
RESERVED_TOKENS = frozenset({"stratified", "sample", "mini"})
# A node name is one lowercase token, because an underscore inside one would inflate the hop count.
_NODE_TOKEN = re.compile(r"^[a-z][a-z0-9]*$")

# Slugs retired on 2026-08-13, mapped to their replacement so a stale command fails readably.
LEGACY_SLUGS: dict[str, str] = {
    "wd_birthplace": "work_author_birthplace",
    "wd_film_director_birthplace": "film_director_birthplace",
    "wd_work_alma_mater": "work_author_school",
    "wd_asteroid_school": "asteroid_discoverer_school_year",
    "wd_building_architect": "building_architect_school_year",
    "wd_invention_school": "invention_inventor_school_year",
    "wd_work_school": "work_author_school_year",
    "wd_birthplace_capital": "work_author_birthplace_capital",
}

# The pool every stage defaults to, still the chain the study was built on.
DEFAULT_DATASET = "work_author_birthplace"

# What an unregistered slug too short to state its own shape is assumed to be.
_DEFAULT_HOPS = 2


def slug_from_nodes(node_names: Sequence[str]) -> str:
    """A pool's slug — its node names in chain order, e.g. `work_author_birthplace_capital`."""
    return "_".join(node_names)


def check_node_names(key: str, node_names: Sequence[str]) -> None:
    """Raise unless every node name is a single unreserved lowercase token, which is what makes
    `n_hops` readable off the slug.
    """
    for name in node_names:
        if not _NODE_TOKEN.match(name):
            raise ValueError(
                f"{key}: node name {name!r} must be one lowercase token (no underscore), or the "
                f"dataset slug cannot state its own hop count"
            )
        if name in RESERVED_TOKENS:
            raise ValueError(
                f"{key}: node name {name!r} is a reserved variant suffix, so "
                f"{slug_from_nodes(node_names)!r} would read as a subset of a smaller pool"
            )


def check_graph_tag(key: str, tag: str) -> None:
    """Raise unless a combinator's slug token is one unreserved lowercase token, like a node's."""
    if not _NODE_TOKEN.match(tag):
        raise ValueError(f"{key}: combinator tag {tag!r} must be one lowercase token")
    if tag in RESERVED_TOKENS:
        raise ValueError(f"{key}: combinator tag {tag!r} is a reserved variant suffix")


def variant_of(dataset: str) -> str | None:
    """The subset a dataset is, e.g. `stratified`, or None when it is the whole pool."""
    for suffix in VARIANT_SUFFIXES:
        if dataset.endswith(suffix):
            return suffix.lstrip("_")
    return None


def base_dataset(dataset: str) -> str:
    """The pool a `_stratified` / `_sample` / `_mini` subset was drawn from."""
    for suffix in VARIANT_SUFFIXES:
        if dataset.endswith(suffix):
            return dataset[: -len(suffix)]
    return dataset


def _pool_hops() -> dict[str, int]:
    """Every registered pool's hop count, imported late so `config` and the specs can use this."""
    from comptail.data.chains import CHAIN_SPECS
    from comptail.data.graphs import GRAPH_SPECS
    from comptail.data.templated import SCHEMAS

    hops = {key: spec.n_hops for key, spec in CHAIN_SPECS.items()}
    hops.update({key: 2 for key in SCHEMAS})
    # A parallel pool's slug states its combinator, not its shape, so its edge count comes from
    # its legs plus the one edge the combination is — see "Conventions & gotchas".
    hops.update({
        key: sum(hops[leg.pool] for leg in spec.legs) + 1
        for key, spec in GRAPH_SPECS.items()
    })
    return hops


def n_hops(dataset: str) -> int:
    """How many hops the composed question spans, from the registry when known and from the slug's
    token count otherwise.
    """
    base = base_dataset(dataset)
    known = _pool_hops().get(base)
    if known is not None:
        return known
    tokens = base.split("_")
    return len(tokens) - 1 if len(tokens) >= 3 else _DEFAULT_HOPS


def hop_dir(dataset: str) -> str:
    """The directory a dataset's artifacts sort into, e.g. `3-hop`."""
    return f"{n_hops(dataset)}-hop"


def check_not_legacy(dataset: str) -> None:
    """Raise on a slug retired by the 2026-08-13 rename, naming its replacement."""
    base = base_dataset(dataset)
    if base in LEGACY_SLUGS:
        new = LEGACY_SLUGS[base] + (f"_{variant_of(dataset)}" if variant_of(dataset) else "")
        raise SystemExit(
            f"'{dataset}' was renamed to '{new}' on 2026-08-13, when dataset slugs became the "
            f"chain's node names; migrate existing artifacts with "
            f"`python -m comptail.data.rename --apply`"
        )
