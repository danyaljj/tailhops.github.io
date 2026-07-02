"""Entity alias expansion via Wikidata / Wikipedia.

Aliases feed the surface-form OR-expansion in `infinigram.count_surface_forms`,
so an entity's frequency reflects every way it is written, not just the one
surface form the benchmark happens to use. Under-counting the tail here would
bias the rareness axis, so this matters more than it looks.

STATUS: stub. Fill in `expand_aliases` against the Wikidata `wbgetentities` API
(aliases + labels) with an on-disk cache, then thread it through the freq script.
"""

from __future__ import annotations

from comptail.data.schema import Entity


def expand_aliases(entity: Entity) -> Entity:
    """Return a copy of `entity` with `.aliases` populated from Wikidata.

    TODO:
      * resolve entity.name (or entity.qid) via Wikidata search / wbgetentities
      * collect labels + aliases across languages (English first)
      * cache by qid to avoid repeat lookups
    """
    raise NotImplementedError("alias expansion not yet implemented — see module docstring")
