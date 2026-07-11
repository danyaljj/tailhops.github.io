#!/usr/bin/env python3
"""One-shot repair for bare-QID labels in frozen templated `TwoHopItem` files.

The WDQS label service intermittently returns the bare QID (e.g. "Q42") instead
of an entity's label; that leaked into `Entity.name` and, via the templates, into
the question text ("Where was Q42 born?"). See `scripts/validate_items.py` for the
audit. The builder is now fixed at the source (`data/templated._entity_from_binding`),
but the already-frozen jsonl artifacts still carry the defect — this backfills them.

For every entity whose `name` is a bare QID, the name is replaced with the reliable
enwiki title (`wiki_title`, which comes from a different SPARQL binding and is
correct), and the templated `question`/`sub_q_a`/`sub_q_b` are re-rendered from the
schema so the fix propagates into the question surface. Rows are rewritten through
the canonical `dump_items` serializer, so unchanged rows stay byte-identical.

Usage:
    python scripts/repair_item_labels.py                 # repair data/items_wd_*.jsonl in place
    python scripts/repair_item_labels.py --dry-run       # report only, write nothing
    python scripts/repair_item_labels.py <files...>
"""

from __future__ import annotations

import argparse
import glob
import sys
from dataclasses import replace

from comptail.data.dataset import dump_items, load_items
from comptail.data.schema import Entity, TwoHopItem
from comptail.data.templated import SCHEMAS, _is_bare_qid


def _repair_entity(e: Entity) -> Entity:
    """Backfill a bare-QID name from the enwiki title; leave anything else alone."""
    if _is_bare_qid(e.name) and e.wiki_title and not _is_bare_qid(e.wiki_title):
        return replace(e, name=e.wiki_title)
    return e


def repair_item(item: TwoHopItem) -> tuple[TwoHopItem, list[str]]:
    """Return the repaired item and the list of roles that were backfilled."""
    head, bridge, answer = (_repair_entity(item.head),
                            _repair_entity(item.bridge),
                            _repair_entity(item.answer))
    fixed = [role for role, old, new in
             (("head", item.head, head), ("bridge", item.bridge, bridge),
              ("answer", item.answer, answer)) if old is not new]
    if not fixed:
        return item, []

    kw: dict = {"head": head, "bridge": bridge, "answer": answer}
    schema = SCHEMAS.get(item.dataset)
    if schema is not None:
        # head.name feeds question + sub_q_a; bridge.name feeds sub_q_b. Re-render
        # all three (unchanged ones come out identical) so no QID survives in text.
        kw["question"] = schema.question(head.name)
        kw["sub_q_a"] = schema.sub_q_a(head.name)
        kw["sub_q_b"] = schema.sub_q_b(bridge.name)
    return replace(item, **kw), fixed


def repair_file(path: str, dry_run: bool) -> int:
    items = load_items(path)
    repaired: list[TwoHopItem] = []
    n_items = 0
    n_roles = 0
    for it in items:
        new, fixed = repair_item(it)
        repaired.append(new)
        if fixed:
            n_items += 1
            n_roles += len(fixed)
            if n_items <= 8:
                print(f"    {it.item_id}: {', '.join(fixed)} "
                      f"-> {'; '.join(getattr(new, r).name for r in fixed)}")
    verb = "would fix" if dry_run else "fixed"
    print(f"  {path}: {verb} {n_items} items ({n_roles} entity names)")
    if n_items and not dry_run:
        dump_items(repaired, path)
    return n_items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="jsonl files (default: data/items_wd_*.jsonl)")
    ap.add_argument("--dry-run", action="store_true", help="report only; write nothing")
    args = ap.parse_args()

    files = args.files or sorted(glob.glob("data/items_wd_*.jsonl"))
    if not files:
        print("no files matched", file=sys.stderr)
        sys.exit(2)

    total = 0
    for path in files:
        total += repair_file(path, args.dry_run)
    prefix = "DRY RUN — " if args.dry_run else ""
    print(f"\n{prefix}repaired {total} items across {len(files)} files")


if __name__ == "__main__":
    main()
