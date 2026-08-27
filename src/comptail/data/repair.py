#!/usr/bin/env python3
"""One-shot repair for bare-QID labels in frozen templated `TwoHopItem` files, backfilling each name
from its enwiki title and re-rendering the templated questions.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from comptail.config import DATA_DIR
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
        # Re-render all three (unchanged ones come out identical) so no QID survives in text.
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
    ap.add_argument("files", nargs="*", help="jsonl files (default: every built pool)")
    ap.add_argument("--dry-run", action="store_true", help="report only; write nothing")
    args = ap.parse_args()

    files = args.files or [str(p) for p in sorted(DATA_DIR.glob("*-hop/*/items*.jsonl"))]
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
