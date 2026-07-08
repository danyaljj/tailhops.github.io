#!/usr/bin/env python3
"""Data stage (templated): Wikidata chains -> frozen `TwoHopItem`s -> jsonl.

Manufactures the templated 2-hop dataset by holding one question template fixed
and perturbing the entities (the PopQA / GSM-Symbolic recipe, at two hops). The
Wikidata Query Service enumerates every clean `head -> bridge -> answer` chain for
a `ChainSchema`; each becomes a fully alias-expanded item (labels, altLabels and
the enwiki title come from Wikidata), so — unlike the 2Wiki/MuSiQue path — the
Wikipedia-redirect alias stage is skipped. Output is `data/items_{schema}.jsonl`,
the same frozen artifact the freq/eval stages consume.

Run:
    python scripts/build_templated_dataset.py --limit 50    # smoke
    python scripts/build_templated_dataset.py               # full candidate pool

The candidate pool is intentionally unfiltered by popularity; the popularity-
factorial evaluation subset is selected later by stratify_by_popularity.py.

Network: Wikidata Query Service (WDQS).
"""

from __future__ import annotations

import argparse

from comptail.config import DATA_DIR
from comptail.data.dataset import dump_items
from comptail.data.templated import (
    SCHEMAS,
    build_items,
    build_items_answer_diverse,
    build_items_diverse,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--schema", choices=list(SCHEMAS), default="wd_advisor")
    ap.add_argument(
        "--limit", type=int, default=None, help="cap the SPARQL candidate pool (default: all)"
    )
    ap.add_argument(
        "--diverse", dest="diverse", action="store_true", default=None,
        help="two-phase bridge-diverse builder (default: on when the schema's r2 is "
             "ubiquitous, i.e. lead='r1')",
    )
    ap.add_argument("--no-diverse", dest="diverse", action="store_false")
    ap.add_argument("--author-limit", type=int, default=6000,
                    help="bridge-diverse builder: distinct authors to enumerate in phase 1")
    ap.add_argument("--per-unit", type=int, default=1,
                    help="diverse builder: items kept per author (bridge) or per answer")
    args = ap.parse_args()

    schema = SCHEMAS[args.schema]
    # Default the diverse path on whenever a plain LIMIT would clump: on a few
    # prolific authors when r2 is ubiquitous (lead='r1'), or on a few hub answers
    # when the schema de-clusters on the answer (advisor).
    diverse = (
        (schema.lead == "r1" or schema.diversify_by == "answer")
        if args.diverse is None else args.diverse
    )
    axis = schema.diversify_by if diverse else ""
    print(f"[{schema.key}] querying WDQS ({schema.r1_pid} -> {schema.r2_pid})"
          f"{f' [diverse by {axis}]' if diverse else ''}…")
    if diverse and schema.diversify_by == "answer":
        items = build_items_answer_diverse(schema, per_answer=args.per_unit)
    elif diverse:
        items = build_items_diverse(
            schema, author_limit=args.author_limit, per_bridge=args.per_unit
        )
    else:
        items = build_items(schema, limit=args.limit)

    out = DATA_DIR / f"items_{schema.key}.jsonl"
    dump_items(items, out)
    n_ent = len(items) * 3
    with_alias = sum(bool(e.aliases) for it in items for e in it.entities())
    print(
        f"[{schema.key}] wrote {len(items)} items -> {out}\n"
        f"[{schema.key}] alias coverage: {with_alias}/{n_ent} entities "
        f"({100 * with_alias / n_ent:.1f}% have >=1 Wikidata alias)"
    )
    for it in items[:5]:
        print(f"  {it.item_id}: {it.question}  -> {it.answer.name}")


if __name__ == "__main__":
    main()
