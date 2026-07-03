"""Data stage: benchmark rows -> normalized, alias-expanded `TwoHopItem`s -> jsonl.

Loads 2Wiki / MuSiQue, expands each entity's surface forms from English Wikipedia
(cached, fail-soft), and freezes the result to `data/items_{dataset}.jsonl` — the
stable, reproducible input the eval consumes and the freq stage reads (so both
stages see the exact same expanded surface forms, joinable on `item_id`).

Run:
    python scripts/build_dataset.py --dataset all
    python scripts/build_dataset.py --dataset 2wiki --limit 5   # smoke

Network: HF Hub (datasets) + en.wikipedia (aliases, cached on disk).
"""

from __future__ import annotations

import argparse
from dataclasses import replace

from tqdm import tqdm

from comptail.config import DATA_DIR
from comptail.data.dataset import dump_items
from comptail.data.loaders import load_2wiki, load_musique
from comptail.data.schema import TwoHopItem
from comptail.freq.aliases import AliasExpander

LOADERS = {"2wiki": load_2wiki, "musique": load_musique}


def _expand_item(item: TwoHopItem, expander: AliasExpander) -> TwoHopItem:
    return replace(
        item,
        head=expander.expand(item.head),
        bridge=expander.expand(item.bridge),
        answer=expander.expand(item.answer),
        aliases_expanded=True,
    )


def build_one(dataset: str, split: str, limit: int | None, expander: AliasExpander) -> None:
    items = LOADERS[dataset](split=split, limit=limit)
    print(f"[{dataset}] loaded {len(items)} items; expanding aliases…")
    expanded = [_expand_item(it, expander) for it in tqdm(items, desc=f"{dataset} aliases")]

    n_ent = len(expanded) * 3
    with_alias = sum(bool(e.aliases) for it in expanded for e in it.entities())
    out = DATA_DIR / f"items_{dataset}.jsonl"
    dump_items(expanded, out)
    print(
        f"[{dataset}] wrote {len(expanded)} items -> {out}\n"
        f"[{dataset}] alias coverage: {with_alias}/{n_ent} entities "
        f"({100 * with_alias / n_ent:.1f}%); wikipedia hits={expander.hits} "
        f"misses={expander.misses}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=[*LOADERS, "all"], default="all")
    ap.add_argument("--split", default="validation")
    ap.add_argument(
        "--limit", type=int, default=None, help="cap items per dataset (default: full split)"
    )
    args = ap.parse_args()

    datasets = list(LOADERS) if args.dataset == "all" else [args.dataset]
    expander = AliasExpander()  # one shared cache + session across all datasets
    try:
        for name in datasets:
            build_one(name, args.split, args.limit, expander)
    finally:
        expander.close()


if __name__ == "__main__":
    main()
