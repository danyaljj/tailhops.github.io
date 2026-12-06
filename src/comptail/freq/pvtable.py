"""Build a split's pageview table, one row per item with every node's pageviews."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import pandas as pd
from tqdm import tqdm

from comptail import config
from comptail.data import load_pool_items
from comptail.data.naming import DEFAULT_SPLIT
from comptail.data.paths import freq_table_base, items_path, splits_with_freq_table
from comptail.data.schema import Entity, MultiHopItem, TwoHopItem
from comptail.data.split import sniff_item_kind
from comptail.freq.pageviews import PageviewsClient, ZeroOnMiss, pageview_title

FIELDNAMES = [
    "item_id", "dataset", "reasoning_type", "head", "bridge", "answer",
    "pv_head", "pv_bridge", "pv_answer",
    # mirrored into generic f_* names so downstream join/filter code reads pageviews unchanged.
    "f_head", "f_bridge", "f_answer", "min_path_freq",
]


def node_axes(df: pd.DataFrame, prefix: str = "pv") -> list[str]:
    """The `pv_node{i}` columns of an N-hop freq table, in chain order (empty for a 2-hop one)."""
    i, out = 0, []
    while f"{prefix}_node{i}" in df.columns:
        out.append(f"{prefix}_node{i}")
        i += 1
    return out


def path_axes(df: pd.DataFrame) -> list[str]:
    """Every measurable node's pageview column in chain order, preferring `pv_*` over its `f_*`
    mirror so any of the table shapes works.
    """
    for prefix in ("pv", "f"):
        if nodes := node_axes(df, prefix):
            return nodes
        triple = [f"{prefix}_{role}" for role in ("head", "bridge", "answer")]
        if all(c in df.columns for c in triple):
            return triple
    return []


def geomean_freq(df: pd.DataFrame) -> pd.Series:
    """Geometric mean of the chain's node pageviews, flooring each at 1 so a zero does not zero
    the whole path.
    """
    if not (axes := path_axes(df)):
        raise ValueError("freq table carries no pv_* node columns to average")
    logs = np.log10(df[axes].astype(float).clip(lower=1.0))
    return 10.0 ** logs.mean(axis=1)


def power_mean_freq(df: pd.DataFrame, p: float = 0.0) -> pd.Series:
    """Generalized mean of the chain's node pageviews, `p=0` being `geomean_freq` and `-inf`/`inf`
    the min and the max.
    """
    if p == 0.0:
        return geomean_freq(df)
    if not (axes := path_axes(df)):
        raise ValueError("freq table carries no pv_* node columns to average")
    # The floor is load-bearing here, not cosmetic: a negative `p` divides by each node.
    vals = df[axes].astype(float).clip(lower=1.0)
    if p == -math.inf:
        return vals.min(axis=1)
    if p == math.inf:
        return vals.max(axis=1)
    # Shifted by the row max so a large |p| cannot overflow the exponential.
    logs = np.log10(vals) * p
    shift = logs.max(axis=1)
    mean = np.log10((10.0 ** logs.sub(shift, axis=0)).mean(axis=1))
    return 10.0 ** ((shift + mean) / p)


def add_geomean_axis(df: pd.DataFrame) -> pd.DataFrame:
    """Add `pv_geomean`, the smooth whole-path counterpart to `min_path_freq`."""
    out = df.copy()
    out["pv_geomean"] = geomean_freq(out)
    return out


def add_canonical_axes(df: pd.DataFrame) -> pd.DataFrame:
    """Give an N-hop freq table head/bridge/answer columns, the bridge being the least popular
    intermediate and the answer the last node that has pageviews.
    """
    if "pv_head" in df.columns or not (axes := node_axes(df)):
        return df
    out = df.copy()
    out["pv_head"] = out[axes[0]]
    out["pv_answer"] = out[axes[-1]]
    out["pv_bridge"] = (
        out["min_bridge_freq"] if "min_bridge_freq" in out.columns else out[axes[1:-1]].min(axis=1)
    )
    for role in ("head", "bridge", "answer"):
        out[f"f_{role}"] = out[f"pv_{role}"]
    return out


def multihop_fieldnames(n_nodes: int) -> list[str]:
    """Column names for an N-hop table, one `node{i}` triple per measurable node."""
    cols = ["item_id", "dataset", "reasoning_type"]
    cols += [f"node{i}" for i in range(n_nodes)]
    cols += [f"pv_node{i}" for i in range(n_nodes)]
    # Mirrored into generic f_* names so downstream join/filter code reads pageviews unchanged.
    cols += [f"f_node{i}" for i in range(n_nodes)]
    # `answer` is the literal terminal, which has no pageview and so no pv_/f_ column.
    cols += ["answer", "min_path_freq", "min_bridge_freq"]
    return cols


def build_multihop_row(item: MultiHopItem, client: _ViewsClient) -> dict:
    """Pageviews for one N-hop item's measurable nodes, as a CSV/DataFrame row dict."""
    nodes = item.entity_nodes()
    pvs = [client.views_for_entity(e) for e in nodes]
    row: dict = {
        "item_id": item.item_id,
        "dataset": item.dataset,
        "reasoning_type": item.reasoning_type,
        "answer": item.answer.name,
    }
    for i, (node, pv) in enumerate(zip(nodes, pvs, strict=True)):
        row[f"node{i}"] = node.name
        row[f"pv_node{i}"] = pv
        row[f"f_node{i}"] = pv
    row["min_path_freq"] = min(pvs)
    # The bridge minimum is the axis H2 stratifies on, since that is where failure should sit.
    bridge_pvs = [pv for node, pv in zip(nodes, pvs, strict=True) if node in item.bridges]
    row["min_bridge_freq"] = min(bridge_pvs) if bridge_pvs else min(pvs)
    return row


def build_multihop_table(
    items: Iterable[MultiHopItem],
    out_base: Path,
    client: _ViewsClient,
    *,
    fresh: bool = False,
) -> pd.DataFrame:
    """Build or extend an N-hop pageview table, writing each row as it completes."""
    items = list(items)
    if not items:
        raise ValueError("cannot build a pageview table from no items")
    csv_path = out_base.with_suffix(".csv")
    parquet_path = out_base.with_suffix(".parquet")
    if fresh:
        csv_path.unlink(missing_ok=True)
        parquet_path.unlink(missing_ok=True)

    fieldnames = multihop_fieldnames(len(items[0].entity_nodes()))
    done = done_item_ids(csv_path)
    new_file = not csv_path.exists()
    with csv_path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if new_file:
            writer.writeheader()
            fh.flush()
        for item in tqdm(items, desc=out_base.name):
            if item.item_id in done:
                continue
            writer.writerow(build_multihop_row(item, client))
            fh.flush()  # durable per row: a kill loses at most the in-flight item

    df = pd.read_csv(csv_path)
    df.to_parquet(parquet_path)
    return df


def done_item_ids(csv_path: Path) -> set[str]:
    """The ``item_id``s already written to the checkpoint CSV (empty if none)."""
    if not csv_path.exists():
        return set()
    with csv_path.open(newline="") as fh:
        return {row["item_id"] for row in csv.DictReader(fh) if row.get("item_id")}


class _ViewsClient(Protocol):
    def views_for_entity(self, entity: Entity) -> int: ...


def build_row(item: TwoHopItem, client: _ViewsClient) -> dict:
    """Pageviews for one item's three entities, as a CSV/DataFrame row dict."""
    pv_head = client.views_for_entity(item.head)
    pv_bridge = client.views_for_entity(item.bridge)
    pv_answer = client.views_for_entity(item.answer)
    return {
        "item_id": item.item_id,
        "dataset": item.dataset,
        "reasoning_type": item.reasoning_type,
        "head": item.head.name,
        "bridge": item.bridge.name,
        "answer": item.answer.name,
        "pv_head": pv_head,
        "pv_bridge": pv_bridge,
        "pv_answer": pv_answer,
        "f_head": pv_head,
        "f_bridge": pv_bridge,
        "f_answer": pv_answer,
        "min_path_freq": min(pv_head, pv_bridge, pv_answer),
    }


def build_table(
    items: Iterable[TwoHopItem],
    out_base: Path,
    client: _ViewsClient,
    *,
    fresh: bool = False,
) -> pd.DataFrame:
    """Build or extend a pageview table, appending each row as it completes and skipping any already
    there.
    """
    csv_path = out_base.with_suffix(".csv")
    parquet_path = out_base.with_suffix(".parquet")
    if fresh:
        csv_path.unlink(missing_ok=True)
        parquet_path.unlink(missing_ok=True)

    done = done_item_ids(csv_path)
    new_file = not csv_path.exists()
    with csv_path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        if new_file:
            writer.writeheader()
            fh.flush()
        for item in tqdm(items, desc=out_base.name):
            if item.item_id in done:
                continue
            writer.writerow(build_row(item, client))
            fh.flush()  # durable per row: a kill loses at most the in-flight item

    df = pd.read_csv(csv_path)
    df.to_parquet(parquet_path)
    return df


def item_entities(item: object) -> tuple[Entity, ...]:
    """One item's measurable entities, whichever of the three item shapes it is."""
    nodes = getattr(item, "entity_nodes", None)
    if nodes is not None:
        return tuple(nodes())
    return tuple(item.entities())  # type: ignore[attr-defined]


def uncounted_titles(items: Iterable[object], client: PageviewsClient) -> tuple[int, int]:
    """How many of a pool's titles no slot this client reads has ever counted, and how many there
    are.
    """
    titles = {pageview_title(node) for item in items for node in item_entities(item)}
    return sum(1 for t in titles if client.cached(t) is None), len(titles)


def write_meta(out_base: Path, client: PageviewsClient, rows: int, uncounted: tuple[int, int],
               zero_missing: bool) -> Path:
    """Record which instrument built a table, since two agent slots produce incomparable axes and
    the table itself carries no column saying which one it is.
    """
    path = out_base.with_suffix(".meta.json")
    path.write_text(json.dumps({
        "agent": client.agent,
        "fallback_agents": list(client.fallback_agents),
        "fallback_hits": client.fallback_hits,
        "slot_hits": dict(client.slot_hits),
        "project": client.project,
        "window": f"{client.start}-{client.end}",
        "offline": client.offline,
        "zero_missing": zero_missing,
        "rows": rows,
        "uncounted_titles": uncounted[0],
        "titles": uncounted[1],
        "zeros_written": getattr(client, "uncounted", 0),
        "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, indent=2) + "\n")
    return path


def window_conflict(out_base: Path, window: str) -> str | None:
    """The window an existing table at `out_base` was built on, when it is not `window`."""
    meta = out_base.with_suffix(".meta.json")
    if not meta.exists():
        return None
    recorded = json.loads(meta.read_text()).get("window")
    return recorded if recorded and recorded != window else None


def refuse_window_conflict(out_base: Path, window: str) -> None:
    """Stop before a table built on one pageview window is overwritten or resumed on another."""
    recorded = window_conflict(out_base, window)
    if recorded:
        raise SystemExit(
            f"{out_base.with_suffix('.csv')} was built on window {recorded}, not {window}; "
            "pass --out-root to write this window's tables under a separate root."
        )


def archive_table(out_base: Path) -> Path | None:
    """Move an existing table aside under the pipeline's own `.stale-<ts>` name, since the axis it
    was built on is not the one replacing it.
    """
    csv_path = out_base.with_suffix(".csv")
    if not csv_path.exists():
        return None
    stale = csv_path.with_suffix(f".csv.stale-{time.strftime('%Y%m%d-%H%M%S')}")
    csv_path.rename(stale)
    # The parquet is rebuilt wholesale from the csv, so it must not outlive it.
    out_base.with_suffix(".parquet").unlink(missing_ok=True)
    return stale


def rebuild(split: str, *, client: PageviewsClient, limit: int | None = None,
            archive: bool = True, zero_missing: bool = False,
            items_root: Path | None = None, out_root: Path | None = None) -> dict:
    """Rebuild one split's pageview table from its frozen items, returning what it cost."""
    source = items_path(split, root=items_root)
    if not source.exists():
        raise SystemExit(f"{source} not found — run `python -m comptail.data.chains` first.")
    items = load_pool_items(split, source)
    if limit is not None:
        items = items[:limit]
    out_base = freq_table_base(split, create=True, root=out_root)
    refuse_window_conflict(out_base, f"{client.start}-{client.end}")
    stale = archive_table(out_base) if archive else None
    uncounted = uncounted_titles(items, client)
    chain = sniff_item_kind(source) == "chain"
    if chain:
        df = build_multihop_table(cast(list[MultiHopItem], items), out_base, client,
                                 fresh=True)
    else:
        df = build_table(cast(list[TwoHopItem], items), out_base, client, fresh=True)
    write_meta(out_base, client, len(df), uncounted, zero_missing)
    return {"split": split, "rows": len(df), "uncounted": uncounted[0],
            "titles": uncounted[1], "fallback_hits": client.fallback_hits,
            "stale": stale.name if stale else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", nargs="+", default=[DEFAULT_SPLIT],
                    help="one or more slugs, or 'all' for every pool that already has a table")
    ap.add_argument("--limit", type=int, default=None, help="cap items (default: all)")
    ap.add_argument("--fresh", action="store_true", help="discard any existing table and rebuild")
    ap.add_argument("--agent", default=config.PAGEVIEWS_AGENT,
                    help="the pageview cache slot to read (default: %(default)s)")
    ap.add_argument("--no-fallback", action="store_true",
                    help="read only --agent, so one table mixes no two instruments")
    ap.add_argument("--offline", action="store_true",
                    help="never call Wikimedia; a title no slot has counted is an error")
    ap.add_argument("--zero-missing", action="store_true",
                    help="read a title no slot has counted as the zero the closed window makes it")
    ap.add_argument("--rebuild", action="store_true",
                    help="archive each existing table as .stale-<ts> and rebuild it from scratch")
    ap.add_argument("--start", default=config.PAGEVIEWS_START,
                    help="first YYYYMM of the pageview window to read (default: %(default)s)")
    ap.add_argument("--end", default=config.PAGEVIEWS_END,
                    help="last YYYYMM of the pageview window to read (default: %(default)s)")
    ap.add_argument("--out-root", type=Path, default=None,
                    help="write tables under this root's {n}-hop/{pool}/ instead of the data dir, "
                         "reading items from the data dir either way")
    args = ap.parse_args()
    window = {"start": args.start, "end": args.end}

    splits = (splits_with_freq_table() if args.split == ["all"] else args.split)
    fallbacks: tuple[str, ...] = () if args.no_fallback else config.PAGEVIEWS_FALLBACK_AGENTS
    # A freshly built pool's entities are routinely absent from the pvdump window (e.g. an article
    # published after it closes), so the live fallback is on unless a caller turns it off.
    offline = args.offline or args.zero_missing
    cls = ZeroOnMiss if args.zero_missing else PageviewsClient

    if args.rebuild:
        print(f"[pvtable] rebuilding {len(splits)} tables on agent={args.agent}"
              f"{'' if fallbacks else ' (no fallback)'}")
        for split in splits:
            client = cls(agent=args.agent, fallback_agents=fallbacks, offline=offline, **window)
            try:
                out = rebuild(split, client=client, limit=args.limit,
                              zero_missing=args.zero_missing, out_root=args.out_root)
            finally:
                client.close()
            print(f"[pvtable] {out['split']}: {out['rows']:,} rows, "
                  f"{out['uncounted']:,}/{out['titles']:,} titles uncounted, "
                  f"{out['fallback_hits']:,} fallback hits"
                  + (f", archived {out['stale']}" if out["stale"] else ""))
        return

    if len(splits) != 1:
        raise SystemExit("several splits need --rebuild; a resumable build takes one at a time")
    split = splits[0]
    source = items_path(split)
    if not source.exists():
        raise SystemExit(f"{source} not found — run `python -m comptail.data.templated` first.")
    chain = sniff_item_kind(source) == "chain"
    items = load_pool_items(split, source)
    if args.limit is not None:
        items = items[: args.limit]
    print(f"[{split}] read {len(items)} frozen items <- {source}")

    out_base = freq_table_base(split, create=True, root=args.out_root)
    refuse_window_conflict(out_base, f"{args.start}-{args.end}")
    if not args.fresh:
        n_done = len(done_item_ids(out_base.with_suffix(".csv")))
        if n_done:
            print(f"[{split}] resuming: {n_done} rows already present, skipping them")

    client = cls(agent=args.agent, fallback_agents=fallbacks, offline=offline, **window)
    try:
        uncounted = uncounted_titles(items, client)
        # `chain` picked the loader above, so it also decides which item type `items` holds.
        if chain:
            df = build_multihop_table(
                cast(list[MultiHopItem], items), out_base, client, fresh=args.fresh
            )
        else:
            df = build_table(cast(list[TwoHopItem], items), out_base, client, fresh=args.fresh)
        write_meta(out_base, client, len(df), uncounted, args.zero_missing)
    finally:
        client.close()

    print(f"[{split}] wrote {len(df)} rows -> {out_base}.(parquet|csv)")
    cols = (
        ["answer", "min_path_freq", "min_bridge_freq", "pv_node0"]
        if chain
        else ["answer", "pv_answer", "pv_bridge", "pv_head"]
    )
    sort_col = "min_path_freq" if chain else "pv_answer"
    print(df[cols].sort_values(sort_col).head(10).to_string(index=False))


if __name__ == "__main__":
    main()
