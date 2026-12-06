"""The question census each chain depth offers once every deeper chain's prefixes are counted."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from comptail.config import DATA_DIR
from comptail.data.naming import hop_dir
from comptail.data.paths import freq_table_path, items_path
from comptail.freq.pvtable import path_axes

DEFAULT_OUT = Path("data/eval_runs/prefix_census")
# The shallowest question this corpus poses, and the row the figure's grid starts at.
MIN_DEPTH = 2
SHARD_COLUMNS = ["depth", "shape", "question", "bucket", "native"]
DEFAULT_MIN_ITEMS = 100


def census_splits(min_items: int = DEFAULT_MIN_ITEMS) -> list[tuple[int, str]]:
    """Every built split with a pageview table and enough items, in a shard-stable order."""
    out = []
    for path in sorted(Path(DATA_DIR).glob("*-hop/*/items.jsonl")):
        hops, split = int(path.parent.parent.name.removesuffix("-hop")), path.parent.name
        # A split whose slug names another hop count is filed in the wrong place; skip it.
        if hops < MIN_DEPTH or hop_dir(split) != f"{hops}-hop":
            continue
        if not freq_table_path(split).exists():
            continue
        with path.open(encoding="utf-8") as fh:
            if sum(1 for line in fh if line.strip()) >= min_items:
                out.append((hops, split))
    return sorted(out)


def prefix_shape(split: str, depth: int) -> str:
    """A prefix question's chain, which is the leading `depth + 1` node names of its own slug."""
    return "_".join(split.split("_")[:depth + 1])


def question_hash(text: str) -> int:
    """A rendered question's identity, hashed the same way in every shard."""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


def split_questions(split: str, hops: int) -> pd.DataFrame:
    """Each frozen item's rendered question at depths 2..hops, which is `prefix_questions` (p2..
    p(N-1)) followed by the composed question itself.
    """
    ids, hashed = [], []
    with items_path(split).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            item = json.loads(line)
            # A legacy `TwoHopItem` carries no `prefix_questions`, and at two hops there are none.
            rendered = [*item.get("prefix_questions", []), item["question"]]
            if len(rendered) != hops - 1:
                raise ValueError(
                    f"{split}: {len(rendered)} rendered questions for a {hops}-hop chain")
            ids.append(item["item_id"])
            hashed.append([question_hash(q) for q in rendered])
    columns = [f"q{d}" for d in range(MIN_DEPTH, hops + 1)]
    return pd.DataFrame(hashed, columns=columns, dtype="uint64").assign(item_id=ids)


def split_rows(hops: int, split: str, with_geomean: bool = False) -> pd.DataFrame:
    """Every question this split's frozen items pose at depths 2..hops, bucketed by the prefix's
    own `pv_geomean`, which `with_geomean` also keeps as a float beside the source `item_id`.
    """
    freq = pd.read_csv(freq_table_path(split))
    freq = freq.merge(split_questions(split, hops), on="item_id", how="inner")
    axes = path_axes(freq)
    # A literal terminal carries no pageview column, so such a chain measures `hops` nodes, not one
    # per node, and its deepest prefixes simply average the nodes that exist.
    if len(axes) not in (hops, hops + 1):
        raise ValueError(f"{split}: {len(axes)} measured nodes for a {hops}-hop chain")
    # A head with no pageviews was created after the window closed, so it has no popularity yet.
    head = next((c for c in ("pv_node0", "pv_head") if c in freq.columns), None)
    if head is not None:
        freq = freq[freq[head] != 0]
    if freq.empty:
        return pd.DataFrame(columns=SHARD_COLUMNS + (["pv_geomean", "item_id"] if with_geomean
                                                     else []))
    logs = np.log10(freq[axes].astype(float).clip(lower=1.0).to_numpy())
    frames = []
    for depth in range(MIN_DEPTH, hops + 1):
        log_geomean = logs[:, :min(depth + 1, len(axes))].mean(axis=1)
        frame = pd.DataFrame({
            "depth": np.int8(depth), "shape": prefix_shape(split, depth),
            "question": freq[f"q{depth}"].to_numpy(),
            "bucket": np.floor(log_geomean).astype("int8"), "native": depth == hops,
        })
        if with_geomean:
            frame["pv_geomean"] = (10.0 ** log_geomean).astype("float32")
            frame["item_id"] = freq.item_id.to_numpy()
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def run_shard(shard: int, of: int, out: Path, min_items: int) -> Path:
    """Write this shard's slice of the census, the stride taken before any work is skipped."""
    out.mkdir(parents=True, exist_ok=True)
    mine = census_splits(min_items)[shard::of]
    frames, failed = [], []
    for i, (hops, split) in enumerate(mine, 1):
        try:
            frames.append(split_rows(hops, split))
        except (ValueError, KeyError) as exc:
            failed.append({"split": split, "hops": hops, "error": str(exc)})
        print(f"[{shard}/{of}] {i}/{len(mine)} {split}", flush=True)
    rows = (pd.concat(frames, ignore_index=True) if frames
            else pd.DataFrame(columns=SHARD_COLUMNS))
    rows["shape"] = rows["shape"].astype("category")
    path = out / f"part-{shard:03d}-of-{of:03d}.parquet"
    rows.to_parquet(path, index=False)
    (out / f"part-{shard:03d}-of-{of:03d}.skipped.json").write_text(
        json.dumps(failed, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} rows and {len(failed)} skipped pools to {path}", flush=True)
    return path


def load_shards(out: Path) -> pd.DataFrame:
    """Every shard as one frame, which is the whole census before deduplication."""
    parts = sorted(out.glob("part-*-of-*.parquet"))
    if not parts:
        raise SystemExit(f"no shards under {out}; run the array job first")
    expected = int(parts[0].stem.split("-of-")[1])
    if len(parts) != expected:
        raise SystemExit(f"{len(parts)} of {expected} shards present under {out}")
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)


def fold_aliases(rows: pd.DataFrame) -> tuple[pd.Series, int]:
    """Chain spellings that render the same question are one chain, since a node-name slug is
    board-dependent and the same relations can carry two of them.
    """
    shapes = rows["shape"].astype("category")
    codes = shapes.cat.codes.astype("int32")
    pairs = pd.DataFrame({"question": rows.question.to_numpy(), "code": codes.to_numpy()})
    pairs = pairs.drop_duplicates()
    pairs = pairs[pairs.duplicated("question", keep=False)].sort_values(["question", "code"])
    parent = np.arange(len(shapes.cat.categories), dtype="int32")

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _, group in pairs.groupby("question", sort=False):
        members = group.code.to_numpy()
        for other in members[1:]:
            a, b = root(int(members[0])), root(int(other))
            if a != b:
                parent[max(a, b)] = min(a, b)
    classes = np.array([root(i) for i in range(len(parent))], dtype="int32")
    folded = int((classes != np.arange(len(parent))).sum())
    return pd.Series(classes[codes.to_numpy()], index=rows.index), folded


def deduplicate(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row per distinct rendered question, so a prefix that restates a question some shallower
    pool already poses is counted once, under that pool.
    """
    rows = rows.copy()
    rows["chain"], folded = fold_aliases(rows)
    rows = rows.drop(columns="shape")
    key = ["depth", "question"]
    ambiguous = int(rows.groupby(key, sort=False).bucket.nunique().gt(1).sum())
    unique = rows.sort_values("native", ascending=False).drop_duplicates(key, keep="first")
    native = rows[rows.native].drop_duplicates(key)
    overlap = int(len(native) + len(rows[~rows.native].drop_duplicates(key)) - len(unique))
    stats = {"rows_before_dedup": int(len(rows)), "questions": int(len(unique)),
             "native_questions": int(len(native)), "folded_chain_spellings": folded,
             "prefixes_restating_a_native_question": overlap,
             "ambiguous_bucket_keys": ambiguous}
    return unique.reset_index(drop=True), stats


def grid(unique: pd.DataFrame) -> pd.DataFrame:
    """Questions and distinct chains per depth and popularity decade, with and without prefixes."""
    frames = []
    for name, part in (("native", unique[unique.native]), ("all", unique)):
        agg = part.groupby(["depth", "bucket"]).agg(
            **{f"{name}_questions": ("question", "size"), f"{name}_chains": ("chain", "nunique")})
        frames.append(agg)
    return pd.concat(frames, axis=1).fillna(0).astype(int).reset_index()


def run_reduce(out: Path) -> Path:
    """Deduplicate every shard and write the grid the figure reads."""
    rows = load_shards(out)
    unique, stats = deduplicate(rows)
    cells = grid(unique)
    path = out / "prefix_grid.csv"
    cells.to_csv(path, index=False)
    (out / "prefix_grid.meta.json").write_text(json.dumps({
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), **stats,
        "skipped": [s for p in sorted(out.glob("part-*.skipped.json"))
                    for s in json.loads(p.read_text())],
        "axis": "pv_geomean over the prefix's own nodes 0..depth, each floored at 1",
        "dedup": "one question per (depth, rendered question text); a prefix restating a question "
                 "a shallower pool already poses is kept once, as that pool's; zero-head excluded",
    }, indent=2), encoding="utf-8")
    print(f"{stats['rows_before_dedup']} rows -> {stats['questions']} distinct questions "
          f"({stats['prefixes_restating_a_native_question']} prefixes restated a question a "
          f"built pool already poses, {stats['folded_chain_spellings']} chain spellings folded, "
          f"{stats['ambiguous_bucket_keys']} keys disagreed on a bucket); wrote {path}", flush=True)
    return path


def compact(n: int) -> str:
    """The cell label's own thousands notation, matching the decade-bucket design grid."""
    if n < 1000:
        return str(n)
    if n < 10_000:
        return f"{n / 1000:.1f}k"
    return f"{n / 1e6:.1f}M" if n >= 1_000_000 else f"{n / 1000:.0f}k"


def plot(cells: pd.DataFrame, fig_path: Path) -> Path:
    """The two-panel grid: what each depth holds on its own, and what its prefixes add."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    depths = sorted(cells.depth.unique())
    buckets = list(range(int(cells.bucket.min()), int(cells.bucket.max()) + 1))
    index = pd.MultiIndex.from_product([depths, buckets], names=["depth", "bucket"])
    table = cells.set_index(["depth", "bucket"]).reindex(index).fillna(0).astype(int)
    plt.rcParams.update({"font.size": 12, "text.color": "#182030",
                         "axes.labelcolor": "#424d60", "xtick.color": "#424d60",
                         "ytick.color": "#424d60"})
    fig, axes = plt.subplots(1, 2, figsize=(20, 8.5))
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#e2e6ed")
    panels = [("native", "Available pool: questions / chains"),
              ("all", "With every deeper chain's prefixes: questions / chains")]
    for ax, (prefix, title) in zip(axes, panels, strict=True):
        values = table[f"{prefix}_questions"].to_numpy().reshape(len(depths), len(buckets))
        chains = table[f"{prefix}_chains"].to_numpy().reshape(values.shape)
        norm = LogNorm(vmin=1, vmax=max(2, values.max()))
        ax.imshow(np.ma.masked_equal(values, 0), cmap=cmap, norm=norm, aspect="auto")
        for i, j in np.ndindex(values.shape):
            n = int(values[i, j])
            color = "white" if n > 0 and norm(n) > 0.57 else "#182030"
            ax.text(j, i, f"{compact(n)} / {chains[i, j]}", ha="center", va="center",
                    fontsize=11, color=color)
        ax.set_title(title, fontsize=21, pad=12)
        ax.set_yticks(range(len(depths)), depths)
        labels = [rf"$10^{{{b}}}$–$10^{{{b + 1}}}$" for b in buckets]
        ax.set_xticks(range(len(buckets)), labels, rotation=40, ha="right")
        ax.set_xlabel("pv_geomean (pageviews)", fontsize=15)
        ax.set_ylabel("Question depth (hops)", fontsize=15)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.subplots_adjust(left=0.045, right=0.995, top=0.93, bottom=0.19, wspace=0.09)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=180, bbox_inches="tight")
    fig.savefig(fig_path.with_suffix(".pdf"), bbox_inches="tight")
    table.to_csv(fig_path.with_suffix(".csv"))
    print(f"wrote {fig_path} and PDF/CSV companions", flush=True)
    return fig_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("shard", help="count one stride of the eligible pools")
    s.add_argument("--shard", type=int, required=True)
    s.add_argument("--of", type=int, required=True)
    s.add_argument("--out", type=Path, default=DEFAULT_OUT)
    s.add_argument("--min-items", type=int, default=DEFAULT_MIN_ITEMS)
    r = sub.add_parser("reduce", help="deduplicate every shard into the grid")
    r.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p = sub.add_parser("plot", help="draw the grid a reduce pass wrote")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--fig", type=Path,
                   default=Path("figures/dataset_construction/prefix_pool_grid.png"))
    args = ap.parse_args()
    if args.cmd == "shard":
        run_shard(args.shard, args.of, args.out, args.min_items)
    elif args.cmd == "reduce":
        run_reduce(args.out)
    else:
        plot(pd.read_csv(args.out / "prefix_grid.csv"), args.fig)


if __name__ == "__main__":
    main()
