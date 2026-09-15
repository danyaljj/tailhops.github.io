"""Design a random-sample sweep: N splits per hop count, M items per split, frozen to a manifest so
every later stage (runner, slurm, analysis) reads the same fixed selection.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from comptail.config import DATA_DIR
from comptail.data.split import sniff_item_kind
from comptail.eval.runner import load_split_items

DEFAULT_PER_HOP = 10
DEFAULT_N_ITEMS = 500
DEFAULT_MIN_ITEMS = 500


@dataclass
class SplitDesign:
    split: str
    n_hops: int
    n_sampled: int
    item_ids: list[str]


@dataclass
class SweepManifest:
    seed: int
    per_hop: int
    n_items: int
    min_items: int
    splits: list[SplitDesign]

    def by_hop(self) -> dict[int, list[SplitDesign]]:
        out: dict[int, list[SplitDesign]] = {}
        for s in self.splits:
            out.setdefault(s.n_hops, []).append(s)
        return out


DEFAULT_ABSOLUTE_MIN_ITEMS = 20


def pool_counts_by_hop() -> dict[int, dict[str, int]]:
    """Every LINEAR pool (chain or twohop, never a parallel/graph split) and its whole-pool item
    count, grouped by hop count, whatever the count. Enumerated straight off the data tree rather
    than the `CHAIN_SPECS` registry, which a webapp-built pool never joins
    (`data/__init__.py::item_kind`); the registry covers only 49 of the ~360 pools on disk. Hop
    count comes from the `{n}-hop` directory name itself, the one place every build (registered or
    not) agrees.
    """
    out: dict[int, dict[str, int]] = {}
    for path in sorted(Path(DATA_DIR).glob("*-hop/*/items.jsonl")):
        kind = sniff_item_kind(path)
        if kind not in ("chain", "twohop"):
            continue
        with path.open(encoding="utf-8") as fh:
            n = sum(1 for _ in fh)
        hops = int(path.parent.parent.name.removesuffix("-hop"))
        out.setdefault(hops, {})[path.parent.name] = n
    return out


def select_splits(
    seed: int,
    per_hop: int = DEFAULT_PER_HOP,
    min_items: int = DEFAULT_MIN_ITEMS,
    absolute_min_items: int = DEFAULT_ABSOLUTE_MIN_ITEMS,
) -> dict[int, list[str]]:
    """Randomly draw up to `per_hop` pools of at least `min_items` items per hop count. A hop short
    of `per_hop` at that floor is topped up DETERMINISTICALLY with its largest remaining pools down
    to `absolute_min_items`, biggest first rather than at random, so a topped-up hop stays as close
    to the `min_items` standard as that hop's own builds allow.
    """
    rng = random.Random(seed)
    counts = pool_counts_by_hop()
    chosen: dict[int, list[str]] = {}
    for hops in sorted(counts):
        full = sorted(p for p, c in counts[hops].items() if c >= min_items)
        k = min(per_hop, len(full))
        picked = list(rng.sample(full, k)) if k else []
        if len(picked) < per_hop:
            rest = counts[hops].items()
            thin = sorted(
                ((p, c) for p, c in rest if p not in full and c >= absolute_min_items),
                key=lambda pc: (-pc[1], pc[0]),
            )
            picked += [p for p, _ in thin[: per_hop - len(picked)]]
        chosen[hops] = sorted(picked)
    return chosen


def sample_item_ids(split: str, n: int, seed: int) -> list[str]:
    """Randomly draw `n` item_ids from a split's frozen items, seeded off the split name so each
    split's draw is independent and reproducible on its own.
    """
    items = load_split_items(split)
    rng = random.Random(f"{seed}:{split}")
    k = min(n, len(items))
    drawn = rng.sample(items, k)
    return sorted(it.item_id for it in drawn)


def build_manifest(
    seed: int,
    per_hop: int = DEFAULT_PER_HOP,
    n_items: int = DEFAULT_N_ITEMS,
    min_items: int = DEFAULT_MIN_ITEMS,
    absolute_min_items: int = DEFAULT_ABSOLUTE_MIN_ITEMS,
) -> SweepManifest:
    chosen = select_splits(seed, per_hop, min_items, absolute_min_items)
    splits: list[SplitDesign] = []
    for hops in sorted(chosen):
        for split in chosen[hops]:
            ids = sample_item_ids(split, n_items, seed)
            splits.append(SplitDesign(split=split, n_hops=hops, n_sampled=len(ids), item_ids=ids))
    return SweepManifest(
        seed=seed, per_hop=per_hop, n_items=n_items, min_items=min_items, splits=splits
    )


def manifest_path(seed: int, root: Path | str | None = None) -> Path:
    base = Path(root) if root is not None else Path("data/eval_runs/designs/uniform")
    return base / f"seed{seed}" / "manifest.json"


def dump_manifest(manifest: SweepManifest, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({**asdict(manifest)}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    # One flat text file per hop, `<split> <n_items>` per line, so the slurm array can index
    # without parsing json in bash.
    for hops, designs in manifest.by_hop().items():
        (path.parent / f"splits_{hops}hop.txt").write_text(
            "\n".join(d.split for d in designs) + "\n", encoding="utf-8"
        )
    all_splits = [d.split for d in manifest.splits]
    (path.parent / "splits_all.txt").write_text("\n".join(all_splits) + "\n", encoding="utf-8")
    # One item_id list per split, so the runner reads a small file rather than the whole manifest.
    ids_dir = path.parent / "item_ids"
    ids_dir.mkdir(parents=True, exist_ok=True)
    for d in manifest.splits:
        (ids_dir / f"{d.split}.json").write_text(
            json.dumps(d.item_ids, ensure_ascii=False), encoding="utf-8"
        )


def load_manifest(path: Path) -> SweepManifest:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return SweepManifest(
        seed=data["seed"],
        per_hop=data["per_hop"],
        n_items=data["n_items"],
        min_items=data["min_items"],
        splits=[SplitDesign(**s) for s in data["splits"]],
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-hop", type=int, default=DEFAULT_PER_HOP)
    ap.add_argument("--n-items", type=int, default=DEFAULT_N_ITEMS)
    ap.add_argument("--min-items", type=int, default=DEFAULT_MIN_ITEMS)
    ap.add_argument(
        "--absolute-min-items", type=int, default=DEFAULT_ABSOLUTE_MIN_ITEMS,
        help="floor a topped-up hop's thinnest pool must still clear",
    )
    ap.add_argument("--out-root", default="data/eval_runs/designs/uniform")
    args = ap.parse_args()

    manifest = build_manifest(
        args.seed, args.per_hop, args.n_items, args.min_items, args.absolute_min_items
    )
    path = manifest_path(args.seed, args.out_root)
    dump_manifest(manifest, path)

    by_hop = manifest.by_hop()
    print(f"seed={args.seed}  per_hop={args.per_hop}  n_items={args.n_items}")
    for hops in sorted(by_hop):
        designs = by_hop[hops]
        short = "  SHORT" if len(designs) < args.per_hop else ""
        print(f"  {hops:>2}-hop: {len(designs)} splits{short}  -> " + ", ".join(
            f"{d.split}({d.n_sampled})" for d in designs
        ))
    print(f"total splits: {len(manifest.splits)}")
    print(f"manifest -> {path}")


if __name__ == "__main__":
    main()
