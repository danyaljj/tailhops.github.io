"""Pooled acc-vs-geomean-by-effort figures for the random-sample sweep (`eval.sample_design`): one
line per reasoning effort, over items pooled across every split of one hop count, and again over
every split in the manifest.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comptail.analysis.plots import _effort_shades, yerr
from comptail.analysis.stats import binned_rate, log_bins
from comptail.config import CLOSED_BOOK, FIGURES_DIR
from comptail.data.paths import freq_table_path, results_dir
from comptail.eval.sample_design import SplitDesign, SweepManifest, load_manifest, manifest_path
from comptail.freq.pvtable import geomean_freq

N_BUCKETS = 12
MIN_BIN = 10


def _split_results_path(
    split: str, model: str, effort: str, *, results_root: Path | str, condition: str
) -> Path:
    return results_dir(split, model, effort, condition=condition, root=results_root) / (
        f"results_{split}.jsonl"
    )


def pooled_geomean_and_results(
    designs: list[SplitDesign], model: str, effort: str, *, results_root: Path | str,
    condition: str = CLOSED_BOOK,
) -> pd.DataFrame:
    """`(split, item_id, pv_geomean, pv_rank, pv_zipf_rank, pv_pct, correct_full)` rows over every
    design's SAMPLED items, joined to that split's own frozen freq table (unaffected by the
    sweep's `results_root`) — only the results half of the join lives under the sample sweep's
    own tree. `pv_rank` is `pv_geomean`'s ordinal rank (1=rarest, N=most popular) against the
    split's WHOLE freq table, not just the 500 sampled items — a plain position, not a
    percentile. `pv_zipf_rank` is the same ordering read the conventional Zipf way (1=most
    popular, N=rarest — `len(freq) - pv_rank + 1`), for any figure meant to read as a rank-frequency
    curve. `pv_pct` is `pv_rank` divided by the split's own pool size, so it IS a percentile
    (0=rarest, 100=most popular) and, unlike `pv_rank`, pools correctly across splits of
    different size.
    """
    frames = []
    for d in designs:
        freq = pd.read_csv(freq_table_path(d.split))
        freq = freq.assign(pv_geomean=geomean_freq(freq))
        freq["pv_rank"] = freq.pv_geomean.rank(method="average")
        freq["pv_zipf_rank"] = len(freq) - freq.pv_rank + 1
        freq["pv_pct"] = freq.pv_rank / len(freq) * 100.0
        freq = freq[["item_id", "pv_geomean", "pv_rank", "pv_zipf_rank", "pv_pct"]]
        freq = freq[freq.item_id.isin(d.item_ids)]
        path = _split_results_path(
            d.split, model, effort, results_root=results_root, condition=condition
        )
        if not path.exists():
            continue
        res = pd.read_json(path, lines=True)[["item_id", "correct_full"]]
        m = freq.merge(res, on="item_id", how="inner")
        m["split"] = d.split
        frames.append(m)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["item_id", "pv_geomean", "pv_rank", "pv_zipf_rank", "correct_full", "split"]
    )


def _figure_dir(seed: int, scope: str) -> Path:
    return FIGURES_DIR / f"sample_sweep_seed{seed}" / scope


def plot_pooled_acc_vs_geomean(
    designs: list[SplitDesign], model: str, efforts: list[str], *, seed: int, scope: str,
    results_root: Path | str, condition: str = CLOSED_BOOK, min_bin: int = MIN_BIN,
    n_buckets: int = N_BUCKETS,
) -> Path:
    """One figure: composed accuracy vs pooled `pv_geomean`, `n_buckets` equal-count log bins, one
    line per reasoning effort, pooling every item of every split in `designs`.
    """
    by_effort = {
        effort: pooled_geomean_and_results(
            designs, model, effort, results_root=results_root, condition=condition
        )
        for effort in efforts
    }
    all_geomean = np.concatenate(
        [df.pv_geomean.to_numpy(float) for df in by_effort.values() if len(df)]
    )
    if not len(all_geomean):
        raise SystemExit(f"no results found under {results_root} for scope={scope!r}")
    # Shared bins across efforts, so every curve is comparable bin-for-bin.
    bins = log_bins(all_geomean, n=n_buckets)
    colors = _effort_shades("vllm")

    fig, ax = plt.subplots(figsize=(10, 6))
    counts = []
    for effort in efforts:
        df = by_effort[effort]
        if not len(df):
            continue
        cx, rate, lo, hi, n = binned_rate(
            df.pv_geomean.to_numpy(float), df.correct_full.to_numpy(bool), bins
        )
        keep = n >= min_bin
        counts.append(len(df))
        ax.errorbar(
            cx[keep], rate[keep], yerr=yerr(rate[keep], lo[keep], hi[keep]),
            color=colors[effort], marker="o", markersize=4, linewidth=1.6, capsize=2,
            elinewidth=0.9, label=effort,
        )

    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"chain-mean pageviews (pv_geomean), {n_buckets} equal-count log bins")
    ax.set_ylabel("composed-question accuracy")
    n_splits = len({s for df in by_effort.values() for s in df.split.unique()})
    ax.set_title(
        f"{model} — composed accuracy vs popularity, by reasoning effort\n"
        f"{scope}  ({n_splits} splits, seed={seed}, n={min(counts) if counts else 0}"
        f"-{max(counts) if counts else 0} per effort)"
    )
    ax.grid(True, which="major", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="reasoning effort", frameon=False)
    fig.tight_layout()

    out_dir = _figure_dir(seed, scope)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"acc_vs_geomean_by_effort__{model.replace('/', '_')}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")
    return out


def plot_pooled_acc_vs_geomean_rank(
    designs: list[SplitDesign], model: str, efforts: list[str], *, seed: int, scope: str,
    results_root: Path | str, condition: str = CLOSED_BOOK, min_bin: int = MIN_BIN,
    n_buckets: int = N_BUCKETS,
) -> Path:
    """One figure: composed accuracy vs `pv_geomean`'s within-split ZIPF RANK
    (1=most popular, N=rarest — a plain position, not a percentile), `n_buckets` equal-width
    bins over the pooled ranks, one line per reasoning effort, pooling every item of every split
    in `designs`. Caveat: splits have different pool sizes, so a rank of 5,000 sits near the top
    of a 6,000-item split but mid-pack of a 100,000-item one — pooling raw ranks does not correct
    for that the way a percentile would.
    """
    by_effort = {
        effort: pooled_geomean_and_results(
            designs, model, effort, results_root=results_root, condition=condition
        )
        for effort in efforts
    }
    if not any(len(df) for df in by_effort.values()):
        raise SystemExit(f"no results found under {results_root} for scope={scope!r}")
    all_rank = np.concatenate(
        [df.pv_zipf_rank.to_numpy(float) for df in by_effort.values() if len(df)]
    )
    bins = np.linspace(all_rank.min(), all_rank.max(), n_buckets + 1)
    colors = _effort_shades("vllm")

    fig, ax = plt.subplots(figsize=(10, 6))
    counts = []
    for effort in efforts:
        df = by_effort[effort]
        if not len(df):
            continue
        cx, rate, lo, hi, n = binned_rate(
            df.pv_zipf_rank.to_numpy(float), df.correct_full.to_numpy(bool), bins
        )
        keep = n >= min_bin
        counts.append(len(df))
        ax.errorbar(
            cx[keep], rate[keep], yerr=yerr(rate[keep], lo[keep], hi[keep]),
            color=colors[effort], marker="o", markersize=4, linewidth=1.6, capsize=2,
            elinewidth=0.9, label=effort,
        )

    ax.set_ylim(0, 1)
    ax.set_xlabel(
        f"pv_geomean Zipf rank within split (1=most popular, N=rarest), "
        f"{n_buckets} equal-width bins"
    )
    ax.set_ylabel("composed-question accuracy")
    n_splits = len({s for df in by_effort.values() for s in df.split.unique()})
    ax.set_title(
        f"{model} — composed accuracy vs popularity ZIPF RANK, by reasoning effort\n"
        f"{scope}  ({n_splits} splits, seed={seed}, n={min(counts) if counts else 0}"
        f"-{max(counts) if counts else 0} per effort)"
    )
    ax.grid(True, which="major", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="reasoning effort", frameon=False)
    fig.tight_layout()

    out_dir = _figure_dir(seed, scope)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"acc_vs_geomean_rank_by_effort__{model.replace('/', '_')}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")
    return out


def plot_pooled_acc_vs_geomean_pct(
    designs: list[SplitDesign], model: str, efforts: list[str], *, seed: int, scope: str,
    results_root: Path | str, condition: str = CLOSED_BOOK, min_bin: int = MIN_BIN,
    n_buckets: int = N_BUCKETS,
) -> Path:
    """One figure: composed accuracy vs `pv_geomean`'s within-split PERCENTILE (0=rarest,
    100=most popular), `n_buckets` equal-width bins over the fixed 0-100 domain, one line per
    reasoning effort, pooling every item of every split in `designs`. Unlike `pv_rank`, a
    percentile is comparable across splits of different pool size by construction, so pooling it
    needs no further correction.
    """
    by_effort = {
        effort: pooled_geomean_and_results(
            designs, model, effort, results_root=results_root, condition=condition
        )
        for effort in efforts
    }
    if not any(len(df) for df in by_effort.values()):
        raise SystemExit(f"no results found under {results_root} for scope={scope!r}")
    bins = np.linspace(0.0, 100.0, n_buckets + 1)
    colors = _effort_shades("vllm")

    fig, ax = plt.subplots(figsize=(10, 6))
    counts = []
    for effort in efforts:
        df = by_effort[effort]
        if not len(df):
            continue
        cx, rate, lo, hi, n = binned_rate(
            df.pv_pct.to_numpy(float), df.correct_full.to_numpy(bool), bins
        )
        keep = n >= min_bin
        counts.append(len(df))
        ax.errorbar(
            cx[keep], rate[keep], yerr=yerr(rate[keep], lo[keep], hi[keep]),
            color=colors[effort], marker="o", markersize=4, linewidth=1.6, capsize=2,
            elinewidth=0.9, label=effort,
        )

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1)
    ax.set_xlabel(
        f"pv_geomean percentile within split (0=rarest, 100=most popular), "
        f"{n_buckets} equal-width bins"
    )
    ax.set_ylabel("composed-question accuracy")
    n_splits = len({s for df in by_effort.values() for s in df.split.unique()})
    ax.set_title(
        f"{model} — composed accuracy vs popularity PERCENTILE, by reasoning effort\n"
        f"{scope}  ({n_splits} splits, seed={seed}, n={min(counts) if counts else 0}"
        f"-{max(counts) if counts else 0} per effort)"
    )
    ax.grid(True, which="major", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="reasoning effort", frameon=False)
    fig.tight_layout()

    out_dir = _figure_dir(seed, scope)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"acc_vs_geomean_pct_by_effort__{model.replace('/', '_')}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")
    return out


def render_all(
    manifest: SweepManifest, model: str, efforts: list[str], *, results_root: Path | str,
    condition: str = CLOSED_BOOK, metrics: tuple[str, ...] = ("value", "rank"),
    per_split: bool = False, hops: list[int] | None = None, n_buckets: int = N_BUCKETS,
) -> None:
    """One figure per hop count, plus one pooling every split in the manifest, for each metric.

    `per_split` additionally renders one figure per individual split (no pooling across splits),
    filed under `{hops}-hop/{split}/` beside the pooled `{hops}-hop/` figure — a smoothness check
    for whether pooling splits at a given hop count is defensible. `hops` restricts which hop
    counts are rendered (the pooled "overall" figure is skipped whenever it is set, since it would
    silently mix in every hop count regardless).
    """
    by_hop = manifest.by_hop()
    selected_hops = sorted(by_hop) if hops is None else [h for h in hops if h in by_hop]
    plot_fns = {
        "value": plot_pooled_acc_vs_geomean,
        "rank": plot_pooled_acc_vs_geomean_rank,
        "pct": plot_pooled_acc_vs_geomean_pct,
    }
    for metric in metrics:
        plot_fn = plot_fns[metric]
        for h in selected_hops:
            plot_fn(
                by_hop[h], model, efforts, seed=manifest.seed, scope=f"{h}-hop",
                results_root=results_root, condition=condition, n_buckets=n_buckets,
            )
            if per_split:
                for design in by_hop[h]:
                    plot_fn(
                        [design], model, efforts, seed=manifest.seed,
                        scope=f"{h}-hop/{design.split}",
                        results_root=results_root, condition=condition, n_buckets=n_buckets,
                    )
        if hops is None:
            plot_fn(
                manifest.splits, model, efforts, seed=manifest.seed, scope="overall",
                results_root=results_root, condition=condition, n_buckets=n_buckets,
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--design-root", default="data/eval_runs/designs/uniform")
    ap.add_argument("--model", required=True)
    ap.add_argument("--efforts", nargs="+", default=["none", "low", "medium", "high"])
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--condition", default=CLOSED_BOOK)
    ap.add_argument("--hop", default="all", help="one hop count, or 'all' for every scope")
    ap.add_argument(
        "--metric", choices=["value", "rank", "pct", "all"], default="all",
        help="x-axis: raw pv_geomean, its within-split ordinal rank, its within-split "
        "percentile, or all three",
    )
    ap.add_argument(
        "--per-split", action="store_true",
        help="also render one figure per individual split, unpooled, under {hop}-hop/{split}/",
    )
    ap.add_argument(
        "--n-buckets", type=int, default=N_BUCKETS,
        help="equal-count/equal-width bins per figure; lower it if a per-split curve is too noisy",
    )
    args = ap.parse_args()

    metrics = ("value", "rank", "pct") if args.metric == "all" else (args.metric,)
    manifest = load_manifest(manifest_path(args.seed, args.design_root))
    hops = None if args.hop == "all" else [int(args.hop)]
    render_all(
        manifest, args.model, args.efforts, results_root=args.results_root,
        condition=args.condition, metrics=metrics, per_split=args.per_split, hops=hops,
        n_buckets=args.n_buckets,
    )


if __name__ == "__main__":
    main()
