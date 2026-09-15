"""Knowledge-conditioned read of a random-sample sweep: the compositionality gap, each split's
permutation guessing floor, within- and between-split popularity slopes, and paired effort flips.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comptail.analysis.plots import _effort_shades, yerr
from comptail.analysis.stats import chance_corrected, wilson
from comptail.config import CLOSED_BOOK, FIGURES_DIR, model_tag
from comptail.data.paths import freq_table_path, items_path, results_dir
from comptail.data.split import item_from_dict, multihop_from_dict, sniff_item_kind
from comptail.eval.depth import slice_result
from comptail.eval.io import load_results, load_traces
from comptail.eval.runner import FULL_HOP, HopTrace, ItemResult, ItemTrace
from comptail.eval.sample_design import SplitDesign, load_manifest, manifest_path
from comptail.eval.scoring import normalize_answer
from comptail.freq.pvtable import geomean_freq, path_axes

EFFORTS = ("none", "low", "medium", "high")
MIN_CELL = 10


@dataclass(frozen=True)
class Run:
    """One (split, effort) cell of a sweep: its design, results, traces and sampled items."""

    design: SplitDesign
    effort: str
    results: list[ItemResult]
    traces: dict[str, ItemTrace]
    items: dict[str, Any]


def sampled_items(split: str, item_ids: Iterable[str]) -> dict[str, Any]:
    """The split's frozen items restricted to `item_ids`, parsed as whichever type the file
    holds.
    """
    path = items_path(split)
    parse = multihop_from_dict if sniff_item_kind(path) == "chain" else item_from_dict
    want, out = set(item_ids), {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip() and (d := json.loads(line))["item_id"] in want:
                out[d["item_id"]] = parse(d)
    return out


def iter_runs(
    designs: Sequence[SplitDesign], model: str, efforts: Sequence[str], *,
    results_root: Path | str, condition: str = CLOSED_BOOK, traces: bool = True,
) -> Iterator[Run]:
    """Every finished (split, effort) run of a sweep, loading one split's items once for all
    rungs.
    """
    for d in designs:
        items: dict[str, Any] | None = None
        for effort in efforts:
            run = results_dir(d.split, model, effort, condition=condition, root=results_root)
            rpath = run / f"results_{d.split}.jsonl"
            if not rpath.exists():
                continue
            if items is None:
                items = sampled_items(d.split, d.item_ids)
            tpath = run / f"traces_{d.split}.jsonl"
            tr = {t.item_id: t for t in load_traces(tpath)} if traces and tpath.exists() else {}
            yield Run(d, effort, load_results(rpath), tr, items)


def full_hop(trace: ItemTrace | None) -> HopTrace | None:
    """The composed question's `HopTrace` in an `ItemTrace`, else None."""
    if trace is None:
        return None
    return next((h for h in trace.hops if h.which == FULL_HOP), None)


def marginal_known(r: ItemResult) -> bool | None:
    """Whether the prefix one hop short of the full chain AND the last hop were both answered, the
    condition `item_penalty_marginal` holds as fact.
    """
    n = len(r.correct_hops)
    if n < 2 or (n > 2 and not r.correct_prefixes):
        return None
    return slice_result(r, n - 1) and bool(r.correct_hops[-1])


RowExtra = Callable[[Run, ItemResult, HopTrace | None, Any], dict[str, Any] | None]


def item_frame(runs: Iterable[Run], extra: RowExtra | None = None) -> pd.DataFrame:
    """One row per (item, effort) with its knowledge conditions, normalized extracted answer and
    gold forms, and whatever columns `extra` adds (a None from `extra` drops the row).
    """
    rows = []
    for run in runs:
        for r in run.results:
            full = full_hop(run.traces.get(r.item_id))
            item = run.items.get(r.item_id)
            row: dict[str, Any] = {
                "split": run.design.split,
                "hops": len(r.correct_hops),
                "effort": run.effort,
                "item_id": r.item_id,
                "correct": bool(r.correct_full),
                "n_known": int(sum(r.correct_hops)),
                "all_known": bool(all(r.correct_hops)),
                "marginal_known": marginal_known(r),
                "pred": normalize_answer(full.extracted) if full else None,
                "gold": (
                    "\t".join(normalize_answer(s) for s in item.answer.surface_forms())
                    if item else None
                ),
                "n_think": full.n_thinking_tokens if full else np.nan,
            }
            if extra is not None:
                more = extra(run, r, full, item)
                if more is None:
                    continue
                row.update(more)
            rows.append(row)
    return pd.DataFrame(rows)


def popularity_frame(split: str) -> pd.DataFrame:
    """`item_id`, log10 `pv_geomean`, its within-split percentile and split-centred value, and each
    node's log10 pageviews, over the split's WHOLE freq table.
    """
    freq = pd.read_csv(freq_table_path(split))
    lg = np.log10(geomean_freq(freq).clip(lower=1.0))
    out = pd.DataFrame({"item_id": freq.item_id, "lg": lg})
    out["lg_between"] = float(lg.mean())
    out["lg_within"] = out.lg - out.lg_between
    out["pct"] = lg.rank(method="average") / len(lg) * 100.0
    for i, ax in enumerate(path_axes(freq)):
        out[f"lg_node{i}"] = np.log10(freq[ax].astype(float).clip(lower=1.0))
    return out


def attach_popularity(df: pd.DataFrame) -> pd.DataFrame:
    """`df` joined on `item_id` to each of its splits' popularity frames, the one freq/eval
    join.
    """
    pops = [popularity_frame(s) for s in df.split.unique()]
    return df.merge(pd.concat(pops, ignore_index=True), on="item_id", how="left")


def _match(pred: str, gold: Sequence[str]) -> bool:
    """`scoring.is_correct` over already-normalized strings, since normalization is idempotent."""
    return any(g and g in pred for g in gold)


def permutation_floor(preds: Sequence[str], golds: Sequence[Sequence[str]]) -> float:
    """Expected accuracy with predictions shuffled across items — the exact mean over every i != j
    of whether prediction j matches gold i, counted over unique values.
    """
    n = len(preds)
    if n < 2:
        return math.nan
    gold_keys = [tuple(g) for g in golds]
    pc, gc = Counter(preds), Counter(gold_keys)
    hits = sum(cp * cg for p, cp in pc.items() for g, cg in gc.items() if _match(p, g))
    own = sum(_match(p, g) for p, g in zip(preds, gold_keys, strict=True))
    return (hits - own) / (n * (n - 1))


def floor_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per (split, effort): accuracy, its Wilson interval, the permutation floor, the
    chance-corrected accuracy, and whether the interval reaches down to the floor.
    """
    rows = []
    for (split, effort), g in df.dropna(subset=["pred", "gold"]).groupby(["split", "effort"]):
        k, n = int(g.correct.sum()), len(g)
        acc, lo, hi = wilson(k, n)
        floor = permutation_floor(list(g.pred), [s.split("\t") for s in g.gold])
        rows.append({
            "split": split, "effort": effort, "hops": int(g.hops.iloc[0]), "n": n, "acc": acc,
            "lo": lo, "hi": hi, "floor": floor,
            "cc": chance_corrected(acc, floor) if floor < 1 else math.nan,
            "at_floor": bool(lo <= floor),
        })
    return pd.DataFrame(rows)


def floor_summary(ft: pd.DataFrame) -> pd.DataFrame:
    """Per (hops, effort): pooled accuracy and floor, mean chance-corrected accuracy, and the share
    of splits statistically indistinguishable from their own floor.
    """
    return ft.groupby(["hops", "effort"]).apply(
        lambda g: pd.Series({
            "splits": len(g),
            "acc": np.average(g.acc, weights=g.n),
            "floor": np.average(g.floor, weights=g.n),
            "cc": np.average(g.cc.fillna(0), weights=g.n),
            "at_floor": g.at_floor.mean(),
        }),
        include_groups=False,
    ).reset_index()


def _rate(ok: pd.Series) -> tuple[int, float, float, float]:
    """(n, rate, Wilson lo, Wilson hi) of a boolean series."""
    n = len(ok)
    acc, lo, hi = wilson(int(ok.sum()), n)
    return n, acc, lo, hi


def gap_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per (hops, effort): composed accuracy overall, given every hop known, given the marginal
    prefix and last hop known, and given some hop missed (the shortcut rate).
    """
    rows = []
    for (hops, effort), g in df.groupby(["hops", "effort"]):
        row: dict[str, Any] = {"hops": hops, "effort": effort}
        conds = {
            "all": g,
            "all_known": g[g.all_known],
            "marginal": g[g.marginal_known.fillna(False).astype(bool)],
            "missed": g[~g.all_known],
        }
        for name, sub in conds.items():
            n, acc, lo, hi = _rate(sub.correct)
            row.update({f"n_{name}": n, f"acc_{name}": acc, f"lo_{name}": lo, f"hi_{name}": hi})
        row["gap_all_known"] = 1.0 - row["acc_all_known"] if row["n_all_known"] else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def popularity_slopes(df: pd.DataFrame, subsets: dict[str, str] | None = None) -> pd.DataFrame:
    """Per effort and subset, a split-clustered logit `correct ~ lg_within + lg_between + C(hops)`
    separating the within-split popularity slope from the between-split one.
    """
    import statsmodels.formula.api as smf  # local import: keep module offline-importable

    subsets = subsets or {"all": "", "marginal_known": "marginal_known == True"}
    rows = []
    for effort, g in df.dropna(subset=["lg_within"]).groupby("effort"):
        for name, query in subsets.items():
            sub = (g.query(query) if query else g).copy()
            sub["y"] = sub.correct.astype(int)
            row: dict[str, Any] = {"effort": effort, "subset": name, "n": len(sub)}
            try:
                # Hop dummies only where more than one hop count survives the subset.
                rhs = "lg_within + lg_between" + (" + C(hops)" if sub.hops.nunique() > 1 else "")
                fit = smf.logit(f"y ~ {rhs}", data=sub).fit(
                    disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(sub.split)[0]},
                )
                for term in ("lg_within", "lg_between"):
                    row[term], row[f"se_{term}"] = float(fit.params[term]), float(fit.bse[term])
            except Exception as exc:  # noqa: BLE001 — a separated or empty subset is a recorded gap
                row["error"] = type(exc).__name__
            rows.append(row)
    return pd.DataFrame(rows)


def paired_flips(df: pd.DataFrame, base: str = "none", by: str | None = None) -> pd.DataFrame:
    """Per rung (and per `by` group), items flipped wrong→right and right→wrong against `base`
    on the SAME items, with an exact two-sided McNemar p-value.
    """
    from scipy.stats import binomtest  # local import: keep module offline-importable

    wide = df.pivot_table(index="item_id", columns="effort", values="correct", aggfunc="first")
    if by is not None:
        wide = wide.join(df.drop_duplicates("item_id").set_index("item_id")[by])
    rows = []
    groups = wide.groupby(by, observed=True) if by is not None else [("all", wide)]
    for key, g in groups:
        for effort in [e for e in EFFORTS if e != base and e in g.columns]:
            pair = g[[base, effort]].dropna().astype(bool)
            gained = int((~pair[base] & pair[effort]).sum())
            lost = int((pair[base] & ~pair[effort]).sum())
            p = binomtest(min(gained, lost), gained + lost, 0.5).pvalue if gained + lost else 1.0
            rows.append({
                "group": key, "effort": effort, "n": len(pair), "gained": gained, "lost": lost,
                "net": (gained - lost) / len(pair) if len(pair) else math.nan, "p": p,
            })
    return pd.DataFrame(rows)


def figure_root(seed: int, scope: str) -> Path:
    """`figures/sample_sweep_seed{seed}/{scope}/`, beside the pooled acc-vs-geomean figures."""
    out = FIGURES_DIR / f"sample_sweep_seed{seed}" / scope
    out.mkdir(parents=True, exist_ok=True)
    return out


def _style(ax: plt.Axes) -> None:
    ax.grid(True, which="major", color="#DDDDDD", linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)


def plot_gap(gt: pd.DataFrame, efforts: Sequence[str], title: str, out: Path) -> Path:
    """Composed accuracy by hop count under three knowledge conditions, one line per rung."""
    colors = _effort_shades("vllm")
    panels = [
        ("all", "every item (unconditioned)"),
        ("all_known", "every hop answered on its own"),
        ("marginal", "prefix (N-1) and last hop answered"),
        ("missed", "some hop missed (shortcut rate)"),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(18, 4.8), sharey=True)
    for ax, (cond, label) in zip(axes, panels, strict=True):
        for effort in efforts:
            g = gt[(gt.effort == effort) & (gt[f"n_{cond}"] >= MIN_CELL)].sort_values("hops")
            if not len(g):
                continue
            rate = g[f"acc_{cond}"].to_numpy(float)
            err = yerr(rate, g[f"lo_{cond}"].to_numpy(float), g[f"hi_{cond}"].to_numpy(float))
            ax.errorbar(g.hops, rate, yerr=err, color=colors[effort], marker="o", markersize=4,
                        linewidth=1.5, capsize=2, elinewidth=0.9, label=effort)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("hops")
        ax.set_ylim(0, 1)
        _style(ax)
    axes[0].set_ylabel("composed-question accuracy")
    axes[0].legend(title="reasoning effort", frameon=False)
    fig.suptitle(f"{title}\ncells with n < {MIN_CELL} dropped", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_floor(fs: pd.DataFrame, efforts: Sequence[str], title: str, out: Path) -> Path:
    """Chance-corrected composed accuracy and the share of splits at their own floor, by hops."""
    colors = _effort_shades("vllm")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    width = 0.8 / len(efforts)
    for i, effort in enumerate(efforts):
        g = fs[fs.effort == effort].sort_values("hops")
        a1.plot(g.hops, g.cc, color=colors[effort], marker="o", markersize=4, label=effort)
        a2.bar(g.hops + (i - (len(efforts) - 1) / 2) * width, g.at_floor, width=width,
               color=colors[effort], label=effort)
    a1.axhline(0, color="#888888", linewidth=0.8)
    a1.set_ylabel("chance-corrected accuracy (permutation floor = 0)")
    a2.set_ylabel("share of splits whose Wilson interval reaches the floor")
    a2.set_ylim(0, 1)
    for ax in (a1, a2):
        ax.set_xlabel("hops")
        _style(ax)
    a1.legend(title="reasoning effort", frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_slopes(sl: pd.DataFrame, efforts: Sequence[str], title: str, out: Path) -> Path:
    """Forest plot of the within- and between-split popularity slopes per rung and subset."""
    ok = sl.dropna(subset=["lg_within"]) if "lg_within" in sl else sl.iloc[0:0]
    fig, ax = plt.subplots(figsize=(9, 0.45 * max(len(ok), 1) * 2 + 1.5))
    labels, y = [], 0
    for _, r in ok.iterrows():
        for term, color in (("lg_within", "#1f77b4"), ("lg_between", "#d62728")):
            ax.errorbar(r[term], y, xerr=1.96 * r[f"se_{term}"], fmt="o", color=color,
                        capsize=3, label=term if y < 2 else None)
            labels.append(f"{r.effort} · {r.subset} · {term} (n={int(r.n)})")
            y += 1
    ax.axvline(0, color="#888888", linewidth=0.8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("logit coefficient per decade of pv_geomean (95% CI, split-clustered)")
    ax.legend(frameon=False)
    _style(ax)
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_flips(pf: pd.DataFrame, efforts: Sequence[str], title: str, out: Path) -> Path:
    """Paired net effort gain over `none` by within-split popularity quintile, one bar per rung."""
    colors = _effort_shades("vllm")
    rungs = [e for e in efforts if e in set(pf.effort)]
    groups = sorted(pf.group.unique())
    fig, ax = plt.subplots(figsize=(10, 4.8))
    width = 0.8 / max(len(rungs), 1)
    for i, effort in enumerate(rungs):
        g = pf[pf.effort == effort].set_index("group").reindex(groups)
        ax.bar(np.arange(len(groups)) + (i - (len(rungs) - 1) / 2) * width, g.net, width=width,
               color=colors[effort], label=effort)
    ax.axhline(0, color="#888888", linewidth=0.8)
    ax.set_xticks(range(len(groups)), [str(g) for g in groups])
    ax.set_xlabel("within-split pv_geomean quintile (1 = rarest)")
    ax.set_ylabel("net paired gain over none: (gained − lost) / n")
    ax.legend(title="reasoning effort", frameon=False)
    _style(ax)
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def load_or_build(cache: Path, build: Callable[[], pd.DataFrame], fresh: bool) -> pd.DataFrame:
    """Read `cache` if present, else build the frame and write it, since a sweep's traces take
    minutes to parse.
    """
    if cache.exists() and not fresh:
        return pd.read_parquet(cache)
    df = build()
    df.to_parquet(cache, index=False)
    return df


def _print(name: str, df: pd.DataFrame) -> None:
    with pd.option_context("display.width", 200, "display.max_columns", 40,
                           "display.float_format", "{:.3f}".format):
        print(f"\n## {name}\n{df.to_string(index=False)}")


def run_report(
    designs: Sequence[SplitDesign], model: str, efforts: Sequence[str], *, seed: int,
    results_root: Path | str, condition: str = CLOSED_BOOK, fresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Build (or reuse) the item frame, write every table as csv and every figure, and return the
    tables.
    """
    out = figure_root(seed, "compgap")
    tag = model_tag(model)
    df = load_or_build(
        out / f"items__{tag}__{condition}.parquet",
        lambda: attach_popularity(item_frame(iter_runs(
            designs, model, efforts, results_root=results_root, condition=condition,
        ))),
        fresh,
    )
    head = f"{model} — {condition}, seed={seed}, {df.split.nunique()} splits"
    gt = gap_table(df)
    ft = floor_table(df)
    fs = floor_summary(ft)
    sl = popularity_slopes(df)
    df["quintile"] = pd.cut(df.pct, [0, 20, 40, 60, 80, 100], labels=[1, 2, 3, 4, 5])
    pf_all = paired_flips(df)
    pf = paired_flips(df, by="quintile")
    tables = {"gap": gt, "floor_by_split": ft, "floor": fs, "slopes": sl,
              "flips": pf_all, "flips_by_quintile": pf}
    for name, t in tables.items():
        t.to_csv(out / f"{name}__{tag}__{condition}.csv", index=False)
        _print(name, t)
    for fig in (
        plot_gap(gt, efforts, f"{head}\ncomposed accuracy by knowledge condition",
                 out / f"gap__{tag}__{condition}.png"),
        plot_floor(fs, efforts, f"{head}\naccuracy above each split's permutation floor",
                   out / f"floor__{tag}__{condition}.png"),
        plot_slopes(sl, efforts, f"{head}\npopularity slope within vs between splits",
                    out / f"slopes__{tag}__{condition}.png"),
        plot_flips(pf, efforts, f"{head}\npaired effort gain by popularity quintile",
                   out / f"flips__{tag}__{condition}.png"),
    ):
        print(f"wrote {fig}")
    return tables


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--design-root", default="data/eval_runs/designs/uniform")
    ap.add_argument("--model", required=True)
    ap.add_argument("--efforts", nargs="+", default=list(EFFORTS))
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--condition", default=CLOSED_BOOK)
    ap.add_argument("--fresh", action="store_true", help="re-parse the traces, ignoring the cache")
    args = ap.parse_args()
    manifest = load_manifest(manifest_path(args.seed, args.design_root))
    run_report(
        manifest.splits, args.model, args.efforts, seed=args.seed,
        results_root=args.results_root, condition=args.condition, fresh=args.fresh,
    )


if __name__ == "__main__":
    main()
