"""The accuracy-vs-popularity curve at any generalized mean, joining a pool's frozen freq table to
its sweep results on `item_id` — the one place the two instruments meet.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from comptail.analysis.palette import (
    CONDITION_GEOMEAN_RAMP,
    CONDITION_MARKER,
    MARKER_SHAPE,
    sample_ramp,
)
from comptail.analysis.stats import binned_counts, decade_bins, log_bins, ols, wilson
from comptail.config import CLOSED_BOOK, DATA_DIR
from comptail.data.chains import CHAIN_SPECS
from comptail.data.naming import base_split, n_hops
from comptail.data.paths import RESULTS_DIRNAME, freq_table_path
from comptail.eval.runner import EFFORT_LEVELS
from comptail.freq.pvtable import geomean_freq, path_axes, power_mean_freq

# The two effort ladders, low->high, kept identical to `plots.effort_order`.
VLLM_EFFORT_ORDER = list(EFFORT_LEVELS)
OPENAI_EFFORT_ORDER = ["minimal", "low", "medium", "high"]
# Bins under this many items are dropped, since a full-height Wilson interval swamps the trend.
MIN_BIN = 10
# What the `zeros` selector may ask for over items carrying a zero-pageview node.
ZERO_MODES = ("include", "exclude", "only")
# Every condition at once, i.e. both ladders on one axis like `acc-vs-geomean-conditions` draws.
BOTH = "both"
# The interior of the p grid; the two endpoints are the min and the max, i.e. p = -+inf.
P_MIN, P_MAX, P_STEP = -3.0, 3.0, 0.1


def effort_order(efforts: Sequence[str]) -> tuple[list[str], str]:
    """The rungs of `efforts` in ladder order, with the backend whose ladder named them."""
    backend = "openai" if "minimal" in efforts else "vllm"
    ladder = OPENAI_EFFORT_ORDER if backend == "openai" else VLLM_EFFORT_ORDER
    known = [e for e in ladder if e in efforts]
    return known + sorted(set(efforts) - set(ladder)), backend


def effort_colors(condition: str, efforts: Sequence[str]) -> dict[str, str]:
    """One hex per rung off the condition's own ramp, sampled over the FULL ladder so a partial
    sweep keeps the colours the CLI figure gives it.
    """
    ordered, backend = effort_order(efforts)
    ladder = OPENAI_EFFORT_ORDER if backend == "openai" else VLLM_EFFORT_ORDER
    ramp = CONDITION_GEOMEAN_RAMP.get(condition, CONDITION_GEOMEAN_RAMP[CLOSED_BOOK])
    shades = dict(zip(ladder, sample_ramp(ramp, len(ladder)), strict=True))
    return {e: shades.get(e, "#888888") for e in ordered}


# --- what can be drawn --------------------------------------------------------


def available_runs(root: Path | str | None = None) -> list[dict]:
    """Every (model, split, condition) whose sweep results have a pageview table to join to."""
    base = Path(root or DATA_DIR)
    found: dict[tuple[str, str], dict] = {}
    # Globbed on the results file rather than `run_meta.json`, since a rung interrupted before it
    # wrote its meta still has results worth plotting.
    for path in sorted((base / RESULTS_DIRNAME).glob("*/*-hop/*/*/*/results_*.jsonl")):
        effort, condition, split = path.parts[-2], path.parts[-3], path.parts[-4]
        model_tag = path.parts[-6]
        if path.name != f"results_{split}.jsonl" or path.stat().st_size == 0:
            continue
        try:
            if not freq_table_path(split, root=base).is_file():
                continue
        except ValueError:  # a slug retired by the rename is not a run anybody can plot
            continue
        entry = found.setdefault((model_tag, split), {
            "split": split, "hops": n_hops(split), "model_tag": model_tag,
            "model": model_tag, "conditions": {},
        })
        entry["conditions"].setdefault(condition, []).append(effort)
        meta = path.parent / "run_meta.json"
        if meta.is_file():
            try:
                entry["model"] = json.loads(meta.read_text()).get("model") or entry["model"]
            except (OSError, json.JSONDecodeError):
                pass
    runs = []
    for entry in found.values():
        entry["conditions"] = {
            c: effort_order(e)[0] for c, e in sorted(entry["conditions"].items())
        }
        runs.append(entry)
    return sorted(runs, key=lambda r: (r["hops"], r["split"], r["model_tag"]))


def node_names(split: str) -> list[str]:
    """The chain's node names, off the registered spec where there is one and off the slug — which
    IS the chain — otherwise.
    """
    spec = CHAIN_SPECS.get(base_split(split))
    if spec is not None:
        return list(spec.node_names)
    return base_split(split).split("_")


def measures_for(split: str) -> list[dict]:
    """The y-axis menu: the composed question, each hop's own control, and each truncation depth."""
    hops = n_hops(split)
    names = node_names(split)
    labelled = len(names) == hops + 1
    out = [{"key": "full", "label": "composed (full)", "kind": "full", "index": hops - 1}]
    for k in range(1, hops + 1):
        label = f"hop {k}: {names[k - 1]} → {names[k]}" if labelled else f"hop {k}"
        out.append({"key": f"hop{k}", "label": label, "kind": "hop", "index": k - 1})
    for d in range(2, hops):
        out.append({"key": f"depth{d}", "label": f"depth {d} prefix", "kind": "prefix",
                    "index": d - 2})
    return out


def measure_mask(res: pd.DataFrame, measure: dict) -> np.ndarray:
    """One boolean column off a results frame, by the same map `eval/depth.py::slice_result` uses:
    the composed answer at `full`, `correct_hops[k-1]` at a hop and `correct_prefixes[d-2]` at a
    depth.
    """
    if measure["kind"] == "full":
        return res["correct_full"].to_numpy(bool)
    column = "correct_hops" if measure["kind"] == "hop" else "correct_prefixes"
    rows = res[column].tolist()
    index = int(measure["index"])
    if any(len(r) <= index for r in rows):
        raise ValueError(f"{measure['key']}: this run has no {column}[{index}] to read")
    return np.array([bool(r[index]) for r in rows])


# --- the join -----------------------------------------------------------------


@dataclass
class Run:
    """One (split, model, condition) sweep joined to its pageview table, rung by rung."""

    split: str
    hops: int
    model: str
    model_tag: str
    condition: str
    axes: list[str]
    freq: pd.DataFrame
    frames: dict[str, pd.DataFrame] = field(default_factory=dict)


def load_run(
    split: str, model_tag: str, condition: str, root: Path | str | None = None
) -> Run:
    """Read the pool's freq table once and inner-join every rung's results onto it on `item_id`."""
    base = Path(root or DATA_DIR)
    freq = pd.read_csv(freq_table_path(split, root=base))
    if not (axes := path_axes(freq)):
        raise ValueError(f"{split}: freq table carries no pv_* node columns to average")
    # A zero anywhere on the path means the article postdates the pageview window, which is its own
    # stratum rather than ordinary tail.
    keep = freq[["item_id", *axes]].copy()
    keep["zero"] = (freq[axes].astype(float) <= 0).any(axis=1)
    run_dir = base / RESULTS_DIRNAME / model_tag / f"{n_hops(split)}-hop" / split / condition
    model = model_tag
    frames: dict[str, pd.DataFrame] = {}
    for path in sorted(run_dir.glob(f"*/results_{split}.jsonl")):
        res = pd.read_json(path, lines=True)
        if res.empty:
            continue
        cols = ["item_id", "correct_full", "correct_hops"]
        if "correct_prefixes" in res.columns:
            cols.append("correct_prefixes")
        frames[path.parent.name] = keep.merge(res[cols], on="item_id", how="inner")
        meta = path.parent / "run_meta.json"
        if meta.is_file():
            try:
                model = json.loads(meta.read_text()).get("model") or model
            except (OSError, json.JSONDecodeError):
                pass
    if not frames:
        raise ValueError(f"no results under {run_dir}")
    return Run(split=split, hops=n_hops(split), model=model, model_tag=model_tag,
               condition=condition, axes=axes, freq=keep, frames=frames)


# --- the curve ----------------------------------------------------------------


def _select_zeros(frame: pd.DataFrame, zeros: str) -> pd.DataFrame:
    if zeros == "exclude":
        return frame[~frame["zero"]]
    if zeros == "only":
        return frame[frame["zero"]]
    return frame


def axis_label(p: float) -> str:
    """What the current `p` is, named where it is one of the axes this repo already has."""
    if p == -math.inf:
        return "minimum (min_path_freq)"
    if p == math.inf:
        return "maximum"
    if p == 0.0:
        return "geometric mean (pv_geomean)"
    if p == 1.0:
        return "arithmetic mean"
    if p == -1.0:
        return "harmonic mean"
    return f"power mean p={p:g}"


def curve(
    runs: Run | Sequence[Run],
    *,
    p: float = 0.0,
    measure: dict | None = None,
    bins: str | int = "decade",
    min_bin: int = MIN_BIN,
    zeros: str = "include",
) -> dict:
    """The binned accuracy of every rung against `M_p` over the chain's nodes, with Wilson bounds.

    Several `runs` are several CONDITIONS over one pool, which puts both ladders on one axis the
    way `plots.py acc-vs-geomean-conditions` does; bin edges are taken once over the whole pool so
    every rung of every condition shares them.
    """
    if zeros not in ZERO_MODES:
        raise ValueError(f"zeros must be one of {ZERO_MODES}, got {zeros!r}")
    runs = [runs] if isinstance(runs, Run) else list(runs)
    if not runs:
        raise ValueError("a curve needs at least one run")
    if len({r.split for r in runs}) > 1:
        raise ValueError("every condition on one axis must be the same pool")
    first = runs[0]
    measure = measure or measures_for(first.split)[0]
    # Every condition is the same pool, so one freq frame sets the axis and the bins for all.
    pool = _select_zeros(first.freq, zeros)
    if pool.empty:
        raise ValueError(f"no items left after zeros={zeros!r}")
    x_all = power_mean_freq(pool, p).to_numpy(float)
    edges = decade_bins(x_all) if bins == "decade" else log_bins(x_all, int(bins))
    several = len(runs) > 1

    series, notes = [], []
    for run in runs:
        colors = effort_colors(run.condition, list(run.frames))
        ordered, _ = effort_order(list(run.frames))
        for effort in ordered:
            frame = _select_zeros(run.frames[effort], zeros)
            if frame.empty:
                notes.append(f"{run.condition} {effort}: no items under zeros={zeros}")
                continue
            try:
                ok = measure_mask(frame, measure)
            except ValueError as exc:
                notes.append(f"{run.condition} {exc}")
                continue
            x = power_mean_freq(frame, p).to_numpy(float)
            centers, counts, hits = binned_counts(x, ok, edges)
            rates = [wilson(int(k), int(n)) for k, n in zip(hits, counts, strict=True)]
            points = [
                {"x": float(cx), "y": float(r[0]), "lo": float(r[1]), "hi": float(r[2]),
                 "n": int(n), "k": int(k)}
                for cx, n, k, r in zip(centers, counts, hits, rates, strict=True)
                if n >= min_bin
            ]
            dropped = int(counts.sum()) - sum(pt["n"] for pt in points)
            series.append({
                "effort": effort, "condition": run.condition,
                # Hue already carries the condition; the label only names it where both are drawn.
                "label": f"{run.condition} {effort}" if several else effort,
                "color": colors.get(effort, "#888888"),
                "marker": MARKER_SHAPE.get(CONDITION_MARKER.get(run.condition, "o"), "circle"),
                "points": points, "items": int(len(frame)), "sparse": dropped,
                "accuracy": float(ok.mean()), "slope": _slope(x, ok),
            })
    return {
        "split": first.split, "hops": first.hops, "model": first.model,
        "condition": BOTH if several else first.condition,
        "conditions": [r.condition for r in runs],
        "nodes": len(first.axes), "axes": first.axes,
        "p": None if math.isinf(p) else p, "p_label": axis_label(p),
        "measure": measure["key"], "measure_label": measure["label"],
        "bins": [float(e) for e in edges], "min_bin": min_bin, "zeros": zeros,
        "pool_items": int(len(pool)), "zero_items": int(first.freq["zero"].sum()),
        "spearman_vs_geomean": _spearman_vs_geomean(pool, p),
        "series": series, "notes": notes,
    }


def _slope(x: np.ndarray, ok: np.ndarray) -> float:
    """OLS slope of correctness on log10 of the axis — accuracy lost per decade of popularity."""
    if len(x) < 3:
        return float("nan")
    design = np.column_stack([np.ones(len(x)), np.log10(np.maximum(x, 1.0))])
    return float(ols(ok.astype(float), design, ["const", "log_pmean"]).coef[1])


def _spearman_vs_geomean(pool: pd.DataFrame, p: float) -> float:
    """How far the current axis has reordered the pool away from `pv_geomean`."""
    if p == 0.0:
        return 1.0
    from scipy.stats import spearmanr  # local import: keep this module offline-importable

    a = power_mean_freq(pool, p).to_numpy(float)
    b = geomean_freq(pool).to_numpy(float)
    return float(spearmanr(a, b).statistic)
