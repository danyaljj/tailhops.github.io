"""Required figure: long-tail vs dense accuracy on f_answer (grouped bars).

Splits items into the long-tail-answer group (f_answer<=p25 & f_head>p25) and the
common-answer mirror (f_answer>=p75 & f_head>p25), then shows acc_2hop / acc_A /
acc_B and the compositional penalty side by side. The gap between the two groups
is the effect of answer rarity on accuracy, with the penalty isolating
*composition* failure from plain missing knowledge.
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
from _accplot import COL_DENSE, COL_LONGTAIL, DATASET_LABEL, wilson

from comptail.analysis.join import load_merged


def _rate_ci(correct: np.ndarray):
    p, lo, hi = wilson(int(correct.sum()), len(correct))
    return p, lo, hi


def _penalty_ci(df, n_boot: int = 2000, seed: int = 0):
    """Bootstrap point estimate + 95% CI for the aggregate penalty
    mean(2hop) - mean(a)*mean(b)."""
    rng = np.random.default_rng(seed)
    t = df.correct_2hop.to_numpy(float)
    a = df.correct_a.to_numpy(float)
    b = df.correct_b.to_numpy(float)
    point = t.mean() - a.mean() * b.mean()
    n = len(df)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        s = rng.integers(0, n, n)
        boots[i] = t[s].mean() - a[s].mean() * b[s].mean()
    return point, np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def make_plot(dataset: str) -> str:
    df = load_merged(dataset)
    lt = df[df.is_longtail]
    dn = df[df.is_dense]

    metrics = ["acc_2hop", "acc_A", "acc_B", "penalty"]
    groups = {"long-tail answer": (lt, COL_LONGTAIL), "dense answer": (dn, COL_DENSE)}

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(metrics))
    width = 0.38

    for gi, (label, (g, color)) in enumerate(groups.items()):
        vals, los, his = [], [], []
        for m in metrics:
            if m == "acc_2hop":
                p, lo, hi = _rate_ci(g.correct_2hop.to_numpy(bool))
            elif m == "acc_A":
                p, lo, hi = _rate_ci(g.correct_a.to_numpy(bool))
            elif m == "acc_B":
                p, lo, hi = _rate_ci(g.correct_b.to_numpy(bool))
            else:
                p, lo, hi = _penalty_ci(g)
            vals.append(p)
            los.append(p - lo)
            his.append(hi - p)
        offset = (gi - 0.5) * width
        bars = ax.bar(
            x + offset, vals, width, label=f"{label} (n={len(g)})",
            color=color, yerr=[los, his], capsize=3, edgecolor="white", linewidth=0.5,
        )
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)

    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["2-hop acc", "acc_A\n(head→bridge)", "acc_B\n(bridge→answer)", "penalty"])
    ax.set_ylabel("accuracy / penalty")
    ax.set_title(
        f"{DATASET_LABEL[dataset]}: long-tail vs dense answer\n"
        f"(long-tail: f_answer≤p25 & f_head>p25;  dense: f_answer≥p75 & f_head>p25)"
    )
    ax.legend()
    fig.tight_layout()
    out = f"figures/acc_longtail_vs_dense_{dataset}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved to {out}  (long-tail n={len(lt)}, dense n={len(dn)})")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["2wiki", "musique", "all"], default="all")
    args = ap.parse_args()
    datasets = ["2wiki", "musique"] if args.dataset == "all" else [args.dataset]
    for ds in datasets:
        make_plot(ds)


if __name__ == "__main__":
    main()
