"""Pairplot of f_head, f_bridge, f_answer for compositional 2wiki items,
to see whether rarity compounds across hops."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("data/freq_table_2wiki.csv")
comp = df[df["reasoning_type"] == "compositional"].copy()

cols = ["f_head", "f_bridge", "f_answer"]
# log10 transform, treating 0 as a hair below the smallest nonzero value
for c in cols:
    nz_min = comp.loc[comp[c] > 0, c].min()
    comp[f"log_{c}"] = np.log10(comp[c].clip(lower=nz_min / 2))

fig, axes = plt.subplots(1, 2, figsize=(13, 6))

pairs = [("f_head", "f_answer"), ("f_bridge", "f_answer")]
for ax, (x, y) in zip(axes, pairs):
    sc = ax.scatter(
        comp[x], comp[y],
        c=comp["min_path_freq"], cmap="viridis_r",
        norm=plt.matplotlib.colors.LogNorm(),
        s=10, alpha=0.6, linewidths=0,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"{x} (log scale)")
    ax.set_ylabel(f"{y} (log scale)")
    ax.set_title(f"{x} vs {y}")
    # y = x reference line
    lo = min(comp[x][comp[x] > 0].min(), comp[y][comp[y] > 0].min())
    hi = max(comp[x].max(), comp[y].max())
    ax.plot([lo, hi], [lo, hi], color="gray", linestyle="--", linewidth=0.8)

cbar = fig.colorbar(sc, ax=axes, shrink=0.8, pad=0.02)
cbar.set_label("min_path_freq (log scale)")

fig.suptitle(
    f"2WikiMultihopQA compositional: does hop rarity compound? (n={len(comp)})"
)
out_path = "figures/freq_pairplot_2wiki_compositional.png"
fig.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"saved to {out_path}")

corr = comp[["f_head", "f_bridge", "f_answer", "min_path_freq"]].apply(np.log1p).corr()
print(corr)
