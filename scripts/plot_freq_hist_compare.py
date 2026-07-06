"""Side-by-side histograms of f_head, f_bridge, f_answer for compositional 2wiki items,
same style as the f_answer-only histogram, for easy visual comparison."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("data/freq_table_2wiki.csv")
comp = df[df["reasoning_type"] == "compositional"]

cols = ["f_head", "f_bridge", "f_answer"]
colors = ["#4C72B0", "#DD8452", "#55A868"]

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

for ax, col, color in zip(axes, cols, colors):
    vals = comp[col].to_numpy()
    nonzero = vals[vals > 0]
    n_zero = (vals == 0).sum()

    bins = np.logspace(0, np.log10(nonzero.max()), 40)
    ax.hist(nonzero, bins=bins, color=color, edgecolor="white", linewidth=0.3)
    ax.set_xscale("log")
    ax.set_xlabel(f"{col} (log scale)")
    if ax is axes[0]:
        ax.set_ylabel("count")
    ax.set_title(f"{col}\n(median={np.median(nonzero):,.0f}, {n_zero} zero excluded)")

fig.suptitle(
    f"2WikiMultihopQA compositional: f_head / f_bridge / f_answer compared (n={len(comp)})"
)
fig.tight_layout()
out_path = "figures/freq_hist_compare_2wiki_compositional.png"
fig.savefig(out_path, dpi=150)
print(f"saved to {out_path}")
