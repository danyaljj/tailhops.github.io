"""Side-by-side histograms of head/bridge/answer *pageviews* for the templated
wd_advisor dataset — the popularity analogue of plot_freq_hist_compare.py.

Same three-panel log-histogram style as the 2wiki figure, but on the Wikipedia
pageview axis (pv_head / pv_bridge / pv_answer), which is the popularity instrument
for this dataset. Shows how far into the tail each role reaches; the answer panel
is the axis the reframed thesis sweeps on.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("data/freq_table_wd_advisor.csv")

cols = ["pv_head", "pv_bridge", "pv_answer"]
colors = ["#4C72B0", "#DD8452", "#55A868"]

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

for ax, col, color in zip(axes, cols, colors):
    vals = df[col].to_numpy()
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
    "Templated advisor-of-author: pv_head / pv_bridge / pv_answer compared "
    f"(n={len(df)})"
)
fig.tight_layout()
out_path = "figures/freq_hist_compare_wd_advisor.png"
fig.savefig(out_path, dpi=150)
print(f"saved to {out_path}")
