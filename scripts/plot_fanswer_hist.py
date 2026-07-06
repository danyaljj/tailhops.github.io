"""Histogram of f_answer for compositional 2wiki items, to eyeball a longtail cutoff."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("data/freq_table_2wiki.csv")
comp = df[df["reasoning_type"] == "compositional"]

f_answer = comp["f_answer"].to_numpy()
nonzero = f_answer[f_answer > 0]
n_zero = (f_answer == 0).sum()

log_vals = np.log10(nonzero)
bins = np.logspace(0, log_vals.max(), 60)

fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(nonzero, bins=bins, color="#4C72B0", edgecolor="white", linewidth=0.3)
ax.set_xscale("log")
ax.set_xlabel("f_answer (log scale)")
ax.set_ylabel("count")
ax.set_title(
    f"2WikiMultihopQA compositional: f_answer distribution\n"
    f"(n={len(comp)}, {n_zero} with f_answer=0 excluded from plot)"
)

quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
colors = ["#C44E52", "#DD8452", "#55A868", "#DD8452", "#C44E52"]
for q, c in zip(quantiles, colors):
    val = np.quantile(nonzero, q)
    ax.axvline(val, color=c, linestyle="--", linewidth=1)
    ax.text(
        val, ax.get_ylim()[1] * 0.95, f"p{int(q*100)}={val:,.0f}",
        rotation=90, va="top", ha="right", fontsize=8, color=c,
    )

fig.tight_layout()
out_path = "figures/f_answer_hist_2wiki_compositional.png"
fig.savefig(out_path, dpi=150)
print(f"saved to {out_path}")
print(comp["f_answer"].describe())
for q in quantiles:
    print(f"p{int(q*100)}: {np.quantile(nonzero, q):,.1f}")
