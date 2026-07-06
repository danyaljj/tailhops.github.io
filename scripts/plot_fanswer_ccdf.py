"""Rank-frequency / CCDF view of f_answer for compositional 2wiki items."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("data/freq_table_2wiki.csv")
comp = df[df["reasoning_type"] == "compositional"]

f_answer = comp["f_answer"].to_numpy()
nonzero = np.sort(f_answer[f_answer > 0])
n = len(nonzero)
n_zero = (f_answer == 0).sum()

# CCDF: fraction of items with f_answer >= x
ccdf = 1.0 - np.arange(n) / n

fig, axes = plt.subplots(1, 2, figsize=(13, 6))

# --- Rank-frequency (Zipf) plot ---
ax = axes[0]
rank = np.arange(1, n + 1)
ax.plot(rank, nonzero[::-1], color="#4C72B0", linewidth=1.2)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("rank (1 = most frequent)")
ax.set_ylabel("f_answer (log scale)")
ax.set_title("Rank-frequency plot")

# --- CCDF ---
ax = axes[1]
ax.plot(nonzero, ccdf, color="#55A868", linewidth=1.2)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("f_answer (log scale)")
ax.set_ylabel("P(f_answer >= x)")
ax.set_title("Complementary CDF")

quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
colors = ["#C44E52", "#DD8452", "#8172B2", "#DD8452", "#C44E52"]
for q, c in zip(quantiles, colors):
    val = np.quantile(nonzero, q)
    ax.axvline(val, color=c, linestyle="--", linewidth=1)
    ax.text(val, 1.0, f"p{int(q*100)}={val:,.0f}", rotation=90,
            va="top", ha="right", fontsize=7, color=c)

fig.suptitle(
    f"2WikiMultihopQA compositional: f_answer long-tail views "
    f"(n={n}, {n_zero} zero-freq excluded)"
)
fig.tight_layout()
out_path = "figures/f_answer_ccdf_2wiki_compositional.png"
fig.savefig(out_path, dpi=150)
print(f"saved to {out_path}")
