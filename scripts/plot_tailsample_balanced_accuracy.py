"""Plot split-balanced composed accuracy for the high-effort tailsample hop layers."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


DESIGN = Path("data/eval_runs/designs/tailsample/seed0")
MODEL = "qwen-qwen3.5-9b"
RESULTS = Path("data/results") / MODEL
TAILSAMPLE_RESULTS = DESIGN / "results/results" / MODEL
OUTPUT = Path("figures/tailsample")


def scores_for_split(hop: int, split: str) -> pd.DataFrame:
    # The dedicated 12-hop composition run covers the complete frozen hop12 sample.
    if hop == 12:
        path = (TAILSAMPLE_RESULTS / f"{hop}-hop" / split / "closed-book/high"
                / f"results_{split}.jsonl")
    else:
        path = (RESULTS / f"{hop}-hop" / split / "closed-book/high"
                / f"results_full_{split}.jsonl")
    if not path.exists():
        return pd.DataFrame(columns=["item_id", "correct_full"])
    return pd.read_json(path, lines=True)[["item_id", "correct_full"]].drop_duplicates("item_id")


def main() -> None:
    items = pd.read_csv(DESIGN / "items.csv").query('layer != "joint"')
    frames = []
    for (hop, split), sample in items.groupby(["hops", "split"]):
        scored = sample.merge(scores_for_split(hop, split), on="item_id", how="inner")
        if not scored.empty:
            frames.append(scored)
    scored = pd.concat(frames, ignore_index=True)
    # Inverse split proportions make each observed split contribute equally.
    per_split = scored.groupby(["hops", "split"]).correct_full.agg(["mean", "size"])
    summary = per_split.groupby(level="hops").agg(
        accuracy=("mean", "mean"), n_scored=("size", "sum"), n_splits=("mean", "size")
    ).reset_index()
    summary["n_sampled"] = summary.hops.map(items.groupby("hops").size())
    summary["accuracy_pct"] = 100 * summary.accuracy

    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT / "high_effort_split_balanced_accuracy.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(summary.hops, summary.accuracy_pct, marker="o", linewidth=2.2, color="#2563a6")
    ax.set(xlabel="Hop", ylabel="Accuracy (%)", xticks=range(2, 13), ylim=(0, 100),
           title="High-effort composed accuracy by hop")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT / "high_effort_split_balanced_accuracy.png", dpi=200)
    fig.savefig(OUTPUT / "high_effort_split_balanced_accuracy.pdf")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
