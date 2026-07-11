"""Reasoning-effort sweep: run one chat/thinking model across the effort ladder.

For a reasoning model (default Qwen3-8B) this evaluates a dataset at each level in
`["none", "low", "medium", "high", "xhigh"]`, writing one per-effort results file
(`results_{dataset}__{model_slug}__{effort}.jsonl`). Each level runs as a *separate*
`run_eval.py` subprocess so vLLM's GPU state is torn down cleanly between the
different thinking budgets (enable_thinking + max_tokens change per level).

Run:
    python scripts/run_reasoning_sweep.py --dataset wd_birthplace --limit 20   # smoke
    python scripts/run_reasoning_sweep.py --dataset wd_birthplace              # full
Then plot with scripts/plot_acc_vs_reasoning.py.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from comptail.eval.runner import EFFORT_LEVELS

REASONING_MODEL_DEFAULT = "Qwen/Qwen3-8B"
_RUN_EVAL = Path(__file__).with_name("run_eval.py")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, help="dataset name (e.g. wd_birthplace)")
    ap.add_argument("--model", default=REASONING_MODEL_DEFAULT)
    ap.add_argument(
        "--efforts",
        nargs="+",
        choices=list(EFFORT_LEVELS),
        default=list(EFFORT_LEVELS),
        help="effort levels to sweep (default: all, low->high)",
    )
    ap.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    ap.add_argument("--limit", type=int, default=None, help="cap items (smoke test)")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument(
        "--seed", type=int, default=None, help="decoding seed (reproducible sampling)"
    )
    args = ap.parse_args()

    for effort in args.efforts:
        cmd = [
            sys.executable, str(_RUN_EVAL),
            "--dataset", args.dataset,
            "--model", args.model,
            "--effort", effort,
            "--backend", args.backend,
            "--gpu-mem", str(args.gpu_mem),
        ]
        if args.limit is not None:
            cmd += ["--limit", str(args.limit)]
        if args.seed is not None:
            cmd += ["--seed", str(args.seed)]
        print(f"\n=== effort={effort} (model={args.model}) ===", flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
