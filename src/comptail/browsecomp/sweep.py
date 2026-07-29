"""BrowseComp sweep: run one model across the effort ladder in one condition, each rung a separate
subprocess so vLLM's GPU state is torn down between budgets.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from comptail import config
from comptail.browsecomp import DATASETS
from comptail.browsecomp.prompt import BROWSECOMP_EFFORT_LEVELS
from comptail.config import CLOSED_BOOK, OPEN_BOOK

REASONING_MODEL_DEFAULT = "Qwen/Qwen3.5-9B"
_MODULES = {
    CLOSED_BOOK: "comptail.browsecomp.runner",
    OPEN_BOOK: "comptail.browsecomp.search_runner",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--condition", choices=list(_MODULES), required=True)
    ap.add_argument("--dataset", choices=list(DATASETS), default="browsecomp_sample")
    ap.add_argument("--model", default=REASONING_MODEL_DEFAULT)
    ap.add_argument(
        "--efforts",
        nargs="+",
        choices=list(BROWSECOMP_EFFORT_LEVELS),
        default=list(BROWSECOMP_EFFORT_LEVELS),
        help="effort levels to sweep (default: all, low->high)",
    )
    ap.add_argument("--limit", type=int, default=None, help="cap items (smoke test)")
    ap.add_argument("--top-k", type=int, default=config.SEARCH_TOP_K)
    ap.add_argument("--max-turns", type=int, default=config.SEARCH_MAX_TURNS)
    ap.add_argument(
        "--search-concurrency", type=int, default=16, help="parallel searches per round"
    )
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument(
        "--seed", type=int, default=None, help="decoding seed (reproducible sampling)"
    )
    args = ap.parse_args()

    for effort in args.efforts:
        cmd = [
            sys.executable, "-m", _MODULES[args.condition],
            "--dataset", args.dataset,
            "--model", args.model,
            "--effort", effort,
            "--gpu-mem", str(args.gpu_mem),
        ]
        # Sequential rungs so later ones hit the search cache the earlier ones filled.
        if args.condition == OPEN_BOOK:
            cmd += [
                "--top-k", str(args.top_k),
                "--max-turns", str(args.max_turns),
                "--search-concurrency", str(args.search_concurrency),
            ]
        if args.limit is not None:
            cmd += ["--limit", str(args.limit)]
        if args.seed is not None:
            cmd += ["--seed", str(args.seed)]
        print(f"\n=== {args.condition} effort={effort} (model={args.model}) ===", flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
