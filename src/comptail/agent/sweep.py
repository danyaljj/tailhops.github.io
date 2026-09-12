"""Agentic-retrieval sweep: run one model across the effort ladder with the search tool enabled,
each rung a separate `run_search_eval.py` subprocess so vLLM's GPU state is torn down between
budgets.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from comptail import config
from comptail.eval.runner import EFFORT_LEVELS, NATIVE_EFFORTS, native_effort_model

REASONING_MODEL_DEFAULT = "Qwen/Qwen3.5-9B"
_RUN_SEARCH_EVAL = "comptail.agent.runner"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", required=True, help="split name (e.g. work_author_birthplace)")
    ap.add_argument("--model", default=REASONING_MODEL_DEFAULT)
    ap.add_argument(
        "--efforts",
        nargs="+",
        choices=list(EFFORT_LEVELS),
        default=None,
        help="effort levels to sweep (default: all, low->high)",
    )
    ap.add_argument("--limit", type=int, default=None, help="cap items (smoke test)")
    ap.add_argument("--top-k", type=int, default=config.SEARCH_TOP_K)
    ap.add_argument(
        "--max-turns", type=int, default=None,
        help="override every question's search-turn budget uniformly "
        "(default: scaled to each question's own hop depth, plus one forced-answer round)",
    )
    ap.add_argument(
        "--search-concurrency", type=int, default=16, help="parallel searches per round"
    )
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument(
        "--seed", type=int, default=None, help="decoding seed (reproducible sampling)"
    )
    args = ap.parse_args()
    efforts = args.efforts if args.efforts is not None else (
        NATIVE_EFFORTS if native_effort_model(args.model) else EFFORT_LEVELS
    )

    for effort in efforts:
        cmd = [
            sys.executable, "-m", _RUN_SEARCH_EVAL,
            "--split", args.split,
            "--model", args.model,
            "--effort", effort,
            "--top-k", str(args.top_k),
            "--search-concurrency", str(args.search_concurrency),
            "--gpu-mem", str(args.gpu_mem),
        ]
        if args.max_turns is not None:
            cmd += ["--max-turns", str(args.max_turns)]
        if args.limit is not None:
            cmd += ["--limit", str(args.limit)]
        if args.seed is not None:
            cmd += ["--seed", str(args.seed)]
        print(f"\n=== search effort={effort} (model={args.model}) ===", flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
