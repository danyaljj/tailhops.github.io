"""Reasoning-effort sweep: run one chat/thinking model across the effort ladder, each level as a
separate `run_eval.py` subprocess so vLLM's GPU state is torn down between budgets.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from comptail.eval.runner import EFFORT_LEVELS, NATIVE_EFFORTS, native_effort_model

REASONING_MODEL_DEFAULT = "Qwen/Qwen3.5-9B"
_RUN_EVAL = "comptail.eval.runner"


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
    ap.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    ap.add_argument("--limit", type=int, default=None, help="cap items (smoke test)")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument(
        "--seed", type=int, default=None, help="decoding seed (reproducible sampling)"
    )
    ap.add_argument(
        "--item-ids-file", default=None,
        help="json list of item_ids to restrict the split to (a fixed random sample)",
    )
    ap.add_argument(
        "--out-root", default=None,
        help="write under this root instead of the default data/results/ tree",
    )
    args = ap.parse_args()
    efforts = args.efforts if args.efforts is not None else (
        NATIVE_EFFORTS if native_effort_model(args.model) else tuple(
            effort for effort in EFFORT_LEVELS if effort != "thinking"
        )
    )

    for effort in efforts:
        cmd = [
            sys.executable, "-m", _RUN_EVAL,
            "--split", args.split,
            "--model", args.model,
            "--effort", effort,
            "--backend", args.backend,
            "--gpu-mem", str(args.gpu_mem),
        ]
        if args.limit is not None:
            cmd += ["--limit", str(args.limit)]
        if args.seed is not None:
            cmd += ["--seed", str(args.seed)]
        if args.item_ids_file is not None:
            cmd += ["--item-ids-file", args.item_ids_file]
        if args.out_root is not None:
            cmd += ["--out-root", args.out_root]
        print(f"\n=== effort={effort} (model={args.model}) ===", flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
