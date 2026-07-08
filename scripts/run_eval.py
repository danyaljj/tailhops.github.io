"""Eval stage: frozen 2-hop items -> OLMo -> per-item correctness table.

Runs the DIRECT condition (2-hop question + the two single-hop controls) over a
whole dataset in one batched vLLM pass and freezes the results to
`data/results_{dataset}.jsonl` — the dependent-variable substrate `analysis`
joins to the frequency table on `item_id`.

Model is OLMo-2 *base* (`config.DEFAULT_MODEL`); prompting is few-shot, no
instruct template. Needs a free CUDA device — pin one with `CUDA_VISIBLE_DEVICES`
and shrink the KV cache with `--gpu-mem` when the GPUs are contended, or use
`--backend transformers` as a slower fallback.

Run:
    python scripts/run_eval.py --dataset 2wiki --limit 20    # smoke test
    python scripts/run_eval.py --dataset all                 # full run
"""

from __future__ import annotations

import argparse

from comptail.config import DATA_DIR
from comptail.data.dataset import load_items
from comptail.eval.model import load_backend
from comptail.eval.runner import Condition, run_eval

DATASETS = ["2wiki", "musique"]
# Templated datasets are selectable by name but excluded from the `all` default
# (they're built on demand and `all` targets the natural-language benchmarks).
# The `*_stratified` variants are the factorial scenario subsets written by
# scripts/stratify_by_popularity.py.
TEMPLATED = [
    "wd_advisor", "wd_advisor_stratified",
    "wd_birthplace", "wd_birthplace_stratified",
]


def _summary(results) -> str:
    n = len(results)
    if not n:
        return "no items"
    acc = lambda f: sum(f(r) for r in results) / n  # noqa: E731
    return (
        f"n={n}  acc_2hop={acc(lambda r: r.correct_2hop):.3f}  "
        f"acc_A={acc(lambda r: r.correct_a):.3f}  acc_B={acc(lambda r: r.correct_b):.3f}"
    )


def run_one(dataset: str, backend, condition: Condition, limit: int | None, max_new: int) -> None:
    items = load_items(DATA_DIR / f"items_{dataset}.jsonl")
    if limit is not None:
        items = items[:limit]
    out_path = DATA_DIR / f"results_{dataset}.jsonl"
    print(f"[{dataset}] evaluating {len(items)} items -> {out_path}")
    results = run_eval(
        items, backend, condition, max_new_tokens=max_new, out_path=out_path
    )
    print(f"[{dataset}] {_summary(results)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=[*DATASETS, *TEMPLATED, "all"], default="all")
    ap.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    ap.add_argument("--condition", choices=[c.value for c in Condition], default="direct")
    ap.add_argument("--limit", type=int, default=None, help="cap items per dataset")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument(
        "--gpu-mem", type=float, default=0.90, help="vLLM gpu_memory_utilization (vllm only)"
    )
    args = ap.parse_args()

    backend_kwargs = {"gpu_memory_utilization": args.gpu_mem} if args.backend == "vllm" else {}
    backend = load_backend(args.backend, **backend_kwargs)
    condition = Condition(args.condition)

    datasets = DATASETS if args.dataset == "all" else [args.dataset]
    for name in datasets:
        run_one(name, backend, condition, args.limit, args.max_new_tokens)


if __name__ == "__main__":
    main()
