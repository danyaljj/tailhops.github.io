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
from comptail.eval.runner import EFFORT_LEVELS, REASONING_SYSTEM, Condition, run_eval

REASONING_MODEL_DEFAULT = "Qwen/Qwen3-8B"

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


def _slug(model: str) -> str:
    """Filesystem-safe tag for a HF model id (`Qwen/Qwen3-8B` -> `qwen-qwen3-8b`)."""
    return model.lower().replace("/", "-")


def run_one(
    dataset: str,
    backend,
    condition: Condition,
    limit: int | None,
    max_new: int,
    *,
    effort: str | None = None,
    model: str = "",
    save_traces: bool = True,
) -> None:
    items = load_items(DATA_DIR / f"items_{dataset}.jsonl")
    if limit is not None:
        items = items[:limit]
    # Reasoning sweeps write per-(model, effort) files so runs don't overwrite;
    # the legacy base path keeps the flat results_{dataset}.jsonl name.
    if effort is not None:
        out_path = DATA_DIR / f"results_{dataset}__{_slug(model)}__{effort}.jsonl"
    else:
        out_path = DATA_DIR / f"results_{dataset}.jsonl"
    # Cache raw <think> traces alongside the scored table (reasoning runs only —
    # the greedy base path emits one line, nothing to inspect). Same naming stem so
    # results_* and traces_* pair up per (dataset, model, effort).
    traces_path = None
    if effort is not None and save_traces:
        traces_path = DATA_DIR / f"traces_{dataset}__{_slug(model)}__{effort}.jsonl"
    print(f"[{dataset}] evaluating {len(items)} items -> {out_path}")
    if traces_path is not None:
        print(f"[{dataset}] caching reasoning traces -> {traces_path}")
    results = run_eval(
        items,
        backend,
        condition,
        effort=effort,
        model=model,
        max_new_tokens=max_new,
        out_path=out_path,
        traces_path=traces_path,
    )
    print(f"[{dataset}] {_summary(results)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=[*DATASETS, *TEMPLATED, "all"], default="all")
    ap.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    ap.add_argument("--condition", choices=[c.value for c in Condition], default="direct")
    ap.add_argument(
        "--model",
        default=None,
        help="HF model id. Defaults to the base OLMo (config.DEFAULT_MODEL) unless "
        f"--effort is given, then {REASONING_MODEL_DEFAULT}.",
    )
    ap.add_argument(
        "--effort",
        choices=list(EFFORT_LEVELS),
        default=None,
        help="reasoning-effort level (enables chat/thinking mode)",
    )
    ap.add_argument("--limit", type=int, default=None, help="cap items per dataset")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument(
        "--save-traces",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="cache raw <think> traces to traces_*.jsonl (reasoning runs only; "
        "on by default). Use --no-save-traces to skip.",
    )
    ap.add_argument(
        "--seed", type=int, default=None,
        help="decoding seed for the sampled chat/reasoning path (reproducibility)",
    )
    ap.add_argument(
        "--gpu-mem", type=float, default=0.90, help="vLLM gpu_memory_utilization (vllm only)"
    )
    args = ap.parse_args()

    reasoning = args.effort is not None
    model = args.model or (REASONING_MODEL_DEFAULT if reasoning else None)

    backend_kwargs: dict = {}
    if args.backend == "vllm":
        backend_kwargs["gpu_memory_utilization"] = args.gpu_mem
    if model is not None:
        backend_kwargs["model"] = model
    if reasoning:
        # Chat/thinking mode: enable_thinking comes from the effort ladder; decoding
        # is sampled (not greedy) with model-recommended defaults inside the backend.
        enable_thinking, _ = EFFORT_LEVELS[args.effort]
        backend_kwargs.update(
            chat=True, enable_thinking=enable_thinking, system=REASONING_SYSTEM,
            seed=args.seed,
        )

    backend = load_backend(args.backend, **backend_kwargs)
    # In reasoning mode run_eval overrides condition from the effort; pass the base
    # condition through for the legacy path.
    condition = Condition(args.condition)

    datasets = DATASETS if args.dataset == "all" else [args.dataset]
    for name in datasets:
        run_one(
            name,
            backend,
            condition,
            args.limit,
            args.max_new_tokens,
            effort=args.effort,
            model=model or "",
            save_traces=args.save_traces,
        )


if __name__ == "__main__":
    main()
