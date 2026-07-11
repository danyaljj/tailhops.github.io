"""Eval stage: frozen 2-hop items -> model -> per-item correctness table.

Runs the DIRECT condition (2-hop question + the two single-hop controls) over a
whole dataset and freezes the results to JSONL — the dependent-variable substrate
`analysis` joins to the frequency table on `item_id`.

Backends:
  * `vllm` / `transformers` — in-process. Base OLMo (`config.DEFAULT_MODEL`),
    few-shot prompting, results -> `data/results_{dataset}.jsonl`. With `--effort`
    it switches to a chat/thinking model (default Qwen3) and sweeps the local
    reasoning-effort ladder, writing per-(model, effort) files + `<think>` traces.
  * `openai` — an OpenAI-Chat-Completions-compatible API gateway (e.g. gpt-5-nano).
    Reasoning is hidden server-side, so the visible content is the answer (the base
    few-shot path, no <think> extraction). Sweeps one or all gateway reasoning
    budgets; each budget's results go to
    `data/results/{model_tag}/{effort}/results_{dataset}.jsonl` (+ a `run_meta.json`
    sidecar) so the budget runs don't overwrite each other. Same JSONL schema as the
    in-process backends, so `analysis`/plots consume it unchanged.

Run:
    python scripts/run_eval.py --dataset 2wiki --limit 20            # vLLM smoke test
    python scripts/run_eval.py --dataset all                         # full vLLM run
    python scripts/run_eval.py --dataset wd_birthplace --effort high # local reasoning
    python scripts/run_eval.py --dataset wd_birthplace --backend openai \
        --reasoning-effort all                                       # gateway sweep
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from comptail import config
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

# Reasoning budgets exposed by gpt-5-nano (and the GPT-5 family) over the gateway.
# Distinct from the in-process `EFFORT_LEVELS` ladder (which is a token-budget lever
# for local thinking models); these are the OpenAI `reasoning_effort` values.
OPENAI_REASONING_EFFORTS = ["minimal", "low", "medium", "high"]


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


def _model_tag(model: str) -> str:
    """Filesystem-safe slug of a gateway model id (e.g. gpt-5-nano-2025-08-07)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-") or "model"


def out_path_for(dataset: str, backend: str, model: str, effort: str | None) -> Path:
    """Where results for one (dataset, backend, model, effort) run are written.

    The openai gateway sweeps budgets, so its outputs are keyed on model + effort
    subdirs; the in-process backends keep the flat `results_{dataset}.jsonl`.
    """
    if backend == "openai":
        return (
            DATA_DIR / "results" / _model_tag(model) / (effort or "default")
            / f"results_{dataset}.jsonl"
        )
    return DATA_DIR / f"results_{dataset}.jsonl"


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
    out_path: Path | None = None,
    meta: dict | None = None,
) -> None:
    items = load_items(DATA_DIR / f"items_{dataset}.jsonl")
    if limit is not None:
        items = items[:limit]
    # An explicit out_path (the openai sweep) wins; otherwise reasoning sweeps write
    # per-(model, effort) files so runs don't overwrite, and the legacy base path
    # keeps the flat results_{dataset}.jsonl name.
    if out_path is None:
        if effort is not None:
            out_path = DATA_DIR / f"results_{dataset}__{_slug(model)}__{effort}.jsonl"
        else:
            out_path = DATA_DIR / f"results_{dataset}.jsonl"
    # Cache raw <think> traces alongside the scored table (in-process reasoning runs
    # only — the greedy base path and the gateway emit one line, nothing to inspect).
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
    if meta is not None:
        sidecar = {**meta, "dataset": dataset, "n_items": len(results),
                   "timestamp": datetime.now(timezone.utc).isoformat()}
        (out_path.parent / "run_meta.json").write_text(
            json.dumps(sidecar, indent=2), encoding="utf-8"
        )
    print(f"[{dataset}] {_summary(results)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=[*DATASETS, *TEMPLATED, "all"], default="all")
    ap.add_argument("--backend", choices=["vllm", "transformers", "openai"], default="vllm")
    ap.add_argument(
        "--model",
        default=None,
        help="model id. in-process: HF id (defaults to base OLMo, or "
        f"{REASONING_MODEL_DEFAULT} with --effort). openai: gateway model id "
        "(defaults to config.GATEWAY_MODEL).",
    )
    ap.add_argument(
        "--effort",
        choices=list(EFFORT_LEVELS),
        default=None,
        help="in-process reasoning-effort level (enables chat/thinking mode)",
    )
    ap.add_argument(
        "--base-url", default=None, help="openai gateway base URL (else config.GATEWAY_BASE_URL)"
    )
    ap.add_argument(
        "--reasoning-effort",
        choices=[*OPENAI_REASONING_EFFORTS, "all"],
        default="all",
        help="openai only: gateway reasoning budget, or 'all' to sweep every budget",
    )
    ap.add_argument("--condition", choices=[c.value for c in Condition], default="direct")
    ap.add_argument("--limit", type=int, default=None, help="cap items per dataset")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument(
        "--save-traces",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="cache raw <think> traces to traces_*.jsonl (in-process reasoning runs "
        "only; on by default). Use --no-save-traces to skip.",
    )
    ap.add_argument(
        "--seed", type=int, default=None,
        help="decoding seed for the sampled chat/reasoning path (reproducibility)",
    )
    ap.add_argument(
        "--gpu-mem", type=float, default=0.90, help="vLLM gpu_memory_utilization (vllm only)"
    )
    args = ap.parse_args()

    condition = Condition(args.condition)
    datasets = DATASETS if args.dataset == "all" else [args.dataset]

    # --- gateway path: sweep the OpenAI reasoning budgets ---
    if args.backend == "openai":
        model = args.model or config.GATEWAY_MODEL or config.DEFAULT_MODEL
        base_url = args.base_url or config.GATEWAY_BASE_URL
        efforts = (
            OPENAI_REASONING_EFFORTS if args.reasoning_effort == "all"
            else [args.reasoning_effort]
        )
        host = urlparse(base_url).netloc if base_url else None
        for budget in efforts:
            print(f"== reasoning_effort={budget} ==")
            backend = load_backend(
                "openai",
                model=model,
                base_url=base_url,
                api_key=config.GATEWAY_API_KEY,
                reasoning_effort=budget,
                max_completion_tokens=config.GATEWAY_MAX_COMPLETION_TOKENS,
                concurrency=config.GATEWAY_CONCURRENCY,
            )
            for name in datasets:
                out_path = out_path_for(name, "openai", model, budget)
                meta = {"model": model, "reasoning_effort": budget, "gateway_host": host}
                # effort=None: gateway reasoning is hidden, so the visible content is
                # already the answer (base few-shot path, no <think> extraction). The
                # budget is captured in the output path + run_meta.json sidecar.
                run_one(
                    name, backend, condition, args.limit, args.max_new_tokens,
                    effort=None, model=model, out_path=out_path, meta=meta,
                )
        return

    # --- in-process path (vllm / transformers), optionally the local effort ladder ---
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
