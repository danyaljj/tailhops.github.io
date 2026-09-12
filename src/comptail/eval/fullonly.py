"""Score ONLY the composed question — no single-hop or prefix controls — for a fixed item sample,
reusable across models via `--model`/`--backend`. Built for `analysis/tailsample.py`'s design, but
takes any split(s) and any `--item-ids-file`.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from comptail.config import CLOSED_BOOK
from comptail.data.paths import results_dir
from comptail.eval.model import Generation, ModelBackend, load_backend
from comptail.eval.runner import (
    EFFORT_LEVELS,
    FULL_HOP,
    REASONING_MODEL_DEFAULT,
    REASONING_SYSTEM,
    AnyItem,
    Condition,
    build_chat_prompt,
    build_prompt,
    golds_for,
    load_split_items,
    n_hops_of,
)
from comptail.eval.scoring import extract_final_answer, has_closed_trace, is_correct

logger = logging.getLogger(__name__)


@dataclass
class FullOnlyResult:
    item_id: str
    dataset: str
    n_hops: int
    correct_full: bool
    conf_full: float | None = None
    n_gen_tokens: int = 0
    n_thinking_tokens: int = 0
    trace_closed: bool = True
    model: str = ""
    effort: str | None = None


def result_to_dict(r: FullOnlyResult) -> dict:
    return {
        "item_id": r.item_id, "dataset": r.dataset, "n_hops": r.n_hops,
        "correct_full": r.correct_full, "conf_full": r.conf_full,
        "n_gen_tokens": r.n_gen_tokens, "n_thinking_tokens": r.n_thinking_tokens,
        "trace_closed": r.trace_closed, "model": r.model, "effort": r.effort,
    }


def dump_full_results(results: list[FullOnlyResult], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(result_to_dict(r), ensure_ascii=False) + "\n")
    return path


def load_full_results(path: str | Path) -> list[FullOnlyResult]:
    results = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                results.append(FullOnlyResult(**json.loads(line)))
    return results


def _mean_logprob(gen: Generation) -> float | None:
    lps = gen.token_logprobs
    return sum(lps) / len(lps) if lps else None


def score_full(
    item: AnyItem, gen: Generation, *, reasoning: bool, model: str, effort: str | None
) -> FullOnlyResult:
    """Score one item's composed-question generation against `golds_for(item, FULL_HOP)`."""
    pick = extract_final_answer if reasoning else (lambda t: t)
    text = pick(gen.text)
    return FullOnlyResult(
        item_id=item.item_id, dataset=item.dataset, n_hops=n_hops_of(item),
        correct_full=is_correct(text, golds_for(item, FULL_HOP)),
        conf_full=_mean_logprob(gen),
        n_gen_tokens=gen.n_generated, n_thinking_tokens=gen.n_thinking,
        trace_closed=(
            gen.finish_reason != "length"
            if gen.finish_reason is not None
            else has_closed_trace(gen.text)
        ),
        model=model, effort=effort,
    )


def run_full_only(
    items: list[AnyItem],
    backend: ModelBackend,
    condition: Condition = Condition.DIRECT,
    *,
    effort: str | None = None,
    model: str = "",
    max_new_tokens: int = 32,
    out_path: str | Path | None = None,
) -> list[FullOnlyResult]:
    """Generate and score only `FULL_HOP` for every item — one generation per item, not one per
    hop plus prefixes.
    """
    reasoning = effort is not None
    if reasoning:
        if effort not in EFFORT_LEVELS:
            raise ValueError(f"unknown effort {effort!r}; choose from {list(EFFORT_LEVELS)}")
        max_new_tokens = EFFORT_LEVELS[effort].max_new_tokens
        condition = Condition.DIRECT if effort == "none" else Condition.COT

    prompts = [
        build_chat_prompt(it, FULL_HOP, effort) if reasoning  # type: ignore[arg-type]
        else build_prompt(it, FULL_HOP, condition)
        for it in items
    ]

    if hasattr(backend, "generate_iter"):
        return _run_streaming(
            backend, items, prompts,
            reasoning=reasoning, model=model, effort=effort,
            max_new_tokens=max_new_tokens, out_path=out_path,
        )

    gens = backend.generate_many(prompts, max_new_tokens=max_new_tokens)
    results = [
        score_full(it, gen, reasoning=reasoning, model=model, effort=effort)
        for it, gen in zip(items, gens, strict=True)
    ]
    if out_path is not None:
        dump_full_results(results, out_path)
    return results


def _run_streaming(
    backend,
    items: list[AnyItem],
    prompts: list[str],
    *,
    reasoning: bool,
    model: str,
    effort: str | None,
    max_new_tokens: int,
    out_path: str | Path | None,
) -> list[FullOnlyResult]:
    """Consume `backend.generate_iter`, scoring + persisting each item as its one generation
    completes.
    """
    results: list[FullOnlyResult | None] = [None] * len(items)
    out_fh = None
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_fh = out_path.open("w", encoding="utf-8")
    try:
        for idx, gen in backend.generate_iter(prompts, max_new_tokens=max_new_tokens):
            r = score_full(items[idx], gen, reasoning=reasoning, model=model, effort=effort)
            results[idx] = r
            if out_fh is not None:
                out_fh.write(json.dumps(result_to_dict(r), ensure_ascii=False) + "\n")
                out_fh.flush()
    finally:
        if out_fh is not None:
            out_fh.close()
    return [r for r in results if r is not None]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", nargs="+", required=True, help="one or more splits, one model load")
    ap.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    ap.add_argument(
        "--model", default=None,
        help=f"HF model id; defaults to {REASONING_MODEL_DEFAULT} with --effort set",
    )
    ap.add_argument("--effort", choices=list(EFFORT_LEVELS), default=None)
    ap.add_argument("--condition", choices=[c.value for c in Condition], default="direct")
    ap.add_argument("--limit", type=int, default=None, help="cap items per split")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--seed", type=int, default=None, help="vLLM decoding seed")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument(
        "--item-ids-file", default=None,
        help="json list of item_ids to restrict every named split to",
    )
    args = ap.parse_args()

    item_ids = None
    if args.item_ids_file is not None:
        item_ids = set(json.loads(Path(args.item_ids_file).read_text(encoding="utf-8")))

    condition = Condition(args.condition)
    reasoning = args.effort is not None
    model = args.model or (REASONING_MODEL_DEFAULT if reasoning else None)

    backend_kwargs: dict = {}
    if args.backend == "vllm":
        backend_kwargs["gpu_memory_utilization"] = args.gpu_mem
    if model is not None:
        backend_kwargs["model"] = model
    if reasoning:
        level = EFFORT_LEVELS[args.effort]
        backend_kwargs.update(
            chat=True, enable_thinking=level.enable_thinking, system=REASONING_SYSTEM,
            thinking_token_budget=level.thinking_token_budget, seed=args.seed,
        )
    backend = load_backend(args.backend, **backend_kwargs)

    for name in args.split:
        items = load_split_items(name)
        if item_ids is not None:
            items = [it for it in items if it.item_id in item_ids]
        if args.limit is not None:
            items = items[: args.limit]
        # The results tree's "condition" is closed-book/open-book (no-retrieval vs retrieval),
        # a different axis than the DIRECT/COT prompt `condition` argument — this tool never runs
        # the retrieval loop, so it always files under closed-book, exactly like eval/runner.py.
        run = results_dir(name, model or "", args.effort, condition=CLOSED_BOOK)
        out_path = run / f"results_full_{name}.jsonl"
        print(f"[{name}] evaluating {len(items)} items (composed question only) -> {out_path}")
        max_new = EFFORT_LEVELS[args.effort].max_new_tokens if reasoning else args.max_new_tokens
        results = run_full_only(
            items, backend, condition,
            effort=args.effort, model=model or "", max_new_tokens=max_new, out_path=out_path,
        )
        n = len(results)
        acc = sum(r.correct_full for r in results) / n if n else float("nan")
        print(f"[{name}] n={n} acc_full={acc:.3f}")
        meta = {
            "model": model, "effort": args.effort, "backend": args.backend,
            "condition": condition.value, "seed": args.seed, "n_items": n, "full_only": True,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        (run / "run_meta_full.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
