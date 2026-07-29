"""Closed-book BrowseComp: one batched pass, one question per item, no hop stride."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from comptail.browsecomp import DATASETS
from comptail.browsecomp.io import dump_results, load_items
from comptail.browsecomp.prompt import BROWSECOMP_EFFORT_LEVELS, build_query
from comptail.browsecomp.schema import BrowseCompItem, BrowseCompResult
from comptail.browsecomp.scoring import score
from comptail.config import CLOSED_BOOK, DATA_DIR, out_path_for
from comptail.eval.io import dump_traces
from comptail.eval.model import Generation, ModelBackend, load_backend
from comptail.eval.runner import REASONING_SYSTEM, Condition, HopTrace, ItemTrace
from comptail.eval.scoring import has_closed_trace


def run_browsecomp_eval(
    items: Sequence[BrowseCompItem],
    backend: ModelBackend,
    *,
    effort: str,
    model: str = "",
    out_path: str | Path | None = None,
    traces_path: str | Path | None = None,
) -> list[BrowseCompResult]:
    """Evaluate every item in one batched pass and optionally freeze results and raw generations."""
    if effort not in BROWSECOMP_EFFORT_LEVELS:
        raise ValueError(
            f"unknown effort {effort!r}; choose from {list(BROWSECOMP_EFFORT_LEVELS)}"
        )
    level = BROWSECOMP_EFFORT_LEVELS[effort]
    prompts = [build_query(it.question) for it in items]
    gens = backend.generate_many(prompts, max_new_tokens=level.max_new_tokens)

    results = [
        _result(it, gen, model=model, effort=effort)
        for it, gen in zip(items, gens, strict=True)
    ]
    if out_path is not None:
        dump_results(results, out_path)
    if traces_path is not None:
        dump_traces(
            [
                _trace(it, gen, model=model, effort=effort)
                for it, gen in zip(items, gens, strict=True)
            ],
            traces_path,
        )
    return results


def _result(
    item: BrowseCompItem, gen: Generation, *, model: str, effort: str
) -> BrowseCompResult:
    correct, extracted = score(gen.text, item.answer)
    return BrowseCompResult(
        item_id=item.item_id,
        dataset=item.dataset,
        condition=Condition.DIRECT.value,
        correct_match=correct,
        extracted=extracted.answer,
        confidence=extracted.confidence,
        model=model,
        effort=effort,
    )


def _trace(item: BrowseCompItem, gen: Generation, *, model: str, effort: str) -> ItemTrace:
    """Bundle the one generation as a single-hop `ItemTrace`, labelled so inspect_traces works."""
    correct, extracted = score(gen.text, item.answer)
    hop = HopTrace(
        which="2hop",
        question=item.question,
        gold=item.answer,
        text=gen.reasoning_summary if gen.reasoning_summary is not None else gen.text,
        extracted=extracted.answer,
        correct=correct,
        n_gen_tokens=gen.n_generated,
        n_thinking_tokens=gen.n_thinking,
        trace_closed=(
            gen.finish_reason != "length"
            if gen.finish_reason is not None
            else has_closed_trace(gen.text)
        ),
        final_text=gen.text,
    )
    return ItemTrace(
        item_id=item.item_id, dataset=item.dataset, model=model, effort=effort, hops=[hop]
    )


# --- CLI ---------------------------------------------------------------------
REASONING_MODEL_DEFAULT = "Qwen/Qwen3.5-9B"


def summary(results) -> str:
    """One line per rung: n, both accuracy columns, mean stated confidence, leakage rate."""
    n = len(results)
    if not n:
        return "n=0"
    acc = sum(r.correct_match for r in results) / n
    confs = [r.confidence for r in results if r.confidence is not None]
    judged = [r.correct_judge for r in results if r.correct_judge is not None]
    parts = [f"n={n}", f"acc_match={acc:.3f}"]
    if judged:
        parts.append(f"acc_judge={sum(judged) / len(judged):.3f}")
    if confs:
        parts.append(f"mean_conf={sum(confs) / len(confs):.1f}%")
    leaked = [r for r in results if r.n_searches]
    if leaked:
        parts.append(f"leak={sum(r.gold_in_snippets for r in leaked) / len(leaked):.3f}")
    return "  ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=list(DATASETS), default="browsecomp_sample")
    ap.add_argument("--model", default=REASONING_MODEL_DEFAULT)
    ap.add_argument("--effort", choices=list(BROWSECOMP_EFFORT_LEVELS), default="low")
    ap.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    ap.add_argument("--limit", type=int, default=None, help="cap items (smoke test)")
    ap.add_argument("--seed", type=int, default=None, help="decoding seed (reproducibility)")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--save-traces", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    items = load_items(DATA_DIR / f"items_{args.dataset}.jsonl")
    if args.limit is not None:
        items = items[: args.limit]

    level = BROWSECOMP_EFFORT_LEVELS[args.effort]
    backend = load_backend(
        args.backend,
        model=args.model,
        chat=True,
        enable_thinking=level.enable_thinking,
        system=REASONING_SYSTEM,
        thinking_token_budget=level.thinking_token_budget,
        seed=args.seed,
        gpu_memory_utilization=args.gpu_mem,
    )

    out_path = out_path_for(
        args.dataset, args.backend, args.model, args.effort, condition=CLOSED_BOOK
    )
    traces_path = out_path.parent / f"traces_{args.dataset}.jsonl" if args.save_traces else None
    print(f"[{args.dataset}] evaluating {len(items)} items -> {out_path}")

    results = run_browsecomp_eval(
        items,
        backend,
        effort=args.effort,
        model=args.model,
        out_path=out_path,
        traces_path=traces_path,
    )

    sidecar = {
        "model": args.model,
        "effort": args.effort,
        "condition": "direct",
        "backend": args.backend,
        "seed": args.seed,
        "effort_lever": "thinking_token_budget",
        "thinking_token_budget": level.thinking_token_budget,
        "max_new_tokens": level.max_new_tokens,
        "prompt": "browsecomp_official_query_template",
        "dataset": args.dataset,
        "n_items": len(results),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (out_path.parent / "run_meta.json").write_text(
        json.dumps(sidecar, indent=2), encoding="utf-8"
    )
    print(f"[{args.dataset}] {summary(results)}")


if __name__ == "__main__":
    main()
