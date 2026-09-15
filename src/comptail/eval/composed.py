"""Gateway evaluation of only each frozen item's composed question."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from comptail import config
from comptail.data.paths import out_path_for
from comptail.eval.model import load_backend
from comptail.eval.runner import (
    FULL_HOP, Condition, build_prompt, golds_for, is_correct, load_split_items,
)

WORKERS_BASE_URL = "https://gateway.engineering.jhu.edu/gateway/workers-ai/v1"


def run_split(split: str, backend, model: str, effort: str, root: Path) -> None:
    items = load_split_items(split)
    path = out_path_for(split, "openai", model, effort, root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    prompts = [build_prompt(item, FULL_HOP, Condition.DIRECT) for item in items]
    count = correct = 0
    # Re-running an interrupted split replaces its partial file. A completion marker is
    # written only after every request has succeeded and every score has been flushed.
    with path.open("w", encoding="utf-8") as results:
        for idx, gen in backend.generate_iter(prompts):
            item = items[idx]
            scored = is_correct(gen.text, golds_for(item, FULL_HOP))
            results.write(json.dumps({
                "item_id": item.item_id, "dataset": item.dataset,
                "condition": "closed-book", "question_scope": "composed_only",
                "correct_full": scored, "model": model, "effort": effort,
                "answer": gen.text,
            }, ensure_ascii=False) + "\n")
            results.flush()
            count += 1
            correct += scored
    assert count == len(items), f"{split}: got {count}/{len(items)} completions"
    (path.parent / "run_meta.json").write_text(json.dumps({
        "model": model, "backend": "workers-ai", "reasoning_effort": effort,
        "dataset": split, "n_items": count, "question_scope": "composed_only",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }, indent=2), encoding="utf-8")
    print(f"[{split}] {correct}/{count} composed questions correct", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", nargs="+", required=True)
    ap.add_argument("--model", default="@cf/qwen/qwen3.8-27b")
    ap.add_argument("--effort", choices=("none", "low", "medium", "xhigh"), required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    args = ap.parse_args()
    backend = load_backend(
        "workers-ai", model=args.model, base_url=WORKERS_BASE_URL,
        api_key=config.GATEWAY_API_KEY, reasoning_effort=args.effort,
        max_completion_tokens=config.GATEWAY_MAX_COMPLETION_TOKENS,
        concurrency=1,
    )
    for split in args.split:
        run_split(split, backend, args.model, args.effort, args.out_root)


if __name__ == "__main__":
    main()
