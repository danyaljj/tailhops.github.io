"""Print the BrowseComp effort ladder for one dataset/model/condition, reading the frozen per-rung
result files.
"""

from __future__ import annotations

import argparse

from comptail.browsecomp import DATASETS
from comptail.browsecomp.io import load_results
from comptail.browsecomp.prompt import BROWSECOMP_EFFORT_LEVELS
from comptail.config import CLOSED_BOOK, OPEN_BOOK, out_path_for

REASONING_MODEL_DEFAULT = "Qwen/Qwen3.5-9B"
_HEADER = (
    f"{'effort':<8}{'n':>6}{'acc_match':>11}{'acc_judge':>11}"
    f"{'conf':>8}{'searched':>10}{'leaked':>9}"
)


def _row(effort: str, results: list) -> str:
    n = len(results)
    acc = sum(r.correct_match for r in results) / n
    judged = [r.correct_judge for r in results if r.correct_judge is not None]
    confs = [r.confidence for r in results if r.confidence is not None]
    searched = [r for r in results if r.n_searches]
    acc_judge = f"{sum(judged) / len(judged):.3f}" if judged else "-"
    conf = f"{sum(confs) / len(confs):.0f}%" if confs else "-"
    # The leakage rate is over episodes that actually searched, since the rest cannot leak.
    leaked = (
        f"{sum(r.gold_in_snippets for r in searched) / len(searched):.3f}" if searched else "-"
    )
    return f"{effort:<8}{n:>6}{acc:>11.3f}{acc_judge:>11}{conf:>8}{len(searched):>10}{leaked:>9}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=list(DATASETS), default="browsecomp_sample")
    ap.add_argument("--model", default=REASONING_MODEL_DEFAULT)
    ap.add_argument("--condition", choices=[CLOSED_BOOK, OPEN_BOOK], default=CLOSED_BOOK)
    args = ap.parse_args()

    print(f"\n{args.dataset}  {args.model}  {args.condition}")
    print(_HEADER)
    found = False
    for effort in BROWSECOMP_EFFORT_LEVELS:
        out_dir = out_path_for(
            args.dataset, "vllm", args.model, effort, condition=args.condition
        ).parent
        # The judged file carries both columns, so prefer it when the judge has run.
        path = next(
            (
                p
                for p in (
                    out_dir / f"judged_{args.dataset}.jsonl",
                    out_dir / f"results_{args.dataset}.jsonl",
                )
                if p.exists()
            ),
            None,
        )
        if path is None:
            continue
        results = load_results(path)
        if results:
            found = True
            print(_row(effort, results))
    if not found:
        raise SystemExit(f"no result files for {args.dataset} / {args.model} / {args.condition}")


if __name__ == "__main__":
    main()
