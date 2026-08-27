"""Pre-sweep smoke check that the enforced thinking budget actually binds — since vLLM ignores it
silently — by running the same prompts budgeted and unbudgeted and exiting nonzero unless the
budget both stops traces (ENFORCED) and had traces to stop (NON-VACUOUS).
"""

from __future__ import annotations

import argparse
import statistics
import sys

from comptail.data.dataset import load_items
from comptail.data.naming import DEFAULT_DATASET
from comptail.data.paths import items_path
from comptail.eval.model import VLLMBackend
from comptail.eval.runner import (
    EFFORT_LEVELS,
    FULL_HOP,
    REASONING_SYSTEM,
    build_chat_prompt,
)
from comptail.eval.scoring import count_thinking_tokens

# The instruction is constant across the thinking rungs, so which rung names it here
# doesn't affect what gets measured.
_PROMPT_RUNG = "medium"

# Slack for the forced `</think>`'s own tokens landing just past the budget, not for an overrun.
_CLOSER_SLACK = 8

# Unbudgeted control: -1 is vLLM's "unlimited" and keeps the same request path a real rung uses.
_UNLIMITED = -1


def _run(backend: VLLMBackend, prompts: list[str], max_new_tokens: int) -> list[int]:
    """Thinking-token counts for one pass, reporting how many traces closed (an unclosed one's count
    is
    a floor).
    """
    gens = backend.generate_many(prompts, max_new_tokens=max_new_tokens)
    counts, closed = [], 0
    for gen in gens:
        n, did_close = count_thinking_tokens(gen.tokens)
        counts.append(n)
        closed += did_close
    print(f"    closed within cap: {closed}/{len(gens)}")
    return counts


def _describe(label: str, counts: list[int]) -> None:
    print(
        f"    {label}: median {statistics.median(counts):.0f}  "
        f"max {max(counts)}  min {min(counts)}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="an in-process thinking model (e.g. Qwen3-8B)")
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument(
        "--budget", type=int, default=EFFORT_LEVELS["low"].thinking_token_budget,
        help="thinking budget to test (default: the 'low' rung — the tightest, so "
             "the fastest to run and the most likely to bind)",
    )
    ap.add_argument("--n", type=int, default=8, help="items to probe")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    args = ap.parse_args()

    items = load_items(items_path(args.dataset))[: args.n]
    if not items:
        sys.exit(f"no items in {args.dataset}")
    prompts = [build_chat_prompt(it, FULL_HOP, _PROMPT_RUNG) for it in items]

    # One engine with the budget mutated between passes, so it is the only difference.
    cap = EFFORT_LEVELS["xhigh"].max_new_tokens
    backend = VLLMBackend(
        model=args.model, chat=True, enable_thinking=True, system=REASONING_SYSTEM,
        thinking_token_budget=args.budget, seed=args.seed,
        gpu_memory_utilization=args.gpu_mem,
    )

    print(f"\n>>> budgeted pass (thinking_token_budget={args.budget})")
    budgeted = _run(backend, prompts, cap)
    _describe("thinking tokens", budgeted)

    backend.thinking_token_budget = _UNLIMITED
    print(f"\n>>> control pass (unbudgeted, cap={cap})")
    control = _run(backend, prompts, cap)
    _describe("thinking tokens", control)

    ceiling = args.budget + _CLOSER_SLACK
    overran = [n for n in budgeted if n > ceiling]
    over_in_control = [n for n in control if n > args.budget]

    print(f"\n{'=' * 60}")
    enforced = not overran
    print(
        f"ENFORCED    : {'PASS' if enforced else 'FAIL'} — "
        f"{len(overran)}/{len(budgeted)} budgeted traces ran past {ceiling} tokens"
    )
    # Median, i.e. the *typical* trace would have overrun; a couple of long ones is chance.
    non_vacuous = len(over_in_control) > len(control) / 2
    print(
        f"NON-VACUOUS : {'PASS' if non_vacuous else 'FAIL'} — "
        f"{len(over_in_control)}/{len(control)} unbudgeted traces ran past "
        f"{args.budget} tokens"
    )
    print("=" * 60)

    if not enforced:
        print(
            "\nThe budget is NOT binding: traces overran a budget the engine "
            "accepted. Either vLLM ignored `thinking_token_budget` (renamed "
            "upstream? reasoning parser missing?) or it isn't reaching SamplingParams. "
            "A sweep run now would be unbudgeted at every rung — do not trust its "
            "effort axis."
        )
    if not non_vacuous:
        print(
            f"\nThe check proves nothing at this budget: unbudgeted traces mostly "
            f"stay under {args.budget} tokens on these prompts, so the budgeted pass "
            "would look identical whether or not the budget bound. Re-run with a "
            "smaller --budget (or prompts that provoke longer reasoning) before "
            "reading the ENFORCED result."
        )
    if enforced and non_vacuous:
        print(
            f"\nThe budget binds: unbudgeted traces run past {args.budget} tokens, "
            "and the budget stops them. The ladder's rungs are enforced."
        )
    sys.exit(0 if enforced and non_vacuous else 1)


if __name__ == "__main__":
    main()
