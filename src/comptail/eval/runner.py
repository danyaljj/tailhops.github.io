"""Run the 2-hop question and its two single-hop controls for each item, yielding `correct_2hop` /
`correct_a` / `correct_b`.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlparse

from comptail import config
from comptail.config import DATA_DIR, out_path_for
from comptail.data import BASE_DATASETS, DATASETS
from comptail.data.dataset import load_items
from comptail.data.schema import TwoHopItem
from comptail.eval.model import Generation, ModelBackend, load_backend
from comptail.eval.scoring import extract_final_answer, has_closed_trace, is_correct

logger = logging.getLogger(__name__)


class Condition(str, Enum):
    DIRECT = "direct"     # single-pass, no scaffolding — the core condition
    COT = "cot"           # chain-of-thought (H3)
    RETRIEVAL = "retrieval"  # retrieval-augmented (H3)


class EffortLevel(NamedTuple):
    """One rung of the reasoning-effort ladder for chat/thinking models."""

    enable_thinking: bool  # toggles the model's native thinking mode (Qwen <think>)
    max_new_tokens: int    # output cap = thinking budget + room for the visible answer
    instruction: str       # user-message suffix (held constant across thinking rungs)
    # The enforced effort lever: vLLM forces `</think>` at this many tokens
    # (-1 = unlimited, None = the thinking-off `none` rung).
    thinking_token_budget: int | None = None


# The reasoning-effort ladder (low->high) for every in-process thinking model: effort is
# a vLLM-ENFORCED thinking-token budget with the `instruction` held constant across rungs,
# so an accuracy move is attributable to spend alone rather than to a reworded prompt.
_ANSWER_TAIL = (
    " then end your reply with the final answer on its own line in the form "
    "'Answer: <answer>'."
)
_INSTRUCTION = " Think about it," + _ANSWER_TAIL
EFFORT_LEVELS: dict[str, EffortLevel] = {
    "none": EffortLevel(
        False, 64, " Reply with only the short final answer, nothing else.", None
    ),
    "low": EffortLevel(True, 512, _INSTRUCTION, 256),
    "medium": EffortLevel(True, 1280, _INSTRUCTION, 1024),
    "high": EffortLevel(True, 4352, _INSTRUCTION, 4096),
    "xhigh": EffortLevel(True, 8256, _INSTRUCTION, -1),
}


# System prompt for the chat/reasoning path; the per-level suffix lives in EffortLevel.instruction.
REASONING_SYSTEM = (
    "You are a helpful assistant. Answer each question with a short, factual answer."
)


@dataclass
class ItemResult:
    item_id: str
    dataset: str
    condition: str
    correct_2hop: bool
    correct_a: bool
    correct_b: bool
    # optional confidence signals from token logprobs for the calibration diagnostic
    conf_2hop: float | None = None
    # provenance for multi-model / multi-effort sweeps
    model: str = ""
    effort: str | None = None


@dataclass
class SearchCall:
    """One search the model issued during a hop, recorded for the leakage diagnostic."""

    turn: int
    query: str
    results: tuple[dict[str, str], ...] = ()  # title/snippet/link per hit
    # Did a gold surface form appear in the retrieved text — i.e. could the answer be read off?
    gold_in_snippets: bool = False
    ok: bool = True       # False when the emitted call could not be parsed


@dataclass
class HopTrace:
    """The full model output for one hop, kept for inspection (not scoring)."""

    which: str            # "2hop" | "a" | "b"
    question: str
    gold: str             # primary gold surface form (bridge for hop A, else answer)
    text: str             # raw generation, incl. the <think> trace
    extracted: str        # extract_final_answer(text) — what was scored
    correct: bool
    # The token account, summed over every turn so it means the same thing in both conditions.
    n_gen_tokens: int          # total generated, thinking trace included
    n_thinking_tokens: int     # of which inside the trace — what the effort budget charges for
    trace_closed: bool    # </think> seen -> finished thinking before the cap
    n_turns: int = 1      # generation rounds, >1 only in the agentic retrieval condition
    # Populated only by the agentic retrieval condition; empty for every single-pass run.
    searches: list[SearchCall] = field(default_factory=list)
    # The last turn alone, so a reader can score the answer without seeing the retrieved snippets.
    final_text: str = ""


@dataclass
class ItemTrace:
    item_id: str
    dataset: str
    model: str
    effort: str | None
    hops: list[HopTrace]


# Few-shot exemplars for the DIRECT condition, kept entity-disjoint from the eval sets
# so a base (non-instruction-tuned) model is framed by the Q/A pattern without answer leakage.
_SHOTS_2HOP: tuple[tuple[str, str], ...] = (
    ("Who directed the film in which Leonardo DiCaprio played Jack Dawson?", "James Cameron"),
    ("What is the capital of the country where the Eiffel Tower is located?", "Paris"),
    ("Who wrote the novel that the film Blade Runner is based on?", "Philip K. Dick"),
    ("In which city was the composer of the Ninth Symphony born?", "Bonn"),
)
_SHOTS_SINGLE: tuple[tuple[str, str], ...] = (
    ("director of Jurassic Park?", "Steven Spielberg"),
    ("capital of Italy?", "Rome"),
    ("author of Hamlet?", "William Shakespeare"),
    ("country of Mount Kilimanjaro?", "Tanzania"),
)

_HEADER = "Answer each question with a short, factual answer.\n\n"


def question_for(item: TwoHopItem, which: str) -> str:
    if which == "2hop":
        return item.question
    if which == "a":
        if item.sub_q_a is None:
            raise ValueError(f"item {item.item_id} has no sub_q_a")
        return item.sub_q_a
    if which == "b":
        if item.sub_q_b is None:
            raise ValueError(f"item {item.item_id} has no sub_q_b")
        return item.sub_q_b
    raise ValueError(f"which must be one of '2hop'/'a'/'b', got {which!r}")


def build_prompt(item: TwoHopItem, which: str, condition: Condition) -> str:
    """Construct the DIRECT few-shot prompt for hop `which` in ("2hop", "a", "b")."""
    if condition is not Condition.DIRECT:
        raise NotImplementedError(f"{condition.value} prompts not yet implemented (H3)")
    shots = _SHOTS_2HOP if which == "2hop" else _SHOTS_SINGLE
    question = question_for(item, which)
    lines = [_HEADER]
    for q, a in shots:
        lines.append(f"Question: {q}\nAnswer: {a}\n\n")
    lines.append(f"Question: {question}\nAnswer:")
    return "".join(lines)


def build_chat_prompt(item: TwoHopItem, which: str, effort: str) -> str:
    """User-message text for the chat/reasoning path; the backend supplies the system prompt and
    chat
    template.
    """
    question = question_for(item, which)
    return f"{question}{EFFORT_LEVELS[effort].instruction}"


def _mean_logprob(gen: Generation) -> float | None:
    lps = gen.token_logprobs
    return sum(lps) / len(lps) if lps else None


def evaluate_item(
    item: TwoHopItem,
    backend: ModelBackend,
    condition: Condition = Condition.DIRECT,
) -> ItemResult:
    """Evaluate one item across the 2-hop question and both single-hop controls."""
    gen_2hop = backend.generate(build_prompt(item, "2hop", condition))
    gen_a = backend.generate(build_prompt(item, "a", condition))
    gen_b = backend.generate(build_prompt(item, "b", condition))
    return score_item(item, condition, gen_2hop, gen_a, gen_b)


def score_item(
    item: TwoHopItem,
    condition: Condition,
    gen_2hop: Generation,
    gen_a: Generation,
    gen_b: Generation,
    *,
    reasoning: bool = False,
    model: str = "",
    effort: str | None = None,
) -> ItemResult:
    """Assemble one `ItemResult` from the three generations, extracting the final answer in
    `reasoning`
    mode.
    """
    pick = extract_final_answer if reasoning else (lambda t: t)
    return ItemResult(
        item_id=item.item_id,
        dataset=item.dataset,
        condition=condition.value,
        # 2-hop and hop B are scored against the answer; hop A against the bridge.
        correct_2hop=is_correct(pick(gen_2hop.text), item.answer.surface_forms()),
        correct_a=is_correct(pick(gen_a.text), item.bridge.surface_forms()),
        correct_b=is_correct(pick(gen_b.text), item.answer.surface_forms()),
        conf_2hop=_mean_logprob(gen_2hop),
        model=model,
        effort=effort,
    )


def item_trace(
    item: TwoHopItem,
    gen_2hop: Generation,
    gen_a: Generation,
    gen_b: Generation,
    *,
    reasoning: bool,
    model: str,
    effort: str | None,
) -> ItemTrace:
    """Bundle the three raw generations for one item into an `ItemTrace`."""
    pick = extract_final_answer if reasoning else (lambda t: t)
    specs = (
        ("2hop", gen_2hop, item.answer.surface_forms()),
        ("a", gen_a, item.bridge.surface_forms()),
        ("b", gen_b, item.answer.surface_forms()),
    )
    hops = [
        HopTrace(
            which=which,
            question=question_for(item, which),
            gold=golds[0] if golds else "",
            # Prefer the gateway's reasoning summary, else the raw generation.
            text=gen.reasoning_summary if gen.reasoning_summary is not None else gen.text,
            extracted=pick(gen.text),
            correct=is_correct(pick(gen.text), golds),
            # Both halves of the account, so a single-pass run is comparable to a search episode.
            n_gen_tokens=gen.n_generated,
            n_thinking_tokens=gen.n_thinking,
            # Did it finish reasoning within budget? A "length" finish mirrors an unclosed trace.
            trace_closed=(
                gen.finish_reason != "length"
                if gen.finish_reason is not None
                else has_closed_trace(gen.text)
            ),
        )
        for which, gen, golds in specs
    ]
    return ItemTrace(
        item_id=item.item_id, dataset=item.dataset, model=model, effort=effort, hops=hops
    )


def run_eval(
    items: Sequence[TwoHopItem],
    backend: ModelBackend,
    condition: Condition = Condition.DIRECT,
    *,
    effort: str | None = None,
    model: str = "",
    max_new_tokens: int = 32,
    out_path: str | Path | None = None,
    traces_path: str | Path | None = None,
) -> list[ItemResult]:
    """Evaluate a whole dataset in one batched pass, skipping items without both single-hop
    controls and optionally freezing results to `out_path` and raw generations to `traces_path`.
    """
    reasoning = effort is not None
    if reasoning:
        if effort not in EFFORT_LEVELS:
            raise ValueError(f"unknown effort {effort!r}; choose from {list(EFFORT_LEVELS)}")
        max_new_tokens = EFFORT_LEVELS[effort].max_new_tokens
        condition = Condition.DIRECT if effort == "none" else Condition.COT

    usable = [it for it in items if it.has_subquestions()]
    dropped = len(items) - len(usable)
    if dropped:
        logger.warning("skipping %d/%d items lacking sub-questions", dropped, len(items))

    prompts: list[str] = []
    for it in usable:
        for which in ("2hop", "a", "b"):
            prompts.append(
                build_chat_prompt(it, which, effort)  # type: ignore[arg-type]
                if reasoning
                else build_prompt(it, which, condition)
            )

    # API backends stream so a mid-run crash keeps every item already paid for; vLLM
    # falls back to the one-shot batch path.
    if hasattr(backend, "generate_iter"):
        return _run_streaming(
            backend, usable, prompts, condition,
            reasoning=reasoning, model=model, effort=effort,
            max_new_tokens=max_new_tokens, out_path=out_path, traces_path=traces_path,
        )

    gens = backend.generate_many(prompts, max_new_tokens=max_new_tokens)

    results = [
        score_item(
            it,
            condition,
            gens[3 * i],
            gens[3 * i + 1],
            gens[3 * i + 2],
            reasoning=reasoning,
            model=model,
            effort=effort,
        )
        for i, it in enumerate(usable)
    ]

    if out_path is not None:
        from comptail.eval.io import dump_results

        dump_results(results, out_path)

    if traces_path is not None:
        from comptail.eval.io import dump_traces

        traces = [
            item_trace(
                it, gens[3 * i], gens[3 * i + 1], gens[3 * i + 2],
                reasoning=reasoning, model=model, effort=effort,
            )
            for i, it in enumerate(usable)
        ]
        dump_traces(traces, traces_path)
    return results


def _run_streaming(
    backend,
    usable: list,
    prompts: list[str],
    condition: Condition,
    *,
    reasoning: bool,
    model: str,
    effort: str | None,
    max_new_tokens: int,
    out_path: str | Path | None,
    traces_path: str | Path | None,
) -> list[ItemResult]:
    """Consume `backend.generate_iter`, scoring + persisting each item as its three generations
    complete.
    """
    import json

    from tqdm import tqdm

    from comptail.eval.io import result_to_dict, trace_to_dict

    n_items = len(usable)
    gens: list = [None] * (3 * n_items)
    remaining = [3] * n_items                      # generations still pending per item
    results: list[ItemResult | None] = [None] * n_items

    def _open(p):
        p = Path(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p.open("w", encoding="utf-8")

    out_fh = _open(out_path) if out_path is not None else None
    traces_fh = _open(traces_path) if traces_path is not None else None
    try:
        for idx, gen in tqdm(
            backend.generate_iter(prompts, max_new_tokens=max_new_tokens),
            total=len(prompts), desc="gateway", unit="req",
        ):
            gens[idx] = gen
            i = idx // 3
            remaining[i] -= 1
            if remaining[i]:
                continue
            # All three hops for item i are in — score and flush it now.
            it = usable[i]
            g2, ga, gb = gens[3 * i], gens[3 * i + 1], gens[3 * i + 2]
            results[i] = score_item(
                it, condition, g2, ga, gb,
                reasoning=reasoning, model=model, effort=effort,
            )
            if out_fh is not None:
                out_fh.write(json.dumps(result_to_dict(results[i]), ensure_ascii=False) + "\n")
                out_fh.flush()
            if traces_fh is not None:
                trace = item_trace(
                    it, g2, ga, gb, reasoning=reasoning, model=model, effort=effort,
                )
                traces_fh.write(json.dumps(trace_to_dict(trace), ensure_ascii=False) + "\n")
                traces_fh.flush()
    finally:
        if out_fh is not None:
            out_fh.close()
        if traces_fh is not None:
            traces_fh.close()
    return [r for r in results if r is not None]


# --- CLI -----------------------------------------------------------------------
REASONING_MODEL_DEFAULT = "Qwen/Qwen3-8B"
# Every in-process thinking model reaches the rungs through the same `EFFORT_LEVELS` budget.
REASONING_MODEL_QWEN35 = "Qwen/Qwen3.5-9B"


# Server-side OpenAI `reasoning_effort` values, distinct from the in-process `EFFORT_LEVELS` ladder.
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
    traces_path: Path | None = None,
    meta: dict | None = None,
) -> None:
    items = load_items(DATA_DIR / f"items_{dataset}.jsonl")
    if limit is not None:
        items = items[:limit]
    # Callers pass the destination; fall back to the flat legacy path for the base greedy run.
    if out_path is None:
        out_path = DATA_DIR / f"results_{dataset}.jsonl"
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
    ap.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    ap.add_argument("--backend", choices=["vllm", "transformers", "openai"], default="vllm")
    ap.add_argument(
        "--model",
        default=None,
        help="model id. in-process: HF id (defaults to base OLMo, or "
        f"{REASONING_MODEL_DEFAULT} with --effort; any thinking model, e.g. "
        f"{REASONING_MODEL_QWEN35}, sweeps the same enforced thinking-token budgets). "
        "openai: gateway model id (defaults to config.GATEWAY_MODEL).",
    )
    ap.add_argument(
        "--effort",
        choices=list(EFFORT_LEVELS),
        default=None,
        help="in-process reasoning-effort level (enables chat/thinking mode). The "
        "lever is an enforced thinking-token budget (vLLM forces </think> at the "
        "rung's budget); higher rungs allow more thinking tokens.",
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
    datasets = list(BASE_DATASETS) if args.dataset == "all" else [args.dataset]
    # Declared here because the gateway and in-process branches below both assign them.
    traces_path: Path | None
    meta: dict | None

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
                traces_path = out_path.parent / f"traces_{name}.jsonl"
                meta = {"model": model, "reasoning_effort": budget, "gateway_host": host}
                # effort=None because the gateway's visible content is already the final answer.
                run_one(
                    name, backend, condition, args.limit, args.max_new_tokens,
                    effort=None, model=model, out_path=out_path,
                    traces_path=traces_path, meta=meta,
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
        # Chat/thinking mode, where the rung's enforced thinking-token budget is the effort lever.
        level = EFFORT_LEVELS[args.effort]
        backend_kwargs.update(
            chat=True, enable_thinking=level.enable_thinking, system=REASONING_SYSTEM,
            thinking_token_budget=level.thinking_token_budget, seed=args.seed,
        )

    backend = load_backend(args.backend, **backend_kwargs)
    for name in datasets:
        # Reasoning runs land in the results/{model}/{dataset}/{effort}/ tree; base runs stay flat.
        out_path = out_path_for(name, args.backend, model or "", args.effort)
        traces_path = None
        meta = None
        if reasoning:
            if args.save_traces:
                traces_path = out_path.parent / f"traces_{name}.jsonl"
            meta = {
                "model": model, "effort": args.effort,
                "backend": args.backend, "seed": args.seed,
                # How hard this rung pushed, recorded so a frozen run is self-describing.
                "effort_lever": (
                    "thinking_token_budget" if level.thinking_token_budget is not None
                    else "thinking_off"
                ),
                "thinking_token_budget": level.thinking_token_budget,
                "max_new_tokens": level.max_new_tokens,
            }
        run_one(
            name,
            backend,
            condition,
            args.limit,
            args.max_new_tokens,
            effort=args.effort,
            model=model or "",
            save_traces=args.save_traces,
            out_path=out_path,
            traces_path=traces_path,
            meta=meta,
        )


if __name__ == "__main__":
    main()
