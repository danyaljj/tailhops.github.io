"""Eval entry point for the agentic retrieval condition, mirroring `eval.runner.run_eval`'s contract
so `analysis/` joins on `item_id` unchanged.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from comptail import config
from comptail.agent.budget import EpisodeBudget
from comptail.agent.loop import Episode, new_episode, run_episodes
from comptail.agent.protocol import SEARCH_SYSTEM
from comptail.agent.provider import SearchProvider, load_provider
from comptail.config import DATA_DIR, OPEN_BOOK, SEARCH_MAX_TURNS, SEARCH_TOP_K, out_path_for
from comptail.data import DATASETS
from comptail.data.dataset import load_items
from comptail.data.schema import TwoHopItem
from comptail.eval.io import result_to_dict, trace_to_dict
from comptail.eval.model import Generation, load_backend
from comptail.eval.runner import (
    EFFORT_LEVELS,
    Condition,
    HopTrace,
    ItemResult,
    ItemTrace,
    _summary,
    question_for,
    score_item,
)
from comptail.eval.scoring import extract_final_answer, has_closed_trace, is_correct

logger = logging.getLogger(__name__)

_HOPS = ("2hop", "a", "b")


def _golds(item: TwoHopItem, which: str) -> tuple[str, ...]:
    """Hop A is scored against the bridge; the 2-hop question and hop B against the answer."""
    return item.bridge.surface_forms() if which == "a" else item.answer.surface_forms()


def _hop_trace(item: TwoHopItem, which: str, episode: Episode) -> HopTrace:
    """Build the trace for one hop, keeping the whole transcript but scoring the last turn only."""
    golds = _golds(item, which)
    extracted = extract_final_answer(episode.answer_text)
    return HopTrace(
        which=which,
        question=question_for(item, which),
        gold=golds[0] if golds else "",
        text=episode.text,
        extracted=extracted,
        correct=is_correct(extracted, golds),
        # Summed over the episode's turns, so it is the same quantity a single-pass run records.
        n_gen_tokens=episode.n_gen_tokens,
        n_thinking_tokens=episode.n_thinking_tokens,
        trace_closed=has_closed_trace(episode.answer_text),
        n_turns=episode.turns,
        searches=episode.searches,
        final_text=episode.answer_text,
    )


def run_search_eval(
    items: Sequence[TwoHopItem],
    backend,
    provider: SearchProvider,
    *,
    effort: str,
    model: str = "",
    max_turns: int = SEARCH_MAX_TURNS,
    top_k: int = SEARCH_TOP_K,
    concurrency: int = 8,
    out_path: str | Path | None = None,
    traces_path: str | Path | None = None,
) -> list[ItemResult]:
    """Evaluate a dataset in the agentic retrieval condition, all items and hops advancing in one
    batched loop.
    """
    if effort not in EFFORT_LEVELS:
        raise ValueError(f"unknown effort {effort!r}; choose from {list(EFFORT_LEVELS)}")
    if not hasattr(backend, "chat_many"):
        raise TypeError(
            f"{type(backend).__name__} has no chat_many; the agentic condition needs the "
            "vllm backend, which is also the only one that enforces a thinking budget"
        )
    level = EFFORT_LEVELS[effort]

    usable = [it for it in items if it.has_subquestions()]
    dropped = len(items) - len(usable)
    if dropped:
        logger.warning("skipping %d/%d items lacking sub-questions", dropped, len(items))

    # One episode per (item, hop); they all advance together so each round is a single vLLM call.
    episodes = [
        new_episode(
            question_for(item, which),
            _golds(item, which),
            system=SEARCH_SYSTEM,
            instruction=level.instruction,
            thinking_token_budget=level.thinking_token_budget,
            max_new_tokens=level.max_new_tokens,
        )
        for item in usable
        for which in _HOPS
    ]
    results: list[ItemResult] = []
    written = [False] * len(usable)
    out_fh = _open(out_path) if out_path is not None else None
    traces_fh = _open(traces_path) if traces_path is not None else None

    def flush_finished(_turn: int, _episodes: list[Episode]) -> None:
        """Score and persist every item whose three hops are done, so a run killed at the walltime
        keeps everything it already paid for.
        """
        for i, item in enumerate(usable):
            hops = episodes[3 * i : 3 * i + 3]
            if written[i] or not all(e.finished for e in hops):
                continue
            written[i] = True
            gens = [Generation(text=e.answer_text) for e in hops]
            result = score_item(
                item, Condition.RETRIEVAL, *gens, reasoning=True, model=model, effort=effort
            )
            results.append(result)
            if out_fh is not None:
                out_fh.write(json.dumps(result_to_dict(result), ensure_ascii=False) + "\n")
                out_fh.flush()
            if traces_fh is not None:
                trace = ItemTrace(
                    item_id=item.item_id,
                    dataset=item.dataset,
                    model=model,
                    effort=effort,
                    hops=[
                        _hop_trace(item, which, e)
                        for which, e in zip(_HOPS, hops, strict=True)
                    ],
                )
                traces_fh.write(json.dumps(trace_to_dict(trace), ensure_ascii=False) + "\n")
                traces_fh.flush()
            # The transcript is the bulk of an episode, so drop it once it is on disk.
            for e in hops:
                e.messages = []
                e.transcript = []

    try:
        run_episodes(
            episodes,
            backend,
            provider,
            max_new_tokens=level.max_new_tokens,
            max_turns=max_turns,
            top_k=top_k,
            concurrency=concurrency,
            on_round=flush_finished,
        )
    finally:
        if out_fh is not None:
            out_fh.close()
        if traces_fh is not None:
            traces_fh.close()
    return results


def _open(path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("w", encoding="utf-8")


# --- CLI -----------------------------------------------------------------------
REASONING_MODEL_DEFAULT = "Qwen/Qwen3.5-9B"

# Query whose results are stable and obviously non-empty, used only to prove search works.
_PREFLIGHT_QUERY = "Ada Lovelace"


def preflight(provider) -> None:
    """Fail before the model loads if search is unreachable, since the loop treats a dead provider
    as an empty result set and would otherwise finish a retrieval run that never retrieved.
    """
    try:
        # Cache-bypassing on purpose: a cached hit would pass on an air-gapped node.
        results = provider.live_probe(_PREFLIGHT_QUERY, top_k=3)
    except Exception as exc:  # noqa: BLE001 — any failure here is fatal, whatever its type
        sys.exit(
            f"preflight search failed ({type(exc).__name__}: {exc}).\n"
            "The agentic condition needs outbound HTTPS; compute nodes often lack it. "
            "Check connectivity (or set HTTPS_PROXY) before queueing a GPU job."
        )
    if not results:
        sys.exit(
            "preflight search returned no results, so every hop would see an empty "
            "<tool_response> and the run would silently measure no retrieval at all."
        )
    print(f"[preflight] search ok ({len(results)} results for {_PREFLIGHT_QUERY!r})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=DATASETS, default="wd_birthplace")
    ap.add_argument("--model", default=REASONING_MODEL_DEFAULT)
    # Not required, so `--preflight-only` needs no unrelated arguments.
    ap.add_argument("--effort", choices=list(EFFORT_LEVELS), default="low")
    ap.add_argument("--limit", type=int, default=None, help="cap items (smoke test)")
    ap.add_argument("--top-k", type=int, default=config.SEARCH_TOP_K)
    ap.add_argument("--max-turns", type=int, default=config.SEARCH_MAX_TURNS)
    ap.add_argument(
        "--search-concurrency", type=int, default=8, help="parallel searches per round"
    )
    ap.add_argument("--seed", type=int, default=None, help="decoding seed (reproducibility)")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument(
        "--preflight",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="prove search works before loading the model (on by default)",
    )
    ap.add_argument(
        "--preflight-only",
        action="store_true",
        help="run just the preflight search and exit, loading no model and no dataset",
    )
    args = ap.parse_args()

    # The loop reports per-round progress at INFO, and the search phase has no progress bar
    # of its own, so this is the only visibility into a long run.
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    # `ddgs` logs every blocked engine and `primp` every HTTP response at INFO, which buries the
    # round reports under thousands of lines of routine 429/403 fall-through.
    for noisy in ("ddgs", "primp", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # Built and checked first: a dead provider makes the whole run meaningless, and the
    # model load costs minutes of GPU time.
    provider = load_provider()
    if args.preflight or args.preflight_only:
        preflight(provider)
    if args.preflight_only:
        return

    items = load_items(DATA_DIR / f"items_{args.dataset}.jsonl")
    if args.limit is not None:
        items = items[: args.limit]

    level = EFFORT_LEVELS[args.effort]
    # Only the vllm backend enforces a thinking budget, so the agentic condition is vllm-only.
    backend = load_backend(
        "vllm",
        model=args.model,
        chat=True,
        enable_thinking=level.enable_thinking,
        system=SEARCH_SYSTEM,
        thinking_token_budget=level.thinking_token_budget,
        seed=args.seed,
        gpu_memory_utilization=args.gpu_mem,
    )

    out_path = out_path_for(args.dataset, "vllm", args.model, args.effort, condition=OPEN_BOOK)
    traces_path = out_path.parent / f"traces_{args.dataset}.jsonl"
    print(f"[{args.dataset}] evaluating {len(items)} items -> {out_path}")
    print(f"[{args.dataset}] caching search transcripts -> {traces_path}")

    results = run_search_eval(
        items,
        backend,
        provider,
        effort=args.effort,
        model=args.model,
        max_turns=args.max_turns,
        top_k=args.top_k,
        concurrency=args.search_concurrency,
        out_path=out_path,
        traces_path=traces_path,
    )

    sidecar = {
        "model": args.model,
        "effort": args.effort,
        "condition": "retrieval",
        "backend": "vllm",
        "seed": args.seed,
        # The budget is a per-item total here, not a per-turn allowance (see CLAUDE.md).
        "effort_lever": "episode_thinking_token_budget",
        "thinking_token_budget": level.thinking_token_budget,
        # What `-1` resolves to for the episode account, since the rung's raw value does not say.
        "episode_thinking_cap": EpisodeBudget.for_level(
            level.thinking_token_budget, level.max_new_tokens
        ).total,
        "max_new_tokens": level.max_new_tokens,
        "max_turns": args.max_turns,
        "top_k": args.top_k,
        "search_provider": provider.name,
        "search_live_calls": provider.n_live_calls,
        "search_cache_hits": provider.n_cache_hits,
        "dataset": args.dataset,
        "n_items": len(results),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (out_path.parent / "run_meta.json").write_text(
        json.dumps(sidecar, indent=2), encoding="utf-8"
    )
    print(
        f"[{args.dataset}] {_summary(results)}  "
        f"search: {provider.n_live_calls} live / {provider.n_cache_hits} cached"
    )


if __name__ == "__main__":
    main()
