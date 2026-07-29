"""Open-book BrowseComp: one search episode per item, persisted the moment it finishes."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from comptail import config
from comptail.agent.budget import EpisodeBudget
from comptail.agent.loop import Episode, new_episode, run_episodes
from comptail.agent.protocol import SEARCH_SYSTEM
from comptail.agent.provider import SearchProvider, load_provider
from comptail.agent.runner import preflight
from comptail.browsecomp import DATASETS
from comptail.browsecomp.io import load_items, result_to_dict
from comptail.browsecomp.prompt import BROWSECOMP_EFFORT_LEVELS, BROWSECOMP_FORCED_ANSWER_NOTE
from comptail.browsecomp.runner import summary
from comptail.browsecomp.schema import BrowseCompItem, BrowseCompResult
from comptail.browsecomp.scoring import score
from comptail.config import DATA_DIR, OPEN_BOOK, SEARCH_MAX_TURNS, SEARCH_TOP_K, out_path_for
from comptail.eval.io import trace_to_dict
from comptail.eval.model import load_backend
from comptail.eval.runner import Condition, HopTrace, ItemTrace
from comptail.eval.scoring import has_closed_trace


def run_browsecomp_search_eval(
    items: Sequence[BrowseCompItem],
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
) -> list[BrowseCompResult]:
    """Evaluate BrowseComp in the agentic retrieval condition, every episode advancing in one
    batched loop.
    """
    if effort not in BROWSECOMP_EFFORT_LEVELS:
        raise ValueError(
            f"unknown effort {effort!r}; choose from {list(BROWSECOMP_EFFORT_LEVELS)}"
        )
    if not hasattr(backend, "chat_many"):
        raise TypeError(
            f"{type(backend).__name__} has no chat_many; the agentic condition needs the "
            "vllm backend, which is also the only one that enforces a thinking budget"
        )
    level = BROWSECOMP_EFFORT_LEVELS[effort]

    # One episode per item, so `episodes[i]` pairs with `items[i]` and there is no hop stride.
    episodes = [
        new_episode(
            item.question,
            (item.answer,),
            system=SEARCH_SYSTEM,
            instruction=level.instruction,
            thinking_token_budget=level.thinking_token_budget,
            max_new_tokens=level.max_new_tokens,
        )
        for item in items
    ]
    results: list[BrowseCompResult] = []
    written = [False] * len(items)
    out_fh = _open(out_path) if out_path is not None else None
    traces_fh = _open(traces_path) if traces_path is not None else None

    def flush_finished(_turn: int, _episodes: list[Episode]) -> None:
        """Score and persist every finished episode, so a run killed at the walltime keeps what it
        already paid for.
        """
        for i, item in enumerate(items):
            episode = episodes[i]
            if written[i] or not episode.finished:
                continue
            written[i] = True
            result = _result(item, episode, model=model, effort=effort)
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
                    hops=[_hop_trace(item, episode)],
                )
                traces_fh.write(json.dumps(trace_to_dict(trace), ensure_ascii=False) + "\n")
                traces_fh.flush()
            # The transcript is the bulk of an episode, so drop it once it is on disk.
            episode.messages = []
            episode.transcript = []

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
            forced_answer_note=BROWSECOMP_FORCED_ANSWER_NOTE,
        )
    finally:
        if out_fh is not None:
            out_fh.close()
        if traces_fh is not None:
            traces_fh.close()
    return results


def _result(
    item: BrowseCompItem, episode: Episode, *, model: str, effort: str
) -> BrowseCompResult:
    correct, extracted = score(episode.answer_text, item.answer)
    return BrowseCompResult(
        item_id=item.item_id,
        dataset=item.dataset,
        condition=Condition.RETRIEVAL.value,
        correct_match=correct,
        extracted=extracted.answer,
        confidence=extracted.confidence,
        # Every rescue claim has to be read against this (see CLAUDE.md).
        gold_in_snippets=any(s.gold_in_snippets for s in episode.searches),
        n_searches=len(episode.searches),
        model=model,
        effort=effort,
    )


def _hop_trace(item: BrowseCompItem, episode: Episode) -> HopTrace:
    """Keep the whole transcript for inspection while scoring the last turn only."""
    correct, extracted = score(episode.answer_text, item.answer)
    return HopTrace(
        which="2hop",
        question=item.question,
        gold=item.answer,
        text=episode.text,
        extracted=extracted.answer,
        correct=correct,
        n_gen_tokens=episode.n_gen_tokens,
        n_thinking_tokens=episode.n_thinking_tokens,
        trace_closed=has_closed_trace(episode.answer_text),
        n_turns=episode.turns,
        searches=episode.searches,
        final_text=episode.answer_text,
    )


def _open(path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("w", encoding="utf-8")


# --- CLI ---------------------------------------------------------------------
REASONING_MODEL_DEFAULT = "Qwen/Qwen3.5-9B"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=list(DATASETS), default="browsecomp_sample")
    ap.add_argument("--model", default=REASONING_MODEL_DEFAULT)
    ap.add_argument("--effort", choices=list(BROWSECOMP_EFFORT_LEVELS), default="low")
    ap.add_argument("--limit", type=int, default=None, help="cap items (smoke test)")
    ap.add_argument("--top-k", type=int, default=config.SEARCH_TOP_K)
    ap.add_argument("--max-turns", type=int, default=config.SEARCH_MAX_TURNS)
    ap.add_argument(
        "--search-concurrency", type=int, default=8, help="parallel searches per round"
    )
    ap.add_argument("--provider", choices=["ddgs", "fake"], default="ddgs")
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

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    # `ddgs` and `primp` log every blocked engine at INFO, burying the per-round reports.
    for noisy in ("ddgs", "primp", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    provider = load_provider(args.provider)
    if args.preflight or args.preflight_only:
        preflight(provider)
    if args.preflight_only:
        return

    items = load_items(DATA_DIR / f"items_{args.dataset}.jsonl")
    if args.limit is not None:
        items = items[: args.limit]

    level = BROWSECOMP_EFFORT_LEVELS[args.effort]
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

    results = run_browsecomp_search_eval(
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
        "episode_thinking_cap": EpisodeBudget.for_level(
            level.thinking_token_budget, level.max_new_tokens
        ).total,
        "max_new_tokens": level.max_new_tokens,
        "max_turns": args.max_turns,
        "top_k": args.top_k,
        "prompt": "browsecomp_official_query_template",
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
        f"[{args.dataset}] {summary(results)}  "
        f"search: {provider.n_live_calls} live / {provider.n_cache_hits} cached"
    )


if __name__ == "__main__":
    main()
