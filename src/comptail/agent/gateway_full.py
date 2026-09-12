"""Composed-question-only open-book runner: reruns just the composed question through the
agentic retrieval loop, skipping every single-hop control and prefix. `agent.gateway`'s
`run_search_eval` always builds one episode per `hops_for(item)` label (as many as `n_hops +
n_prefixes + 1`); this is a stripped variant for a model expensive enough that only the composed
question is worth asking (see CLAUDE.md's gateway rate-limit note — a gpt-5.6-sol sweep at full
per-hop cost is what triggered it).

Because only the composed question is ever asked, the written records carry no per-hop account:
`correct_hops`/`correct_prefixes` are empty and the trace has exactly one hop, labeled "full".
This is NOT `eval.io`'s `ItemResult`/`ItemTrace` shape (whose `__post_init__` requires at least one
hop) — read these files with plain JSON/pandas, not `load_results`/`trace_from_dict`.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from comptail import config
from comptail.agent.gateway import GatewaySearchBackend
from comptail.agent.loop import new_episode, run_episodes
from comptail.agent.protocol import SEARCH_SYSTEM
from comptail.agent.provider import load_provider
from comptail.agent.runner import preflight
from comptail.config import OPEN_BOOK
from comptail.data.paths import out_path_for
from comptail.eval.runner import (
    EFFORT_LEVELS,
    FULL_HOP,
    golds_for,
    hop_depth,
    load_split_items,
    question_for,
)
from comptail.eval.scoring import extract_final_answer, has_closed_trace, is_correct

logger = logging.getLogger(__name__)


def _open(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("w", encoding="utf-8")


def _search_to_dict(s) -> dict:
    return {
        "turn": s.turn, "query": s.query, "results": list(s.results),
        "gold_in_snippets": s.gold_in_snippets, "ok": s.ok,
    }


def run_composed_only(
    items, backend, provider, *, effort: str, model: str, max_turns: int | None = None,
    top_k: int, concurrency: int, out_path: str | Path | None, traces_path: str | Path | None,
) -> int:
    """Advance one episode per item — the composed question only — persisting each as it
    finishes. Returns the number of items scored.
    """
    level = EFFORT_LEVELS[effort]
    usable = [it for it in items if it.has_subquestions()]
    dropped = len(items) - len(usable)
    if dropped:
        logger.warning("skipping %d/%d items lacking sub-questions", dropped, len(items))

    episodes = [
        new_episode(
            question_for(item, FULL_HOP), golds_for(item, FULL_HOP), system=SEARCH_SYSTEM,
            instruction=level.instruction, thinking_token_budget=level.thinking_token_budget,
            max_turns=hop_depth(item, FULL_HOP) + 1,
        )
        for item in usable
    ]
    written = [False] * len(usable)
    out_fh = _open(out_path) if out_path is not None else None
    traces_fh = _open(traces_path) if traces_path is not None else None
    n_done = 0

    def flush_finished(_turn, _episodes) -> None:
        nonlocal n_done
        for i, item in enumerate(usable):
            e = episodes[i]
            if written[i] or not e.finished:
                continue
            written[i] = True
            n_done += 1
            golds = golds_for(item, FULL_HOP)
            extracted = extract_final_answer(e.answer_text)
            correct = is_correct(extracted, golds)
            if out_fh is not None:
                out_fh.write(json.dumps({
                    "item_id": item.item_id, "dataset": item.dataset, "condition": "retrieval",
                    "correct_full": correct, "correct_hops": [], "correct_prefixes": [],
                    "conf_full": None, "model": model, "effort": effort,
                }, ensure_ascii=False) + "\n")
                out_fh.flush()
            if traces_fh is not None:
                traces_fh.write(json.dumps({
                    "item_id": item.item_id, "dataset": item.dataset, "model": model,
                    "effort": effort,
                    "hops": [{
                        "which": FULL_HOP, "question": question_for(item, FULL_HOP),
                        "gold": golds[0] if golds else "", "text": e.text, "extracted": extracted,
                        "correct": correct, "n_gen_tokens": e.n_gen_tokens,
                        "n_thinking_tokens": e.n_thinking_tokens,
                        "trace_closed": has_closed_trace(e.answer_text), "n_turns": e.turns,
                        **(
                            {"searches": [_search_to_dict(s) for s in e.searches]}
                            if e.searches else {}
                        ),
                        **({"final_text": e.answer_text} if e.answer_text else {}),
                    }],
                }, ensure_ascii=False) + "\n")
                traces_fh.flush()
            # The transcript is the bulk of an episode, so drop it once it is on disk.
            e.messages = []
            e.transcript = []

    try:
        run_episodes(
            episodes, backend, provider, max_new_tokens=level.max_new_tokens, max_turns=max_turns,
            top_k=top_k, concurrency=concurrency, on_round=flush_finished,
        )
    finally:
        if out_fh is not None:
            out_fh.close()
        if traces_fh is not None:
            traces_fh.close()
    return n_done


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="python -m comptail.agent.gateway_full", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--split", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", required=True, choices=list(EFFORT_LEVELS))
    ap.add_argument("--base-url", default=None, help="gateway base URL (else config.GATEWAY_BASE_URL)")
    ap.add_argument(
        "--item-ids-file", default=None,
        help="restrict to this JSON list of item_ids (e.g. a design's sample file)",
    )
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--top-k", type=int, default=config.SEARCH_TOP_K)
    ap.add_argument(
        "--max-turns", type=int, default=None,
        help="override every item's search-turn budget uniformly "
        "(default: scaled to the item's own hop depth, plus one forced-answer round)",
    )
    ap.add_argument(
        "--concurrency", type=int, default=2, help="parallel gateway requests per round"
    )
    ap.add_argument(
        "--search-concurrency", type=int, default=2, help="parallel searches per round"
    )
    ap.add_argument("--provider", choices=["ddgs", "fake"], default="ddgs")
    ap.add_argument(
        "--preflight", action=argparse.BooleanOptionalAction, default=True,
        help="prove search works before the first request (on by default)",
    )
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    for noisy in ("ddgs", "primp", "httpx", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    provider = load_provider(args.provider)
    if args.preflight:
        preflight(provider)

    items = load_split_items(args.split)
    if args.item_ids_file is not None:
        item_ids = set(json.loads(Path(args.item_ids_file).read_text(encoding="utf-8")))
        items = [it for it in items if it.item_id in item_ids]

    base_url = args.base_url or config.GATEWAY_BASE_URL
    backend = GatewaySearchBackend(
        model=args.model, base_url=base_url, api_key=config.GATEWAY_API_KEY,
        # The repo's rung name IS the server-side value for this model (gpt-5.6-sol rejects
        # "minimal", see CLAUDE.md), so it is passed through rather than via GATEWAY_EFFORT_LADDER.
        reasoning_effort=args.effort,
        max_completion_tokens=EFFORT_LEVELS[args.effort].max_new_tokens,
        concurrency=args.concurrency,
    )
    out_path = out_path_for(
        args.split, "openai", args.model, args.effort, condition=OPEN_BOOK, root=args.out_root
    )
    traces_path = out_path.parent / f"traces_{args.split}.jsonl"
    print(f"[{args.split}] evaluating {len(items)} items (composed question only) -> {out_path}")
    print(f"[{args.split}] caching search transcripts -> {traces_path}")

    n_done = run_composed_only(
        items, backend, provider, effort=args.effort, model=args.model, max_turns=args.max_turns,
        top_k=args.top_k, concurrency=args.search_concurrency, out_path=out_path,
        traces_path=traces_path,
    )

    host = urlparse(base_url).netloc if base_url else None
    sidecar = {
        "model": args.model, "effort": args.effort, "condition": "retrieval", "backend": "openai",
        "gateway_host": host,
        # Load-bearing: this run asked ONLY the composed question, so it is not comparable to a
        # full agent/gateway.py sweep's per-hop account.
        "composed_only": True,
        "reasoning_effort": args.effort, "top_k": args.top_k, "max_turns": args.max_turns,
        "search_provider": provider.name, "search_live_calls": provider.n_live_calls,
        "search_cache_hits": provider.n_cache_hits,
        "api_failures": backend.failures,
        "dataset": args.split, "n_items": n_done,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (out_path.parent / "run_meta.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    failures = backend.failures
    print(
        f"[{args.split}] n={n_done}  search: {provider.n_live_calls} live / "
        f"{provider.n_cache_hits} cached" + (f"  api failures: {failures}" if failures else "")
    )


if __name__ == "__main__":
    main()
