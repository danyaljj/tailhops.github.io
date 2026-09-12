"""The open-book condition for OpenAI-gateway models: a `chat_many` adapter over the Responses API
plus the CLI that drives the same `run_search_eval` the vLLM condition uses.
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

from comptail import config
from comptail.agent.budget import EpisodeBudget
from comptail.agent.protocol import SEARCH_SYSTEM
from comptail.agent.provider import load_provider
from comptail.agent.runner import preflight, run_search_eval
from comptail.config import OPEN_BOOK
from comptail.data import SPLITS
from comptail.data.naming import DEFAULT_SPLIT
from comptail.data.paths import items_path, out_path_for
from comptail.data.split import load_items
from comptail.eval.model import Generation, OpenAIChatBackend
from comptail.eval.runner import EFFORT_LEVELS, _summary

logger = logging.getLogger(__name__)

# Room a turn needs above its remaining thinking account, since reasoning is spent out of the same
# cap and a turn truncated inside its trace returns no visible text at all (see CLAUDE.md).
ANSWER_TOKENS = 256

# The repo's rungs mapped onto the model's own server-side efforts, `xhigh` collapsing onto `high`
# because there is no fifth server-side rung (see CLAUDE.md).
GATEWAY_EFFORT_LADDER: dict[str, str] = {
    "none": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "high",
}

# The rung whose server-side effort another rung shares, so a sweep is not read as an effort
# contrast there.
COLLAPSED_RUNGS = ("xhigh",)

# Distinct failure shapes logged in full before the rest are only counted.
_MAX_LOGGED_FAILURES = 3

# Placeholder for an unfilled slot in an order-preserving buffer; never mutated.
_EMPTY_GEN = Generation(text="")


class GatewaySearchBackend(OpenAIChatBackend):
    """The gateway backend with the `chat_many` the episode loop needs, one stateless Responses call
    per conversation per round.
    """

    def __init__(self, *args, answer_tokens: int = ANSWER_TOKENS, **kwargs) -> None:
        # A turn is a whole tool call or a whole answer, so the parent's first-line truncation
        # would cut it in half.
        kwargs["first_line_only"] = False
        super().__init__(*args, **kwargs)
        # The room a turn gets above its remaining account, since reasoning is spent out of it too.
        self.answer_tokens = answer_tokens
        self._failures: dict[str, int] = {}
        self._failures_lock = threading.Lock()

    def turn_cap(self, thinking_budget: int | None, max_new_tokens: int) -> int:
        """The turn's `max_output_tokens`: what the episode account has left plus room to answer,
        never above the rung's own ceiling.
        """
        ceiling = min(self.max_completion_tokens, max_new_tokens)
        # None is the thinking-off rung, which doesn't bound a turn.
        if thinking_budget is not None:
            ceiling = min(ceiling, thinking_budget + self.answer_tokens)
        # Floored because reasoning spends this same cap, so a small rung would be truncated
        # before it wrote any visible text at all.
        return max(self.answer_tokens, ceiling)

    def chat(self, messages: list[dict[str, str]], *, max_output_tokens: int) -> Generation:
        """One stateless Responses call carrying the whole transcript, since the loop owns the
        conversation state and every backend must see the identical messages.
        """
        params: dict[str, Any] = {
            "model": self.model,
            "input": [{"role": m["role"], "content": m["content"]} for m in messages],
            "max_output_tokens": max_output_tokens,
        }
        if self.reasoning_effort is not None:
            params["reasoning"] = {
                "effort": self.reasoning_effort,
                "summary": self.reasoning_summary,
            }
        return self._parse_response(self._client.responses.create(**params))

    def _safe_chat(self, messages: list[dict[str, str]], max_output_tokens: int) -> Generation:
        """`chat` that never raises, so one failed request costs its episode rather than the run."""
        try:
            return self.chat(messages, max_output_tokens=max_output_tokens)
        except Exception as exc:  # noqa: BLE001 — deliberately catch-all for run resilience
            code = getattr(exc, "code", None) or type(exc).__name__
            with self._failures_lock:
                self._failures[code] = n = self._failures.get(code, 0) + 1
            # A rejected key or a flagged prompt repeats every turn, so log the shape and then
            # count.
            if n <= _MAX_LOGGED_FAILURES:
                logger.warning("gateway turn failed (%s), recording an empty generation: %s",
                               code, exc)
            return Generation(text="")

    @property
    def failures(self) -> dict[str, int]:
        """Failed turns by error code, recorded because each one silently scores its item wrong."""
        with self._failures_lock:
            return dict(self._failures)

    def chat_many(
        self,
        conversations: list[list[dict[str, str]]],
        *,
        max_new_tokens: int = 64,
        thinking_budgets: list[int | None] | None = None,
    ) -> list[Generation]:
        """One round of the episode loop: every conversation advances a turn, concurrently but
        returned in input order.
        """
        if not conversations:
            return []
        if thinking_budgets is None:
            thinking_budgets = [None] * len(conversations)
        if len(thinking_budgets) != len(conversations):
            raise ValueError(
                f"got {len(thinking_budgets)} budgets for {len(conversations)} conversations"
            )
        gens: list[Generation] = [_EMPTY_GEN] * len(conversations)
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            futs = {
                pool.submit(self._safe_chat, conv, self.turn_cap(budget, max_new_tokens)): i
                for i, (conv, budget) in enumerate(
                    zip(conversations, thinking_budgets, strict=True)
                )
            }
            for fut in as_completed(futs):
                gens[futs[fut]] = fut.result()
        return gens


def load_gateway_backend(
    effort: str,
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    max_output_tokens: int | None = None,
    concurrency: int = config.GATEWAY_CONCURRENCY,
) -> GatewaySearchBackend:
    """The backend for one repo rung, carrying that rung's server-side effort and its single-pass
    output ceiling.
    """
    if effort not in GATEWAY_EFFORT_LADDER:
        raise ValueError(f"unknown effort {effort!r}; choose from {list(GATEWAY_EFFORT_LADDER)}")
    level = EFFORT_LEVELS[effort]
    return GatewaySearchBackend(
        model=model or config.GATEWAY_MODEL or config.DEFAULT_MODEL,
        base_url=base_url or config.GATEWAY_BASE_URL,
        api_key=api_key or config.GATEWAY_API_KEY,
        reasoning_effort=GATEWAY_EFFORT_LADDER[effort],
        # The single-pass output ceiling, so an episode cannot outspend the closed-book run.
        max_completion_tokens=max_output_tokens or level.max_new_tokens,
        concurrency=concurrency,
    )


# --- CLI -----------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=SPLITS, default=DEFAULT_SPLIT)
    ap.add_argument("--model", default=None, help="gateway model id (else config.GATEWAY_MODEL)")
    ap.add_argument(
        "--efforts",
        nargs="+",
        choices=list(GATEWAY_EFFORT_LADDER),
        default=["low"],
        help="rungs to run in sequence; no GPU is held, so a sweep needs no subprocess",
    )
    ap.add_argument(
        "--base-url", default=None, help="gateway base URL (else config.GATEWAY_BASE_URL)"
    )
    ap.add_argument("--limit", type=int, default=None, help="cap items (smoke test)")
    ap.add_argument("--top-k", type=int, default=config.SEARCH_TOP_K)
    ap.add_argument(
        "--max-turns", type=int, default=None,
        help="override every question's search-turn budget uniformly "
        "(default: scaled to each question's own hop depth, plus one forced-answer round)",
    )
    ap.add_argument(
        "--search-concurrency", type=int, default=8, help="parallel searches per round"
    )
    ap.add_argument(
        "--concurrency",
        type=int,
        default=config.GATEWAY_CONCURRENCY,
        help="parallel gateway requests per round",
    )
    ap.add_argument("--provider", choices=["ddgs", "fake"], default="ddgs")
    ap.add_argument(
        "--preflight",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="prove search works before the first request (on by default)",
    )
    ap.add_argument(
        "--preflight-only",
        action="store_true",
        help="run just the preflight search and exit, loading no split",
    )
    args = ap.parse_args()

    # The loop reports per-round progress at INFO, and the search phase has no progress bar
    # of its own, so this is the only visibility into a long run.
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    # `ddgs` logs every blocked engine and `httpx` every request at INFO, burying the round reports.
    for noisy in ("ddgs", "primp", "httpx", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    provider = load_provider(args.provider)
    if args.preflight or args.preflight_only:
        preflight(provider)
    if args.preflight_only:
        return

    for effort in args.efforts:
        if effort in COLLAPSED_RUNGS:
            logger.warning(
                "%r shares %r's server-side effort (%r) and differs only in its episode ceiling; "
                "do not read the pair as an effort contrast",
                effort, "high", GATEWAY_EFFORT_LADDER[effort],
            )

    items = load_items(items_path(args.split))
    if args.limit is not None:
        items = items[: args.limit]

    model = args.model or config.GATEWAY_MODEL or config.DEFAULT_MODEL
    base_url = args.base_url or config.GATEWAY_BASE_URL
    host = urlparse(base_url).netloc if base_url else None

    for effort in args.efforts:
        level = EFFORT_LEVELS[effort]
        # The account the loop actually runs on — a finite total for every rung, xhigh included.
        episode_cap = EpisodeBudget.for_level(level.thinking_token_budget).total
        backend = load_gateway_backend(
            effort,
            model=model,
            base_url=base_url,
            concurrency=args.concurrency,
        )
        out_path = out_path_for(args.split, "openai", model, effort, condition=OPEN_BOOK)
        traces_path = out_path.parent / f"traces_{args.split}.jsonl"
        print(f"\n== effort={effort} (reasoning_effort={backend.reasoning_effort}) ==")
        print(f"[{args.split}] evaluating {len(items)} items -> {out_path}")
        print(f"[{args.split}] caching search transcripts -> {traces_path}")

        results = run_search_eval(
            items,
            backend,
            provider,
            effort=effort,
            model=model,
            max_turns=args.max_turns,
            top_k=args.top_k,
            concurrency=args.search_concurrency,
            out_path=out_path,
            traces_path=traces_path,
        )

        sidecar = {
            "model": model,
            "effort": effort,
            "condition": "retrieval",
            "backend": "openai",
            "gateway_host": host,
            "system_prompt": SEARCH_SYSTEM,
            # The rung's lever here is the server-side budget, not a forced `</think>`.
            "effort_lever": "gateway_reasoning_effort",
            "reasoning_effort": backend.reasoning_effort,
            # Measured and used to force an answer, but never truncated mid-turn (see CLAUDE.md).
            "thinking_budget_enforced": False,
            "instruction": level.instruction,
            "thinking_token_budget": level.thinking_token_budget,
            # The episode account's resolved total, distinct from the rung's raw budget above.
            "episode_thinking_cap": episode_cap,
            "first_turn_output_cap": backend.turn_cap(episode_cap, level.max_new_tokens),
            "answer_tokens": backend.answer_tokens,
            "max_new_tokens": level.max_new_tokens,
            "max_turns": args.max_turns,
            "top_k": args.top_k,
            "search_provider": provider.name,
            "search_live_calls": provider.n_live_calls,
            "search_cache_hits": provider.n_cache_hits,
            # Every failed turn scores its item wrong, so a run is only readable beside this.
            "api_failures": backend.failures,
            # This key stays "dataset" — it mirrors already-written run_meta.json files.
            "dataset": args.split,
            "n_items": len(results),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        (out_path.parent / "run_meta.json").write_text(
            json.dumps(sidecar, indent=2), encoding="utf-8"
        )
        failures = backend.failures
        print(
            f"[{args.split}] {_summary(results)}  "
            f"search: {provider.n_live_calls} live / {provider.n_cache_hits} cached"
            + (f"  api failures: {failures}" if failures else "")
        )


if __name__ == "__main__":
    main()
