"""Event-driven open-book sweep of a frozen design, generating while others wait on search."""

from __future__ import annotations

import argparse
import collections
import fcntl
import gzip
import hashlib
import importlib.metadata
import json
import logging
import os
import queue
import re
import shutil
import signal
import socket
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from comptail.agent.health import SearchHealth, Verdict, gate, run_canaries
from comptail.agent.protocol import (
    FORCED_ANSWER_NOTE,
    MALFORMED_CALL_NOTE,
    SEARCH_SYSTEM,
    format_results,
    has_tool_call,
    parse_tool_call,
    results_text,
)
from comptail.agent.provider import SearchResult
from comptail.config import SEARCH_TOP_K
from comptail.eval.prompts import NATIVE_EFFORTS, chat_instruction
from comptail.eval.sampling import sampling_config
from comptail.eval.scoring import extract_final_answer, is_correct

logger = logging.getLogger(__name__)

MODEL = "Qwen/Qwen3.8-27B"
REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
DESIGN = Path("data/eval_runs/designs/comparison250/prefix_clean/seed0")
# Every text engine ddgs ships, Wikipedia included on the user's decision (see CLAUDE.md).
SEARCH_BACKEND = "wikipedia,grokipedia,yahoo,duckduckgo,brave,google,mojeek,startpage"
# A language is required, since `wt-wt` makes the Wikipedia engine call wt.wikipedia.org.
SEARCH_REGION = "us-en"
HALT_FILE = "SEARCH_HALT.json"
HALT_POLL_S = 5.0
# One episode shares the closed-book sweep's per-question output cap across all of its turns.
MAX_OUTPUT_TOKENS = 112_000
# Room for the output cap plus every prompt and search result, since reasoning stays in context.
MAX_MODEL_LEN = 131_072
MAX_NUM_SEQS = 64
UNITS = 16
STOP_STRINGS = ("</tool_call>", "<tool_response>")
BREAKER_WINDOW = 200
BREAKER_FAILURE_SHARE = 0.5
_THINK_CLOSE = "</think>"
_TOOL_OPEN = "<tool_call>"
_TRACE_ANSWER_RE = re.compile(r"answer\s*:\s*(.+?)\s*$", re.IGNORECASE)
ANSWERED = ("answered", "answered_in_trace")


@dataclass(frozen=True)
class TurnOutput:
    """One finished generation, in the terms the episode state machine needs."""

    text: str
    output_tokens: int
    reasoning_tokens: int
    prompt_tokens: int
    finish_reason: str
    seconds: float = 0.0


@dataclass
class OpenEpisode:
    """One question's conversation, moving between the engine and the search pool until it ends."""

    item: dict[str, Any]
    effort: str
    messages: list[dict[str, str]]
    max_turns: int
    key: str = ""
    turns: list[dict[str, Any]] = field(default_factory=list)
    searches: list[dict[str, Any]] = field(default_factory=list)
    spent: int = 0
    end_reason: str = ""
    answer: str = ""
    trace_closed: bool = False
    submitted_at: float = 0.0

    @property
    def thinking(self) -> bool:
        return self.effort != "none"


class Engine(Protocol):
    """What the driver needs from a generator, so its loop can be tested with no GPU."""

    def count_prompt(self, messages: list[dict[str, str]], effort: str) -> int: ...

    def submit(
        self, key: str, messages: list[dict[str, str]], effort: str, max_tokens: int
    ) -> None: ...

    def step(self) -> list[tuple[str, TurnOutput]]: ...

    def abort(self, keys: list[str]) -> None: ...


def first_prompt(item: dict[str, Any], effort: str, style: str) -> str:
    """The first user message, byte-identical to the closed-book prompt under `fewshot`."""
    if style == "fewshot":
        return item["prompt"]
    if style == "chat":
        return f"{item['question']}{chat_instruction(effort)}"
    raise ValueError(f"unknown prompt style {style!r}")


def new_open_episode(item: dict[str, Any], effort: str, style: str) -> OpenEpisode:
    """Seed an episode with one search turn per hop plus a final answering turn."""
    return OpenEpisode(
        item=item,
        effort=effort,
        messages=[
            {"role": "system", "content": SEARCH_SYSTEM},
            {"role": "user", "content": first_prompt(item, effort, style)},
        ],
        max_turns=int(item["hops"]) + 1,
        key=f"{item['item_id']}|{effort}",
    )


def split_turn(text: str, thinking: bool) -> tuple[str, bool, str]:
    """(trace, closed, visible) under the closed-book sweep's rule for what counts as an answer."""
    trace, closed, visible = text.partition(_THINK_CLOSE)
    if not thinking:
        return "", False, visible if closed else text
    if closed:
        return trace, True, visible
    return text, False, ""


def assistant_message(trace: str, visible: str) -> dict[str, str]:
    """The prior turn in both fields, since vLLM reads `reasoning` and the template the other."""
    message = {"role": "assistant", "content": visible.strip()}
    if trace.strip():
        message["reasoning"] = message["reasoning_content"] = trace.strip()
    return message


def final_answer(visible: str) -> str:
    """The repo's own extractor, since a first-line rule scores a preamble like "The chain is:"."""
    return extract_final_answer(visible)


def first_line(visible: str) -> str:
    """The closed-book sweep's answer rule, kept so the two conditions can be compared exactly."""
    return visible.strip().split("\n", 1)[0].strip()


def trace_answer(text: str) -> str:
    """The `Answer:` on an unclosed trace's last line, which the forced note can draw out."""
    lines = text.strip().splitlines()
    match = _TRACE_ANSWER_RE.search(lines[-1]) if lines else None
    return match.group(1).strip() if match else ""


def _next_is_last(episode: OpenEpisode) -> bool:
    return len(episode.turns) == episode.max_turns - 1


def _with_forced_note(episode: OpenEpisode, note: str) -> str:
    """Warn the model before its last turn, since the native ladder has no budget to exhaust."""
    return f"{note}\n\n{FORCED_ANSWER_NOTE}" if _next_is_last(episode) else note


def advance(episode: OpenEpisode, out: TurnOutput) -> str | None:
    """Apply a finished turn, returning a query to search, or None with any `end_reason` set."""
    trace, closed, visible = split_turn(out.text, episode.thinking)
    episode.spent += out.output_tokens
    episode.trace_closed = closed
    episode.turns.append({
        "text": out.text, "output_tokens": out.output_tokens,
        "reasoning_tokens": out.reasoning_tokens, "prompt_tokens": out.prompt_tokens,
        "finish_reason": out.finish_reason, "seconds": out.seconds,
    })
    if out.finish_reason == "length":
        episode.end_reason = "token_cap"
        return None
    # A call inside an unclosed trace still counts, because the stop string ended the turn there.
    actionable = visible if closed or not episode.thinking else out.text
    query = parse_tool_call(actionable)
    attempted = has_tool_call(actionable)
    last = len(episode.turns) >= episode.max_turns
    if (query is not None or attempted) and last:
        episode.end_reason = "forced_tool_call"
        return None
    if query is None and attempted:
        cut = out.text.lower().rfind(_TOOL_OPEN)
        episode.messages.append(
            assistant_message(trace, visible) if closed or not episode.thinking
            else assistant_message(out.text[:cut], out.text[cut:])
        )
        episode.searches.append({
            "turn": len(episode.turns), "query": "", "results": [], "gold_in_snippets": False,
            "ok": False, "failed": False, "error": "malformed_call", "seconds": 0.0,
        })
        episode.messages.append(
            {"role": "user", "content": _with_forced_note(episode, MALFORMED_CALL_NOTE)}
        )
        return None
    if query is not None:
        cut = out.text.lower().rfind(_TOOL_OPEN)
        episode.messages.append(
            assistant_message(trace, visible) if closed or not episode.thinking
            else assistant_message(out.text[:cut], out.text[cut:])
        )
        return query
    if episode.thinking and not closed:
        episode.answer = trace_answer(out.text)
        episode.end_reason = "answered_in_trace" if episode.answer else "unclosed_trace"
        return None
    episode.answer = final_answer(visible)
    episode.end_reason = "answered"
    return None


def apply_search(
    episode: OpenEpisode,
    query: str,
    results: list[SearchResult],
    *,
    error: str = "",
    seconds: float = 0.0,
) -> None:
    """Record a finished search and hand its results back to the model as the next user turn."""
    episode.searches.append({
        "turn": len(episode.turns), "query": query, "results": [r.__dict__ for r in results],
        # The identical matcher that scores the answer, so the flag means the same thing.
        "gold_in_snippets": is_correct(results_text(results), episode.item["golds"]),
        "ok": not error, "failed": bool(error), "error": error, "seconds": seconds,
    })
    episode.messages.append(
        {"role": "user", "content": _with_forced_note(episode, format_results(results))}
    )


def build_row(episode: OpenEpisode, config_hash: str) -> dict[str, Any]:
    """The closed-book result row plus the search account, one per question and rung."""
    item = episode.item
    complete = episode.end_reason in ANSWERED
    real = [s for s in episode.searches if s["query"]]
    last = episode.turns[-1] if episode.turns else {}
    visible = split_turn(last.get("text", ""), episode.thinking)[2]
    return {
        "item_id": item["item_id"], "dataset": item["split"], "hops": int(item["hops"]),
        "bucket": item["bucket"], "pv_geomean": float(item["pv_geomean"]),
        "condition": "open-book", "question_scope": "composed_only",
        "model": MODEL, "model_revision": REVISION, "effort": episode.effort,
        "backend": "vllm", "provider": f"local-{socket.gethostname()}",
        "config_sha256": config_hash,
        "prompt_sha256": hashlib.sha256(episode.messages[1]["content"].encode()).hexdigest(),
        "answer": episode.answer if complete else "",
        "correct_full": complete and is_correct(episode.answer, item["golds"]),
        "correct_first_line": complete and is_correct(first_line(visible), item["golds"]),
        "answer_complete": complete, "end_reason": episode.end_reason,
        "text": last.get("text", ""),
        "reasoning_tokens": sum(t["reasoning_tokens"] for t in episode.turns),
        "output_tokens": episode.spent, "prompt_tokens": last.get("prompt_tokens", 0),
        "finish_reason": last.get("finish_reason", ""), "trace_closed": episode.trace_closed,
        "n_turns": len(episode.turns), "max_turns": episode.max_turns,
        "n_searches": len(real),
        "n_search_failed": sum(s["failed"] for s in real),
        "n_search_empty": sum(not s["results"] for s in real),
        "gold_in_snippets": any(s["gold_in_snippets"] for s in real),
        "turns": episode.turns, "searches": episode.searches,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "source_item": item.get("source_item"), "native": item.get("native"),
    }


@dataclass
class DriveStats:
    """Counters a progress line and the circuit breaker both read."""

    done: collections.Counter = field(default_factory=collections.Counter)
    generating: int = 0
    searching: int = 0
    turns: int = 0
    searches: int = 0
    failed: int = 0
    window: collections.deque = field(
        default_factory=lambda: collections.deque(maxlen=BREAKER_WINDOW)
    )
    busy_steps: int = 0
    idle_waits: int = 0
    tripped: bool = False


def drive(
    source: Iterable[OpenEpisode],
    engine: Engine,
    search: Callable[[str], list[SearchResult]],
    sink: Callable[[OpenEpisode], None],
    *,
    max_seqs: int = MAX_NUM_SEQS,
    search_workers: int = 32,
    search_backlog: int = MAX_NUM_SEQS,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
    max_model_len: int = MAX_MODEL_LEN,
    should_stop: Callable[[], bool] = lambda: False,
    on_tick: Callable[[DriveStats], None] | None = None,
    idle_sleep: float = 0.02,
    tick_seconds: float = 30.0,
) -> DriveStats:
    """Fill the engine from the frozen question list, parking any episode that searches off it."""
    stats = DriveStats()
    generating: dict[str, OpenEpisode] = {}
    finished_searches: queue.SimpleQueue = queue.SimpleQueue()
    pending: Iterator[OpenEpisode] = iter(source)
    exhausted = False
    last_tick = time.monotonic()

    def run_search(episode: OpenEpisode, query: str) -> None:
        t0 = time.monotonic()
        try:
            results, error = search(query), ""
        except Exception as exc:  # noqa: BLE001 — one bad query must not kill the sweep
            logger.warning("search failed for %r: %s", query, exc)
            results, error = [], f"{type(exc).__name__}: {exc}"
        finished_searches.put((episode, query, results, error, time.monotonic() - t0))

    def finish(episode: OpenEpisode) -> None:
        sink(episode)
        stats.done[episode.effort] += 1

    def submit(episode: OpenEpisode) -> None:
        room = min(
            max_output_tokens - episode.spent,
            max_model_len - engine.count_prompt(episode.messages, episode.effort) - 1,
        )
        if room <= 0:
            episode.end_reason = "token_cap"
            finish(episode)
            return
        episode.submitted_at = time.monotonic()
        engine.submit(episode.key, episode.messages, episode.effort, room)
        generating[episode.key] = episode

    pool = ThreadPoolExecutor(max_workers=search_workers)
    try:
        while not should_stop() and not stats.tripped:
            while True:
                try:
                    episode, query, results, error, secs = finished_searches.get_nowait()
                except queue.Empty:
                    break
                stats.searching -= 1
                stats.searches += 1
                stats.failed += bool(error)
                stats.window.append(bool(error))
                apply_search(episode, query, results, error=error, seconds=secs)
                submit(episode)
            if (
                len(stats.window) == BREAKER_WINDOW
                and sum(stats.window) / BREAKER_WINDOW > BREAKER_FAILURE_SHARE
            ):
                stats.tripped = True
                break
            while (
                not exhausted
                and len(generating) < max_seqs
                and stats.searching < search_backlog
            ):
                episode = next(pending, None)
                if episode is None:
                    exhausted = True
                    break
                submit(episode)
            stats.generating = len(generating)
            if generating:
                stats.busy_steps += 1
                for key, out in engine.step():
                    episode = generating.pop(key)
                    stats.turns += 1
                    query = advance(episode, out)
                    if query is not None:
                        stats.searching += 1
                        pool.submit(run_search, episode, query)
                    elif episode.end_reason:
                        finish(episode)
                    else:
                        submit(episode)
            elif stats.searching:
                stats.idle_waits += 1
                time.sleep(idle_sleep)
            elif exhausted:
                break
            if on_tick is not None and time.monotonic() - last_tick >= tick_seconds:
                stats.generating = len(generating)
                on_tick(stats)
                last_tick = time.monotonic()
    finally:
        if generating:
            engine.abort(list(generating))
        # Waiting on an in-flight retry could outlast the deadline signal, so drop them.
        pool.shutdown(wait=False, cancel_futures=True)
    return stats


def only_subset(items: list[dict[str, Any]], frozen: dict[str, Any]) -> list[dict[str, Any]]:
    """The frozen question subset, or every question when the run froze none."""
    wanted = frozen.get("item_ids")
    return items if not wanted else [r for r in items if r["item_id"] in set(wanted)]


def assign_units(items: list[dict[str, Any]], units: int) -> dict[int, list[dict[str, Any]]]:
    """Stride inside each hop x decade cell, so every unit holds the same cell mix."""
    ordered = sorted(items, key=lambda r: (int(r["hops"]), r["bucket"], r["item_id"]))
    seen: collections.Counter = collections.Counter()
    out: dict[int, list[dict[str, Any]]] = {u: [] for u in range(units)}
    for row in ordered:
        cell = (int(row["hops"]), row["bucket"])
        out[seen[cell] % units].append(row)
        seen[cell] += 1
    return out


def atomic_json(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Read a results file, truncating only a torn final line left by a killed job."""
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    rows = []
    for pos, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if any(rest.strip() for rest in lines[pos + 1:]):
                raise
            tmp = path.with_suffix(path.suffix + f".{os.getpid()}.resume")
            tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            tmp.replace(path)
    return rows


def results_path(out: Path, effort: str, unit: int) -> Path:
    return out / f"results-{effort}-{unit:02d}.jsonl"


def claim_episodes(
    out: Path,
    units: dict[int, list[dict[str, Any]]],
    efforts: Iterable[str],
    style: str,
    config_hash: str,
    held: list[Any],
    order: str = "effort",
    rank: dict[str, int] | None = None,
) -> Iterator[OpenEpisode]:
    """Claim (effort, unit) blocks under a flock, re-scanning to fill what a dead worker left."""
    locks = out / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    efforts = list(efforts)
    # Unit-major order finishes every rung at the same pace, so a budget cut leaves them balanced.
    blocks = (
        [(e, u) for u in units for e in efforts] if order in ("unit", "item")
        else [(e, u) for e in efforts for u in units]
    )
    if order == "item":
        yield from _claim_round_robin(out, units, efforts, style, config_hash, held, blocks, rank)
        return
    claimed = True
    while claimed:
        claimed = False
        for effort, unit in blocks:
            items = units[unit]
            lock = (locks / f"{effort}-{unit:02d}.lock").open("a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            rows = read_rows(results_path(out, effort, unit))
            assert all(r["config_sha256"] == config_hash for r in rows), "Incompatible resume"
            saved = {r["item_id"] for r in rows}
            todo = [r for r in items if r["item_id"] not in saved]
            if not todo:
                lock.close()
                continue
            held.append(lock)
            claimed = True
            print(f"CLAIM effort={effort} unit={unit} todo={len(todo)}", flush=True)
            for item in todo:
                episode = new_open_episode(item, effort, style)
                episode.item = {**item, "_unit": unit}
                yield episode


def _claim_round_robin(
    out: Path,
    units: dict[int, list[dict[str, Any]]],
    efforts: list[str],
    style: str,
    config_hash: str,
    held: list[Any],
    blocks: list[tuple[str, int]],
    rank: dict[str, int] | None,
) -> Iterator[OpenEpisode]:
    """Take every free block, then issue each question at every rung before the next question."""
    position = rank or {r["item_id"]: n for n, r in enumerate(
        r for u in sorted(units) for r in units[u])}
    claimed = True
    while claimed:
        claimed, pending = False, []
        for effort, unit in blocks:
            lock = (out / "locks" / f"{effort}-{unit:02d}.lock").open("a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            rows = read_rows(results_path(out, effort, unit))
            assert all(r["config_sha256"] == config_hash for r in rows), "Incompatible resume"
            saved = {r["item_id"] for r in rows}
            todo = [r for r in units[unit] if r["item_id"] not in saved]
            if not todo:
                lock.close()
                continue
            held.append(lock)
            claimed = True
            print(f"CLAIM effort={effort} unit={unit} todo={len(todo)}", flush=True)
            pending += [(position[r["item_id"]], efforts.index(effort), unit, r) for r in todo]
        for _, e, unit, item in sorted(pending, key=lambda p: p[:2]):
            episode = new_open_episode(item, efforts[e], style)
            episode.item = {**item, "_unit": unit}
            yield episode


class VLLMEngine:
    """The native backend behind `Engine`, one sampled conversation per request."""

    def __init__(self, config: dict[str, Any], *, gpus: int, max_num_seqs: int) -> None:
        import vllm

        self._vllm = vllm
        self.config = config
        self.llm: Any = vllm.LLM(
            model=MODEL, revision=REVISION, tokenizer_revision=REVISION,
            tensor_parallel_size=gpus, gpu_memory_utilization=0.90, dtype="bfloat16",
            language_model_only=True, max_model_len=config["max_model_len"],
            max_num_seqs=max_num_seqs, enable_prefix_caching=True, disable_log_stats=False,
        )
        self.tokenizer: Any = self.llm.get_tokenizer()
        self.close_id = self.tokenizer.convert_tokens_to_ids(_THINK_CLOSE)
        self.engine: Any = self.llm.llm_engine
        self.efforts: dict[str, str] = {}
        self.started: dict[str, float] = {}
        self.external: dict[str, str] = {}

    @staticmethod
    def _template_kwargs(effort: str) -> dict[str, Any]:
        return {"enable_thinking": effort != "none", "reasoning_effort": effort}

    def count_prompt(self, messages: list[dict[str, str]], effort: str) -> int:
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **self._template_kwargs(effort)
        )
        return len(self.tokenizer.encode(rendered, add_special_tokens=False))

    def submit(
        self, key: str, messages: list[dict[str, str]], effort: str, max_tokens: int
    ) -> None:
        params = self._vllm.SamplingParams(
            max_tokens=max_tokens, stop=list(STOP_STRINGS), include_stop_str_in_output=True,
            **self.config["sampling"][effort],
        )
        internal = self.llm.enqueue_chat(
            [messages], params, use_tqdm=False, chat_template_kwargs=self._template_kwargs(effort),
        )
        states = self.engine.output_processor.request_states
        external = states[internal[0]].external_req_id
        self.external[external] = key
        self.efforts[key] = effort
        self.started[key] = time.monotonic()

    def step(self) -> list[tuple[str, TurnOutput]]:
        finished = []
        for output in self.engine.step():
            if not output.finished:
                continue
            key = self.external.pop(output.request_id)
            gen = output.outputs[0]
            tokens = list(gen.token_ids)
            if self.efforts[key] == "none":
                reasoning = 0
            elif self.close_id in tokens:
                reasoning = tokens.index(self.close_id) + 1
            else:
                reasoning = len(tokens)
            finished.append((key, TurnOutput(
                text=gen.text, output_tokens=len(tokens), reasoning_tokens=reasoning,
                prompt_tokens=len(output.prompt_token_ids), finish_reason=gen.finish_reason,
                seconds=time.monotonic() - self.started.pop(key),
            )))
        return finished

    def abort(self, keys: list[str]) -> None:
        wanted = set(keys)
        self.engine.abort_request([e for e, k in self.external.items() if k in wanted])


def _load_prompts(design: Path) -> tuple[bytes, list[dict[str, Any]]]:
    data = (design / "native" / "prompts.jsonl").read_bytes()
    return data, [json.loads(line) for line in data.splitlines()]


def build_config(
    design: Path, style: str, backend: str, top_k: int, region: str, provider: str = "ddgs"
) -> dict[str, Any]:
    """Everything that changes a row's meaning, hashed onto rows so a resume cannot mix runs."""
    data, _ = _load_prompts(design)
    return {
        "model": MODEL, "revision": REVISION, "condition": "open-book",
        "vllm": importlib.metadata.version("vllm"),
        "prompts_sha256": hashlib.sha256(data).hexdigest(),
        "prompt_style": style,
        "system_sha256": hashlib.sha256(SEARCH_SYSTEM.encode()).hexdigest(),
        "max_output_tokens": MAX_OUTPUT_TOKENS, "max_model_len": MAX_MODEL_LEN,
        "stop": list(STOP_STRINGS), "max_turns": "hops + 1",
        "answer_rule": "extract_final_answer", "search_cache": "serialized",
        "search_provider": provider, "search_backend": backend, "search_top_k": top_k,
        "search_region": region, "seed": 0,
        "sampling": {
            e: sampling_config(MODEL, thinking=e != "none")
            for e in NATIVE_EFFORTS
        },
    }


def config_digest(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def prepare(args: argparse.Namespace) -> None:
    """Freeze the run's configuration beside the closed-book results it will be compared to."""
    design, out = Path(args.design_dir), Path(args.design_dir) / args.out_name
    if args.search_provider != "ddgs":
        args.search_backend, args.search_region = args.search_provider, ""
    unknown = args.search_provider == "ddgs" and unknown_engines(args.search_backend)
    if unknown:
        raise SystemExit(f"ddgs has no text engine named {unknown}, and would silently drop it")
    config = build_config(
        design, args.prompt_style, args.search_backend, args.top_k, args.search_region,
        args.search_provider,
    )
    path = out / "experiment.json"
    if path.exists():
        raise SystemExit(f"Already prepared: {path}")
    out.mkdir(parents=True, exist_ok=True)
    _, items = _load_prompts(design)
    subset = None
    if args.item_ids:
        subset = [line.strip() for line in Path(args.item_ids).read_text().splitlines()
                  if line.strip()]
        missing = set(subset) - {r["item_id"] for r in items}
        if missing:
            raise SystemExit(f"{len(missing)} item ids are not in the design")
    atomic_json(path, {
        **config, "questions": len(subset or items), "efforts": list(args.efforts),
        "units": args.units, "limit_per_unit": args.limit_per_unit,
        "item_ids": subset, "claim_order": args.claim_order,
        "config_sha256": config_digest(config),
    })
    print(f"Prepared {len(subset or items)} questions x {len(args.efforts)} efforts at {out}")


def unknown_engines(backend: str) -> list[str]:
    """The names in a backend list that ddgs does not offer for text search."""
    from ddgs.engines import ENGINES

    return [name for name in backend.split(",") if name.strip() not in ENGINES["text"]]


def write_halt(out: Path, verdict: Verdict, worker: str) -> None:
    """Record the first verdict for every worker to see, never replacing an earlier one."""
    try:
        with (out / HALT_FILE).open("x") as handle:
            json.dump({**verdict.__dict__, "worker": worker, "at_unix": time.time()}, handle)
    except FileExistsError:
        pass


def search_preflight(provider: Any, out: Path, worker: str) -> None:
    """Refuse to load a model unless a general web engine answers the known-answer canaries."""
    reports = [
        run_canaries(name, lambda q, name=name: provider.probe_engine(name, q))
        for name in provider.backend.split(",")
    ]
    for r in reports:
        state = "ok" if r.healthy else "FAILED"
        print(f"[canary] {r.engine:11s} {state:6s} passed={r.passed} answered={r.answered} "
              f"asked={r.asked}", flush=True)
    atomic_json(out / f"canaries-{worker}.json", {
        "at_unix": time.time(),
        "engines": [{**r.__dict__, "healthy": r.healthy} for r in reports],
    })
    refusal = gate(reports)
    if refusal:
        sys.exit(f"search preflight refused: {refusal}")


def preflight(provider) -> None:
    """Stop before the model loads if a live search, bypassing the cache, returns nothing."""
    try:
        results = provider.live_probe("Ada Lovelace", top_k=3)
    except Exception as exc:  # noqa: BLE001 - whatever the failure, the run cannot search
        sys.exit(f"Search preflight failed ({type(exc).__name__}: {exc}); check outbound HTTPS.")
    if not results:
        sys.exit("Search preflight returned no results, so the run would measure no retrieval.")


def run(args: argparse.Namespace) -> None:
    """Run one worker until nothing is left to claim, the deadline signal fires or search dies."""
    from comptail.agent.provider import DDGSProvider, load_provider

    design, out = Path(args.design_dir), Path(args.design_dir) / args.out_name
    if (out / HALT_FILE).exists():
        sys.exit(f"{out / HALT_FILE} records degraded search; repair it, then run `quarantine`.")
    frozen = json.loads((out / "experiment.json").read_text())
    config = build_config(
        design, frozen["prompt_style"], frozen["search_backend"], frozen["search_top_k"],
        frozen["search_region"], frozen.get("search_provider", "ddgs"),
    )
    config_hash = frozen["config_sha256"]
    assert config_digest(config) == config_hash, "Code or environment changed since prepare"
    _, items = _load_prompts(design)
    items = only_subset(items, frozen)
    units = assign_units(items, frozen["units"])
    if frozen["limit_per_unit"]:
        units = {u: rows[:: max(1, len(rows) // frozen["limit_per_unit"])]
                 [: frozen["limit_per_unit"]] for u, rows in units.items()}
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    for noisy in ("ddgs", "primp", "httpx"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    provider = (
        DDGSProvider(backend=frozen["search_backend"], region=frozen["search_region"])
        if config["search_provider"] == "ddgs" else load_provider(config["search_provider"])
    )
    worker = os.environ.get("SLURM_ARRAY_TASK_ID") or os.environ.get("SLURM_JOB_ID") or "local"
    preflight(provider)
    search_preflight(provider, out, worker)
    if args.gpus == 0:
        return

    stopping = {"flag": False}

    def stop(_signum, _frame) -> None:
        stopping["flag"] = True

    signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGTERM, stop)
    engine = VLLMEngine(config, gpus=args.gpus, max_num_seqs=args.max_num_seqs)

    handles: dict[Path, Any] = {}

    def sink(episode: OpenEpisode) -> None:
        unit = episode.item.pop("_unit")
        path = results_path(out, episode.effort, unit)
        handle = handles.get(path) or handles.setdefault(path, path.open("a"))
        handle.write(json.dumps(build_row(episode, config_hash), ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())

    health = provider.health = SearchHealth()
    polled = {"at": 0.0, "halted": False}

    def degraded() -> bool:
        """True once this worker's monitor or any other worker's halt file says to stop."""
        if health.verdict is not None:
            write_halt(out, health.verdict, worker)
            return True
        if time.monotonic() - polled["at"] >= HALT_POLL_S:
            polled.update(at=time.monotonic(), halted=(out / HALT_FILE).exists())
        return polled["halted"]

    t0 = time.monotonic()

    def report(stats: DriveStats, status: str = "running") -> None:
        atomic_json(out / f"progress-{worker}.json", {
            "status": status, "job_id": os.environ.get("SLURM_JOB_ID"),
            "done": dict(stats.done), "generating": stats.generating,
            "searching": stats.searching, "turns": stats.turns, "searches": stats.searches,
            "search_failed": stats.failed, "search_live_calls": provider.n_live_calls,
            "search_cache_hits": provider.n_cache_hits, "busy_steps": stats.busy_steps,
            "idle_waits": stats.idle_waits, "elapsed_s": time.monotonic() - t0,
            "updated_unix": time.time(), "search_health": health.snapshot(),
            "search_tokens": getattr(provider, "tokens_used", None),
        })
        print(
            f"PROGRESS {status} done={dict(stats.done)} gen={stats.generating} "
            f"search={stats.searching} turns={stats.turns} searches={stats.searches} "
            f"failed={stats.failed} live={provider.n_live_calls} "
            f"cache={provider.n_cache_hits} relevance={health.snapshot()['relevance']} "
            f"elapsed={time.monotonic() - t0:.0f}s",
            flush=True,
        )

    held: list[Any] = []
    stats = drive(
        claim_episodes(
            out, units, frozen["efforts"], frozen["prompt_style"], config_hash, held,
            frozen.get("claim_order", "effort"),
            {i: n for n, i in enumerate(frozen.get("item_ids") or [])} or None,
        ),
        engine,
        lambda query: provider.search(query, top_k=frozen["search_top_k"]),
        sink,
        max_seqs=args.max_num_seqs,
        search_workers=args.search_workers,
        search_backlog=args.search_backlog,
        should_stop=lambda: (
            stopping["flag"] or degraded() or getattr(provider, "exhausted", False)
        ),
        on_tick=report,
    )
    halted = degraded()
    status = "search_degraded" if halted else "search_unhealthy" if stats.tripped else (
        "allowance_spent" if getattr(provider, "exhausted", False) else
        "checkpointed" if stopping["flag"] else "complete")
    report(stats, status)
    if halted:
        print(f"HALT {(out / HALT_FILE).read_text()}", flush=True)
    # A pending search retry holds nothing worth waiting for, and vLLM's workers need a hard exit.
    sys.stdout.flush()
    os._exit(3 if stats.tripped or halted else 0)


def status(args: argparse.Namespace) -> None:
    """Print each rung's progress and search account from the results on disk."""
    out = Path(args.design_dir) / args.out_name
    frozen = json.loads((out / "experiment.json").read_text())
    for effort in frozen["efforts"]:
        rows: list[dict[str, Any]] = []
        for path in sorted(out.glob(f"results-{effort}-*.jsonl")):
            rows += read_rows(path)
        n = len(rows)
        if not n:
            print(f"{effort:7s} 0/{frozen['questions']}")
            continue
        total_searches = sum(r["n_searches"] for r in rows)
        correct = sum(r["correct_full"] for r in rows)
        used = sum(r["n_searches"] > 0 for r in rows)
        seen = sum(r["gold_in_snippets"] for r in rows)
        failed = sum(r["n_search_failed"] for r in rows)
        ends = dict(collections.Counter(r["end_reason"] for r in rows))
        print(
            f"{effort:7s} {n}/{frozen['questions']} acc={correct / n:.3f}"
            f" searches/q={total_searches / n:.2f} used={used / n:.2f} gold_seen={seen / n:.2f}"
            f" failed/search={failed / max(1, total_searches):.3f}"
            f" tokens={sum(r['output_tokens'] for r in rows) / n:.0f} ends={ends}"
        )


def rescore_row(row: dict[str, Any], golds: list[str]) -> bool:
    """Apply the `answered_in_trace` rule to a row written before it; True if it changed."""
    if row["end_reason"] != "unclosed_trace" or row["effort"] == "none":
        return False
    answer = trace_answer(row["text"])
    if not answer:
        return False
    visible = split_turn(row["text"], True)[2]
    row.update(
        answer=answer, answer_complete=True, end_reason="answered_in_trace",
        correct_full=is_correct(answer, golds),
        correct_first_line=is_correct(first_line(visible), golds),
        rescored_from="unclosed_trace",
    )
    return True


def rescore(args: argparse.Namespace) -> None:
    """Re-score old `unclosed_trace` rows of each COMPLETE unit in place, backing files up first."""
    design, out = Path(args.design_dir), Path(args.design_dir) / args.out_name
    frozen = json.loads((out / "experiment.json").read_text())
    _, items = _load_prompts(design)
    golds = {r["item_id"]: r["golds"] for r in items}
    units = assign_units(only_subset(items, frozen), frozen["units"])
    backup = out / f"pre-rescore-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    for path in sorted(out.glob("results-*-*.jsonl")):
        unit = int(path.stem.rsplit("-", 1)[1])
        rows = read_rows(path)
        # A worker appends to an unfinished unit through an open handle, so replacing it loses rows.
        if len(rows) < len(units[unit]):
            print(f"SKIP {path.name} incomplete {len(rows)}/{len(units[unit])}")
            continue
        changed = [r for r in rows if rescore_row(r, golds[r["item_id"]])]
        if not changed:
            continue
        verb = "WOULD" if args.dry_run else "DONE"
        print(f"{verb} {path.name} rescored={len(changed)}"
              f" correct={sum(r['correct_full'] for r in changed)}")
        if args.dry_run:
            continue
        backup.mkdir(exist_ok=True)
        with path.open("rb") as src, gzip.open(backup / f"{path.name}.gz", "wb") as dst:
            shutil.copyfileobj(src, dst)
        tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        tmp.replace(path)


def quarantine(args: argparse.Namespace) -> None:
    """After a halt, set aside every row and cached search from the onset, then clear it."""
    from comptail.agent.cache import SearchCache

    out = Path(args.design_dir) / args.out_name
    halt_path = out / HALT_FILE
    if not halt_path.exists():
        raise SystemExit(f"Nothing to quarantine: no {halt_path}")
    halt = json.loads(halt_path.read_text())
    frozen = json.loads((out / "experiment.json").read_text())
    for path in sorted((out / "locks").glob("*.lock")):
        with path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f"A worker still holds {path.name}; stop it first.") from None
    onset = halt["onset_unix"]
    dest = out / f"quarantine-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    total = 0
    for path in sorted(out.glob("results-*-*.jsonl")):
        rows = read_rows(path)
        kept = [r for r in rows if datetime.fromisoformat(r["timestamp"]).timestamp() < onset]
        if len(kept) == len(rows):
            continue
        total += len(rows) - len(kept)
        print(f"{'WOULD' if args.dry_run else 'DONE'} {path.name} drop={len(rows) - len(kept)}")
        if args.dry_run:
            continue
        dest.mkdir(exist_ok=True)
        with path.open("rb") as src, gzip.open(dest / f"{path.name}.gz", "wb") as dst:
            shutil.copyfileobj(src, dst)
        tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
        tmp.replace(path)
    print(f"{halt['reason']}: {halt['detail']}; {total} rows from onset {onset}")
    if args.dry_run:
        return
    cache = SearchCache()
    name = frozen.get("search_provider", "ddgs")
    # The cache key each provider files its searches under; Serpent ran on its defaults.
    engine = (f"{frozen['search_region']}|{frozen['search_backend']}" if name == "ddgs"
              else "serpent|quick|google|us")
    print(f"purged {cache.purge_since(name, engine, onset)} cached searches")
    cache.close()
    dest.mkdir(exist_ok=True)
    halt_path.replace(dest / HALT_FILE)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["prepare", "run", "status", "rescore", "quarantine"])
    ap.add_argument("--dry-run", action="store_true",
                    help="rescore/quarantine: report without writing")
    ap.add_argument("--design-dir", default=str(DESIGN))
    ap.add_argument("--out-name", default="open_book")
    ap.add_argument("--prompt-style", choices=["fewshot", "chat"], default="fewshot")
    ap.add_argument("--efforts", nargs="+", choices=list(NATIVE_EFFORTS),
                    default=list(NATIVE_EFFORTS))
    ap.add_argument("--units", type=int, default=UNITS)
    ap.add_argument("--limit-per-unit", type=int, default=0, help="cap items (smoke test)")
    ap.add_argument("--item-ids", help="file of item ids, one per line, freezing a subset")
    ap.add_argument("--claim-order", choices=["effort", "unit", "item"], default="effort",
                    help="item: each question at every rung in --item-ids order, round robin")
    ap.add_argument("--search-provider", choices=["ddgs", "serpent"],
                    default="ddgs")
    ap.add_argument("--search-backend", default=SEARCH_BACKEND)
    ap.add_argument("--search-region", default=SEARCH_REGION)
    ap.add_argument("--top-k", type=int, default=SEARCH_TOP_K)
    ap.add_argument("--gpus", type=int, default=2, help="tensor parallelism; 0 runs preflight only")
    ap.add_argument("--max-num-seqs", type=int, default=MAX_NUM_SEQS)
    ap.add_argument("--search-workers", type=int, default=32)
    ap.add_argument("--search-backlog", type=int, default=MAX_NUM_SEQS)
    args = ap.parse_args()
    commands = {
        "prepare": prepare, "run": run, "status": status, "rescore": rescore,
        "quarantine": quarantine,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
