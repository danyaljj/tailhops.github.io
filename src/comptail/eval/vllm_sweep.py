"""Run an open-weights model with vLLM over the very prompts the Qwen run froze, given the model's
chat format as a `ChatFormat`.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import shutil
import signal
import socket
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from statistics import median
from typing import Any

from comptail.analysis.evalset import DESIGN
from comptail.config import model_tag
from comptail.eval.checkpoint import atomic_json, read_checkpoint
from comptail.eval.scoring import is_correct

# The thinking-off level is the lowest effort setting with an empty reasoning message prefilled.
NONE = "none"
NONE_DIAL = "low"
# The chat templates print today's date, so it is pinned or a resumed run would change the prompt.
PROMPT_DATE = "2026-11-03"
MAX_MODEL_LEN = 114688
MAX_OUTPUT_TOKENS = 112000
MAX_NUM_SEQS = 64
# A smoke run fails, and so stops the sweep queued behind it, below this share of parsed answers.
SMOKE_MIN_COMPLETE = 0.8

Decode = Callable[[list[int]], str]
# A parser returns (reasoning, final answer text, reasoning tokens, whether the answer was closed).
Parser = Callable[[Sequence[int], Decode], tuple[str, str, int, bool]]


@dataclass(frozen=True)
class ChatFormat:
    """What differs between models: the pinned weights, how to prompt them and how to read them."""

    model: str
    revision: str
    efforts: tuple[str, ...]
    sampling: dict[str, Any]
    stop_ids: list[int]
    prefill: str
    render_prompt: Callable[[Any, str, str], str]
    parse: Parser
    parse_prefilled: Parser
    # Whether a generation that stopped normally holds a complete answer.
    answered: Callable[[list[int], str, bool], bool]
    llm_options: dict[str, Any] = field(default_factory=dict)
    # Special tokens the parsers rely on, checked against the tokenizer before anything runs.
    special_ids: dict[str, int] = field(default_factory=dict)


def snapshot_dir(fmt: ChatFormat) -> str:
    """The pinned snapshot's directory, since vLLM refuses a partially downloaded repo by name."""
    from huggingface_hub import try_to_load_from_cache

    config = try_to_load_from_cache(fmt.model, "config.json", revision=fmt.revision)
    assert isinstance(config, str), f"{fmt.model}@{fmt.revision} is not in the HF cache"
    return str(Path(config).parent)


def timing(metrics: Any) -> dict[str, float]:
    """The request's timings from vLLM's per-request stats."""
    if metrics is None:
        return {}
    return {
        "request_seconds": time.time() - metrics.arrival_time,
        "ttft_seconds": metrics.first_token_latency,
        "inference_seconds": metrics.last_token_ts - metrics.scheduled_ts,
        "decode_seconds": metrics.last_token_ts - metrics.first_token_ts,
        "queue_seconds": metrics.scheduled_ts - metrics.queued_ts,
    }


def score_output(fmt: ChatFormat, item: dict[str, Any], effort: str, output: Any,
                 decode: Decode, rendered_sha: str, config_hash: str) -> dict[str, Any]:
    """One result row, in the same schema as the Qwen run's, read off the raw output tokens."""
    gen = output.outputs[0]
    tokens = list(gen.token_ids)
    parse = fmt.parse_prefilled if effort == NONE else fmt.parse
    reasoning, final, reason_tokens, closed = parse(tokens, decode)
    complete = gen.finish_reason == "stop" and fmt.answered(tokens, final, closed)
    answer = final.strip().split("\n", 1)[0] if complete else ""
    return {
        "item_id": item["item_id"], "dataset": item["split"], "hops": int(item["hops"]),
        "bucket": item["bucket"], "pv_geomean": float(item["pv_geomean"]),
        "condition": "closed-book", "question_scope": "composed_only",
        "model": fmt.model, "model_revision": fmt.revision, "effort": effort, "backend": "vllm",
        "provider": f"local-{socket.gethostname()}", "config_sha256": config_hash,
        "prompt_sha256": hashlib.sha256(item["prompt"].encode()).hexdigest(),
        "rendered_prompt_sha256": rendered_sha, "answer": answer,
        "correct_full": complete and is_correct(answer, item["golds"]),
        "text": gen.text, "reasoning": reasoning, "reasoning_tokens": reason_tokens,
        "output_tokens": len(tokens), "prompt_tokens": len(output.prompt_token_ids),
        "finish_reason": gen.finish_reason, "trace_closed": reason_tokens < len(tokens),
        "answer_complete": complete, "timestamp": datetime.now(timezone.utc).isoformat(),
        "job_id": os.environ.get("SLURM_JOB_ID"), "source_item": item["source_item"],
        "native": item["native"], "shard": item["shard"], **timing(output.metrics),
    }


def prepare(fmt: ChatFormat, design: Path, out: Path) -> None:
    """Copy the Qwen run's frozen prompts beside this run, refusing any that changed."""
    source = json.loads((design / "native/experiment.json").read_text())
    data = (design / "native/prompts.jsonl").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert digest == source["prompts_sha256"], "Frozen prompts changed"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "experiment.json").exists():
        assert json.loads((out / "experiment.json").read_text())["prompts_sha256"] == digest
        return
    shutil.copyfile(design / "native/prompts.jsonl", out / "prompts.jsonl")
    atomic_json(out / "experiment.json", {
        "design": str(design), "model": fmt.model, "revision": fmt.revision,
        "questions": source["questions"], "efforts": list(fmt.efforts),
        "generations": len(fmt.efforts) * source["questions"], "shards": source["shards"],
        "gpus_per_shard": 1, "prompting": source["prompting"],
        "popularity": source["popularity"], "prompts_sha256": digest,
        "prompts_from": str(design / "native/prompts.jsonl"), "prompt_date": PROMPT_DATE,
    })


class Stop:
    """Set when slurm warns that the time limit is near, so the run stops cleanly."""

    requested = False

    @classmethod
    def handler(cls, signum: int, frame: Any) -> None:
        cls.requested = True


def run(fmt: ChatFormat, out: Path, shard: int, smoke: int = 0, none: bool = False) -> None:
    """Answer one shard's questions, cheapest effort first, saving each answer as it finishes."""
    prompts = out
    efforts = (NONE,) if none else fmt.efforts
    out = out / NONE if none else out
    out = out / "smoke" if smoke else out
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / f"shard-{shard}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    data = (prompts / "prompts.jsonl").read_bytes()
    items = [r for line in data.splitlines() if (r := json.loads(line))["shard"] == shard]
    items.sort(key=lambda r: (r["hops"], r["bucket"], r["item_id"]))
    if smoke:
        items = items[:: max(1, len(items) // smoke)][:smoke]
    # Everything that decides an answer; a resume with any of it changed is refused.
    config = {"model": fmt.model, "revision": fmt.revision, "tensor_parallel_size": 1,
              "max_model_len": MAX_MODEL_LEN, "max_output_tokens": MAX_OUTPUT_TOKENS,
              "max_num_seqs": MAX_NUM_SEQS, "gpu_memory_utilization": .90, "seed": 0,
              "vllm": importlib.metadata.version("vllm"), "prompt_date": PROMPT_DATE,
              "stop_token_ids": fmt.stop_ids, "prompts_sha256": hashlib.sha256(data).hexdigest(),
              "sampling": dict.fromkeys(efforts, fmt.sampling),
              **({"prefill": fmt.prefill, "system_dial": NONE_DIAL} if none else {})}
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config_path = out / f"config-{shard}.json"
    if config_path.exists():
        assert json.loads(config_path.read_text()) == config, "Incompatible resume"
    else:
        atomic_json(config_path, config)
    path = out / f"results-{shard}.jsonl"
    saved = {(r["item_id"], r["effort"]): r for r in read_checkpoint(path)}
    assert all(r["config_sha256"] == config_hash for r in saved.values())
    expected = len(efforts) * len(items)

    def progress(status: str) -> None:
        atomic_json(out / f"progress-{shard}.json", {
            "status": status, "shard": shard, "completed": len(saved), "expected": expected,
            "job_id": os.environ.get("SLURM_JOB_ID"), "updated_unix": time.time(),
            "completed_by_effort": {e: sum(k[1] == e for k in saved) for e in efforts}})

    progress("starting")
    if len(saved) == expected:
        progress("complete")
        return
    signal.signal(signal.SIGUSR1, Stop.handler)
    signal.signal(signal.SIGTERM, Stop.handler)
    import vllm

    llm = vllm.LLM(model=snapshot_dir(fmt), tensor_parallel_size=1, gpu_memory_utilization=.90,
                   max_model_len=MAX_MODEL_LEN, max_num_seqs=MAX_NUM_SEQS,
                   enable_prefix_caching=True, disable_log_stats=False, **fmt.llm_options)
    tokenizer = llm.get_tokenizer()
    for token, expected_id in fmt.special_ids.items():
        found = tokenizer.convert_tokens_to_ids(token)
        assert found == expected_id, f"{token} is {found}, not {expected_id}"

    def decode(ids: list[int]) -> str:
        return tokenizer.decode(ids, skip_special_tokens=True)

    params = vllm.SamplingParams(max_tokens=MAX_OUTPUT_TOKENS, stop_token_ids=fmt.stop_ids,
                                 skip_special_tokens=False, **fmt.sampling)

    def refill(active: dict[str, tuple[dict[str, Any], str]],
               pending: Iterator[dict[str, Any]], effort: str) -> None:
        """Queue enough pending questions to keep the engine's batch full."""
        batch = list(islice(pending, MAX_NUM_SEQS - len(active)))
        if not batch:
            return
        texts = [fmt.render_prompt(tokenizer, r["prompt"], effort) for r in batch]
        ids = llm.enqueue(
            [{"prompt_token_ids": tokenizer.encode(t, add_special_tokens=False)} for t in texts],
            params, use_tqdm=False)
        # vLLM's step() reports a request by the id it was given, not the one enqueue returns.
        states = llm.llm_engine.output_processor.request_states
        for rid, item, text in zip(ids, batch, texts, strict=True):
            active[states[rid].external_req_id] = (item, hashlib.sha256(text.encode()).hexdigest())

    for effort in efforts:
        if Stop.requested:
            break
        pending = iter(r for r in items if (r["item_id"], effort) not in saved)
        active: dict[str, tuple[dict[str, Any], str]] = {}
        refill(active, pending, effort)
        print(f"START shard={shard} effort={effort} saved={len(saved)}", flush=True)
        last = time.monotonic()
        with path.open("a") as dest:
            while active and not Stop.requested:
                finished = False
                for output in llm.llm_engine.step():
                    if not output.finished:
                        continue
                    item, sha = active.pop(output.request_id)
                    row = score_output(fmt, item, effort, output, decode, sha, config_hash)
                    dest.write(json.dumps(row, ensure_ascii=False) + "\n")
                    dest.flush()
                    os.fsync(dest.fileno())
                    saved[row["item_id"], effort] = row
                    finished = True
                if finished:
                    refill(active, pending, effort)
                if time.monotonic() - last >= 30:
                    progress("running")
                    print(f"PROGRESS shard={shard} effort={effort} "
                          f"saved={len(saved)}/{expected}", flush=True)
                    last = time.monotonic()
        if Stop.requested and active:
            llm.llm_engine.abort_request(list(active))
    progress("complete" if len(saved) == expected else "checkpointed")
    if smoke:
        check_smoke(list(saved.values()), efforts)


def check_smoke(rows: list[dict[str, Any]], efforts: Sequence[str]) -> None:
    """Fail unless every effort level's answers parse and only the thinking-off level spends
    no reasoning tokens.
    """
    for effort in efforts:
        cell = [r for r in rows if r["effort"] == effort]
        done = sum(r["answer_complete"] for r in cell) / len(cell)
        spend = sum(r["reasoning_tokens"] for r in cell) / len(cell)
        acc = sum(r["correct_full"] for r in cell) / len(cell)
        print(f"SMOKE {effort}: n={len(cell)} complete={done:.3f} "
              f"reasoning_tokens={spend:.0f} acc={acc:.3f}", flush=True)
        for r in cell[:5]:
            print(f"  {r['answer']!r}  finish={r['finish_reason']}", flush=True)
        assert done >= SMOKE_MIN_COMPLETE, f"{effort} completes only {done:.3f} of generations"
        if effort == NONE:
            print(f"  median output tokens: {median(r['output_tokens'] for r in cell)}",
                  flush=True)
        assert spend == 0 if effort == NONE else spend > 0, f"{effort} spend is {spend}"


def main(fmt: ChatFormat, description: str) -> None:
    """Parse the command line and run one shard for `fmt`."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--design", type=Path, default=DESIGN)
    parser.add_argument("--shard", type=int,
                        default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    parser.add_argument("--smoke", type=int, default=0,
                        help="answer only this many questions per shard, as a check before a run")
    parser.add_argument("--none", action="store_true", help="run only the thinking-off level")
    args = parser.parse_args()
    out = args.design / f"native_{model_tag(fmt.model)}"
    prepare(fmt, args.design, out)
    run(fmt, out, args.shard, args.smoke, args.none)
