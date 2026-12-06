"""Run Qwen3.8-27B closed-book over the evaluation set at each of its four effort levels, one
shard per GPU job, resuming wherever a killed job stopped.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import signal
import socket
import time
from collections.abc import Callable
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any

import pandas as pd

from comptail.analysis.evalset import DESIGN
from comptail.data import load_pool_items
from comptail.data.paths import items_path
from comptail.eval.checkpoint import atomic_json, read_checkpoint
from comptail.eval.prompts import FULL_HOP, build_prompt, golds_for, question_for
from comptail.eval.sampling import sampling_config
from comptail.eval.scoring import is_correct
from comptail.eval.vllm_sweep import Stop, timing

MODEL = "Qwen/Qwen3.8-27B"
REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
EFFORTS = ("none", "low", "medium", "xhigh")
SHARDS = 4
GPUS = 2
MAX_MODEL_LEN = 114688
MAX_OUTPUT_TOKENS = 112000
MAX_NUM_SEQS = 64


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write rows as JSON lines in one step."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(path)


def prepare(design: Path, shards: int = SHARDS) -> None:
    """Freeze one closed-book prompt per sampled question, spread evenly over the shards."""
    out = design / "native"
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "prompts.jsonl"
    if dest.exists():
        raise SystemExit(f"Frozen prompts already exist: {dest}")
    sample = pd.read_csv(design / "items.csv", dtype={"item_id": str})
    sample = sample.sort_values(["hops", "bucket", "item_id"]).reset_index(drop=True)
    # Striding inside each hop x decade cell gives every shard the same mix of cells.
    sample["shard"] = sample.groupby(["hops", "bucket"]).cumcount() % shards
    prompts = []
    for split, group in sample.groupby("split", sort=True):
        items = {it.item_id: it for it in load_pool_items(
            split, items_path(split, root=design / "data"))}
        for row in group.itertuples():
            item = items[row.item_id]
            assert getattr(item, "n_hops", 2) == row.hops
            prompts.append({
                "item_id": row.item_id, "split": split, "hops": int(row.hops),
                "bucket": row.bucket, "pv_geomean": float(row.pv_geomean),
                "source_item": row.source_item, "native": bool(row.native),
                "shard": int(row.shard), "question": question_for(item, FULL_HOP),
                "prompt": build_prompt(item, FULL_HOP),
                "golds": golds_for(item, FULL_HOP),
            })
    assert len(prompts) == len(sample) == len({r["item_id"] for r in prompts})
    write_jsonl(dest, prompts)
    atomic_json(out / "experiment.json", {
        "design": str(design), "model": MODEL, "revision": REVISION,
        "questions": len(prompts), "efforts": list(EFFORTS),
        "generations": len(EFFORTS) * len(prompts), "shards": shards, "gpus_per_shard": GPUS,
        "prompting": "Native few-shot DIRECT prompt on the composed question, closed-book",
        "popularity": "Buckets and pv_geomean refer to the sampled question's own nodes",
        "prompts_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
    })
    print(f"Prepared {len(prompts)} prompts / {len(EFFORTS) * len(prompts)} generations at {out}")


def score_output(item: dict[str, Any], effort: str, output: Any, close_id: int,
                 config_hash: str) -> dict[str, Any]:
    """One result row, the answer being the first line after the closing </think> tag."""
    gen = output.outputs[0]
    tokens = list(gen.token_ids)
    trace, closed, visible = gen.text.partition("</think>")
    if effort == "none":
        # With thinking off there is no trace, so everything is visible.
        trace, visible, reason_tokens = "", visible if closed else gen.text, 0
    elif closed:
        reason_tokens = tokens.index(close_id) + 1
    else:
        trace, visible, reason_tokens = gen.text, "", len(tokens)
    complete = gen.finish_reason == "stop" and (effort == "none" or bool(closed))
    answer = visible.strip().split("\n", 1)[0] if complete else ""
    return {
        "item_id": item["item_id"], "dataset": item["split"], "hops": int(item["hops"]),
        "bucket": item["bucket"], "pv_geomean": float(item["pv_geomean"]),
        "condition": "closed-book", "question_scope": "composed_only",
        "model": MODEL, "model_revision": REVISION, "effort": effort, "backend": "vllm",
        "provider": f"local-{socket.gethostname()}", "config_sha256": config_hash,
        "prompt_sha256": hashlib.sha256(item["prompt"].encode()).hexdigest(),
        "answer": answer, "correct_full": complete and is_correct(answer, item["golds"]),
        "text": gen.text, "reasoning": trace, "reasoning_tokens": reason_tokens,
        "output_tokens": len(tokens), "prompt_tokens": len(output.prompt_token_ids),
        "finish_reason": gen.finish_reason, "trace_closed": bool(closed),
        "answer_complete": complete, "timestamp": datetime.now(timezone.utc).isoformat(),
        "job_id": os.environ.get("SLURM_JOB_ID"), **timing(output.metrics),
    }


def run(out: Path, shard: int, order: Callable[[dict], Any],
        extra: Callable[[dict], dict]) -> None:
    """Answer one shard's prompts in `order`, adding `extra(prompt)` to each saved row."""
    shards = json.loads((out / "experiment.json").read_text())["shards"]
    assert 0 <= shard < shards
    lock = (out / f"shard-{shard}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    data = (out / "prompts.jsonl").read_bytes()
    items = sorted((r for line in data.splitlines() if (r := json.loads(line))["shard"] == shard),
                   key=order)
    # Everything that decides an answer; a resume with any of it changed is refused.
    config = {"model": MODEL, "revision": REVISION, "tensor_parallel_size": GPUS,
              "max_model_len": MAX_MODEL_LEN, "max_output_tokens": MAX_OUTPUT_TOKENS,
              "max_num_seqs": MAX_NUM_SEQS, "gpu_memory_utilization": .90, "seed": 0,
              "vllm": importlib.metadata.version("vllm"),
              "prompts_sha256": hashlib.sha256(data).hexdigest(),
              "sampling": {e: sampling_config(MODEL, thinking=e != "none") for e in EFFORTS}}
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config_path = out / f"config-{shard}.json"
    if config_path.exists():
        assert json.loads(config_path.read_text()) == config, "Incompatible resume"
    else:
        atomic_json(config_path, config)
    ids = {r["item_id"] for r in items}
    path = out / f"results-{shard}.jsonl"
    saved: dict[tuple[str, str], dict] = {}
    for r in read_checkpoint(path):
        key = (r["item_id"], r["effort"])
        assert r["config_sha256"] == config_hash and key not in saved
        assert key[0] in ids and key[1] in EFFORTS
        saved[key] = r
    expected = len(EFFORTS) * len(items)

    def progress(status: str) -> None:
        atomic_json(out / f"progress-{shard}.json", {
            "status": status, "shard": shard, "completed": len(saved), "expected": expected,
            "job_id": os.environ.get("SLURM_JOB_ID"), "updated_unix": time.time(),
            "completed_by_effort": {e: sum(k[1] == e for k in saved) for e in EFFORTS}})

    progress("starting")
    if len(saved) == expected:
        progress("complete")
        return
    signal.signal(signal.SIGUSR1, Stop.handler)
    signal.signal(signal.SIGTERM, Stop.handler)
    import vllm

    llm = vllm.LLM(model=MODEL, revision=REVISION, tokenizer_revision=REVISION,
                   tensor_parallel_size=GPUS, gpu_memory_utilization=.90, dtype="bfloat16",
                   language_model_only=True, max_model_len=MAX_MODEL_LEN,
                   max_num_seqs=MAX_NUM_SEQS, enable_prefix_caching=True,
                   disable_log_stats=False)
    close_id = llm.get_tokenizer().convert_tokens_to_ids("</think>")

    def refill(active: dict[str, dict], pending, effort: str, params) -> None:
        """Queue enough pending prompts to keep the engine's batch full."""
        batch = list(islice(pending, MAX_NUM_SEQS - len(active)))
        if not batch:
            return
        ids = llm.enqueue_chat([[{"role": "user", "content": r["prompt"]}] for r in batch],
                               params, use_tqdm=False,
                               chat_template_kwargs={"enable_thinking": effort != "none",
                                                     "reasoning_effort": effort})
        # vLLM's step() reports a request by the id it was given, not the one enqueue returns.
        states = llm.llm_engine.output_processor.request_states
        for rid, item in zip(ids, batch, strict=True):
            active[states[rid].external_req_id] = item

    # Cheapest effort first, so the short runs finish early and xhigh fills in behind them.
    for effort in EFFORTS:
        if Stop.requested:
            break
        pending = iter(r for r in items if (r["item_id"], effort) not in saved)
        active: dict[str, dict] = {}
        params = vllm.SamplingParams(max_tokens=MAX_OUTPUT_TOKENS, **config["sampling"][effort])

        refill(active, pending, effort, params)
        print(f"START shard={shard} effort={effort} saved={len(saved)}", flush=True)
        last = time.monotonic()
        with path.open("a") as dest:
            while active and not Stop.requested:
                finished = False
                for output in llm.llm_engine.step():
                    if not output.finished:
                        continue
                    item = active.pop(output.request_id)
                    row = {**score_output(item, effort, output, close_id, config_hash),
                           **extra(item), "shard": shard}
                    dest.write(json.dumps(row, ensure_ascii=False) + "\n")
                    dest.flush()
                    os.fsync(dest.fileno())
                    saved[row["item_id"], effort] = row
                    finished = True
                if finished:
                    refill(active, pending, effort, params)
                if time.monotonic() - last >= 30:
                    progress("running")
                    print(f"PROGRESS shard={shard} effort={effort} saved={len(saved)}/{expected}",
                          flush=True)
                    last = time.monotonic()
        if Stop.requested and active:
            llm.llm_engine.abort_request(list(active))
    progress("complete" if len(saved) == expected else "checkpointed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="freeze the prompts")
    parser.add_argument("--shards", type=int, default=SHARDS, help="shards to split prompts into")
    parser.add_argument("--shard", type=int,
                        default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    parser.add_argument("--design", type=Path, default=DESIGN,
                        help="the design to run, such as the fill that topped up short cells")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.design, args.shards)
        return
    run(args.design / "native", args.shard,
        order=lambda r: (r["hops"], r["bucket"], r["item_id"]),
        extra=lambda r: {"source_item": r["source_item"], "native": r["native"]})


if __name__ == "__main__":
    main()
