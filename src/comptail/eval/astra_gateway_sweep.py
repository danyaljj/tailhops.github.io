"""Checkpointed closed-book GPT-6-Astra sweep through the WSE gateway's Responses API."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from comptail import config
from comptail.analysis.evalset import DESIGN
from comptail.eval.checkpoint import atomic_json, read_checkpoint
from comptail.eval.scoring import is_correct

MODEL = "gpt-6-astra"
EFFORTS = ("low", "medium", "high")
PER_CELL = 50
EXPECTED_QUESTIONS = 2000
MAX_OUTPUT_TOKENS = 112000
REQUEST_TIMEOUT_S = 1800.0
RETRIES = 8
MAX_BACKOFF_S = 120.0
RETRYABLE_STATUS = (408, 409, 429, 500, 502, 503, 504)
BUDGET_ERROR = "KEY_BUDGET_EXCEEDED"
MAX_CONSECUTIVE_FAILURES = 10
SMOKE_MIN_COMPLETE = 0.8
KEY_RPM = 28.0
USD_PER_MTOK = 160.0 / 2.991185
FIRST_CALL_USD = 1.0


class Budget:
    """Charge each call's tokens against a dollar cap, reserving in-flight calls at the mean."""

    def __init__(self, cap_usd: float, usd_per_mtok: float, spent_usd: float = 0.0,
                 calls: int = 0) -> None:
        self.cap, self.rate = cap_usd, usd_per_mtok
        self.spent, self.calls, self.reserved = spent_usd, calls, 0.0
        self.lock = threading.Lock()

    def cost(self, row: dict[str, Any]) -> float:
        """Price one row's input and output tokens at the one calibrated rate."""
        return (row["prompt_tokens"] + row["output_tokens"]) * self.rate / 1e6

    def estimate(self) -> float:
        """Expect the next call to cost the mean so far, or a cautious guess before any."""
        return self.spent / self.calls if self.calls else FIRST_CALL_USD

    def reserve(self) -> float | None:
        """Hold the expected cost of one more call, or refuse when the cap would be passed."""
        with self.lock:
            est = self.estimate()
            if self.spent + self.reserved + est > self.cap:
                return None
            self.reserved += est
            return est

    def settle(self, held: float, row: dict[str, Any] | None) -> None:
        """Release a reservation and charge the call's real cost when it returned a row."""
        with self.lock:
            self.reserved -= held
            if row is not None:
                self.spent += self.cost(row)
                self.calls += 1


def round_robin_cells(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Interleave the hop x decade cells, so a run cut short still covers each cell evenly."""
    cells: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for item in items:
        cells.setdefault((int(item["hops"]), item["bucket"]), []).append(item)
    queues = list(cells.values())
    return [q[i] for i in range(max(map(len, queues), default=0)) for q in queues if i < len(q)]


class Pacer:
    """Space request starts evenly, so the run stays under the key's per-minute cap."""

    def __init__(self, rpm: float) -> None:
        self.interval = 60.0 / rpm
        self.lock = threading.Lock()
        self.next_slot = 0.0

    def wait(self) -> None:
        """Block until this caller's reserved start slot arrives."""
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_slot)
            self.next_slot = slot + self.interval
        time.sleep(max(0.0, slot - now))


def is_budget_rejection(status: int, body: str) -> bool:
    """Say whether the gateway refused the key on budget, which retrying cannot fix."""
    return status == 429 and BUDGET_ERROR in body


def request_body(prompt: str, effort: str) -> dict[str, Any]:
    """Build the one Responses request, which offers the model no tools at all."""
    return {"model": MODEL, "input": prompt, "max_output_tokens": MAX_OUTPUT_TOKENS,
            "reasoning": {"effort": effort, "summary": config.GATEWAY_REASONING_SUMMARY}}


def parse_response(data: dict[str, Any]) -> dict[str, Any]:
    """Reduce one Responses payload to its text, reasoning summary, tool items and usage."""
    text: list[str] = []
    summary: list[str] = []
    tools: list[str] = []
    for item in data.get("output") or []:
        kind = item.get("type")
        if kind == "message":
            text += [c.get("text", "") for c in item.get("content") or []
                     if c.get("type") == "output_text"]
        elif kind == "reasoning":
            summary += [s.get("text", "") for s in item.get("summary") or []]
        else:
            tools.append(str(kind))
    usage = data.get("usage") or {}
    return {
        "text": "".join(text).strip(), "reasoning": "\n\n".join(summary), "tools": tools,
        "status": data.get("status"),
        "incomplete_reason": (data.get("incomplete_details") or {}).get("reason"),
        "reasoning_tokens": (usage.get("output_tokens_details") or {}).get("reasoning_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "prompt_tokens": usage.get("input_tokens", 0),
        "cached_prompt_tokens": (usage.get("input_tokens_details") or {}).get("cached_tokens", 0),
        "response_id": data.get("id"), "response_model": data.get("model"),
        "service_tier": data.get("service_tier"),
    }


def score_row(
    item: dict[str, Any], effort: str, parsed: dict[str, Any], seconds: float, config_hash: str,
) -> dict[str, Any]:
    """Build one result row in the Qwen sweep's schema, scored by the first-line rule."""
    complete = parsed["status"] == "completed" and bool(parsed["text"])
    answer = parsed["text"].split("\n", 1)[0].strip() if complete else ""
    return {
        "item_id": item["item_id"], "dataset": item["split"], "hops": int(item["hops"]),
        "bucket": item["bucket"], "pv_geomean": float(item["pv_geomean"]),
        "condition": "closed-book", "question_scope": "composed_only", "model": MODEL,
        "effort": effort, "backend": "wse-gateway-responses", "config_sha256": config_hash,
        "prompt_sha256": hashlib.sha256(item["prompt"].encode()).hexdigest(), "answer": answer,
        "correct_full": complete and is_correct(answer, item["golds"]),
        "tools_used": parsed["tools"], "answer_complete": complete, "request_seconds": seconds,
        "timestamp": datetime.now(timezone.utc).isoformat(), "source_item": item["source_item"],
        "native": item["native"], "shard": item["shard"],
        **{k: parsed[k] for k in (
            "text", "reasoning", "status", "incomplete_reason", "reasoning_tokens",
            "output_tokens", "prompt_tokens", "cached_prompt_tokens", "response_id",
            "response_model", "service_tier")},
    }


def first_per_cell(items: list[dict[str, Any]], per_cell: int) -> list[dict[str, Any]]:
    """Keep each cell's first items in file order, so a smaller run is the start of a larger one."""
    seen: Counter[tuple[int, str]] = Counter()
    kept = []
    for item in items:
        cell = (int(item["hops"]), item["bucket"])
        seen[cell] += 1
        if seen[cell] <= per_cell:
            kept.append(item)
    return kept


def prepare(design: Path, out: Path, per_cell: int) -> None:
    """Freeze the Codex run's own first draw beside this run, refusing a changed one."""
    source = design / "codex_gpt-6-astra/prompts.jsonl"
    picked = first_per_cell([json.loads(x) for x in source.read_bytes().splitlines()], per_cell)
    assert per_cell != PER_CELL or len(picked) == EXPECTED_QUESTIONS, "Unexpected draw size"
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in picked)
    out.mkdir(parents=True, exist_ok=True)
    prompts = out / "prompts.jsonl"
    if prompts.exists():
        assert prompts.read_text() == text, "Frozen prompts changed"
    else:
        prompts.write_text(text)
    atomic_json(out / "experiment.json", {
        "design": str(design), "model": MODEL, "harness": "wse-gateway-responses",
        "prompts_from": str(source), "per_cell": per_cell, "hops": "even",
        "efforts": list(EFFORTS), "questions": len(picked),
        "generations": len(EFFORTS) * len(picked),
        "prompts_sha256": hashlib.sha256(text.encode()).hexdigest()})


def run(out: Path, workers: int, rpm: float, smoke: int = 0,
        efforts: tuple[str, ...] = EFFORTS, budget_usd: float = 0.0,
        usd_per_mtok: float = USD_PER_MTOK, prompts: Path | None = None,
        limit: int = 0) -> None:
    """Run the rungs cheapest first, saving each call and stopping on failures or the cap."""
    assert config.GATEWAY_BASE_URL and config.GATEWAY_API_KEY, "Gateway settings missing from .env"
    root = out
    if smoke:
        out = out / "smoke"
        out.mkdir(parents=True, exist_ok=True)
    lock = (out / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = prompts or root / "prompts.jsonl"
    items = [json.loads(line) for line in source.read_bytes().splitlines()]
    items = items[:smoke] if smoke else items
    items = round_robin_cells(items) if budget_usd or limit else items
    items = items[:limit] if limit else items
    settings = {"model": MODEL, "max_output_tokens": MAX_OUTPUT_TOKENS,
                "reasoning_summary": config.GATEWAY_REASONING_SUMMARY,
                "base_url": config.GATEWAY_BASE_URL}
    config_hash = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    if (out / "config.json").exists():
        assert json.loads((out / "config.json").read_text()) == settings, "Incompatible resume"
    else:
        atomic_json(out / "config.json", settings)
    path = out / "results.jsonl"
    saved = {(r["item_id"], r["effort"]): r for r in read_checkpoint(path)}
    expected = len(efforts) * len(items)
    budget = Budget(budget_usd, usd_per_mtok)
    for r in saved.values():
        budget.settle(0.0, r)
    guard = threading.Lock()
    stop = threading.Event()
    state: dict[str, Any] = {"failures": 0, "last_error": None}
    secret = config.GATEWAY_API_KEY
    pacer = Pacer(rpm)

    def progress(status: str) -> None:
        atomic_json(out / "progress.json", {
            "status": status, "completed": len(saved), "expected": expected,
            "last_error": state["last_error"], "updated_unix": time.time(),
            "budget_usd": budget_usd or None, "usd_per_mtok": usd_per_mtok,
            "estimated_spend_usd": round(budget.spent, 2),
            "completed_by_effort": {e: sum(k[1] == e for k in saved) for e in efforts}})

    def call(client: httpx.Client, item: dict[str, Any], effort: str) -> dict[str, Any] | None:
        for attempt in range(RETRIES):
            if stop.is_set():
                return None
            pacer.wait()
            if stop.is_set():
                return None
            start = time.monotonic()
            wait = min(MAX_BACKOFF_S, 2.0 ** (attempt + 1))
            try:
                response = client.post("responses", json=request_body(item["prompt"], effort))
            except httpx.HTTPError as exc:
                error = repr(exc)
            else:
                if response.status_code == 200:
                    return score_row(item, effort, parse_response(response.json()),
                                     time.monotonic() - start, config_hash)
                error = f"{response.status_code}: {response.text[:400]}"
                budget = is_budget_rejection(response.status_code, response.text)
                if budget:
                    stop.set()
                if budget or response.status_code not in RETRYABLE_STATUS:
                    with guard:
                        state["last_error"] = error.replace(secret, "<key>")
                    print(f"FAILED {item['item_id']} {effort}: {state['last_error']}", flush=True)
                    return None
                wait = max(wait, float(response.headers.get("retry-after") or 0))
            clean = error.replace(secret, "<key>")
            with guard:
                state["last_error"] = clean
            print(f"RETRY {item['item_id']} {effort} attempt={attempt}: {clean}", flush=True)
            time.sleep(wait)
        return None

    progress("starting")
    base_url = config.GATEWAY_BASE_URL.rstrip("/") + "/"
    headers = {"Authorization": f"Bearer {secret}", "User-Agent": config.GATEWAY_USER_AGENT}
    limits = httpx.Limits(max_connections=workers, max_keepalive_connections=workers)
    with httpx.Client(base_url=base_url, headers=headers, timeout=REQUEST_TIMEOUT_S,
                      limits=limits) as client, path.open("a") as dest:

        def work(pair: tuple[dict[str, Any], str]) -> None:
            item, effort = pair
            held = budget.reserve() if budget_usd else 0.0
            if held is None:
                state["budget_hit"] = True
                stop.set()
                return
            row = call(client, item, effort)
            budget.settle(held, row)
            with guard:
                if row is None:
                    state["failures"] += 1
                    if state["failures"] >= MAX_CONSECUTIVE_FAILURES:
                        stop.set()
                    return
                state["failures"] = 0
                dest.write(json.dumps(row, ensure_ascii=False) + "\n")
                dest.flush()
                os.fsync(dest.fileno())
                saved[row["item_id"], effort] = row
                if len(saved) % 50 == 0 or budget_usd:
                    progress("running")
                    print(f"PROGRESS {len(saved)}/{expected} spend=${budget.spent:.2f}",
                          flush=True)

        with ThreadPoolExecutor(workers) as pool:
            for effort in efforts:
                todo = [(r, effort) for r in items if (r["item_id"], effort) not in saved]
                print(f"START effort={effort} todo={len(todo)}", flush=True)
                list(pool.map(work, todo))
                if stop.is_set():
                    break
    status = ("complete" if len(saved) == expected
              else "budget" if state.get("budget_hit") else "stopped")
    progress(status)
    print(f"{status.upper()} {len(saved)}/{expected} spend=${budget.spent:.2f} "
          f"last_error={state['last_error']}", flush=True)
    if smoke:
        check_smoke(list(saved.values()), efforts)
    if status == "stopped":
        raise SystemExit(1)


def check_smoke(rows: list[dict[str, Any]], efforts: tuple[str, ...] = EFFORTS) -> None:
    """Fail the smoke run unless every rung mostly answers and none produced a tool item."""
    for effort in efforts:
        cell = [r for r in rows if r["effort"] == effort]
        assert cell, f"{effort} returned no rows"
        n = len(cell)
        done = sum(r["answer_complete"] for r in cell) / n
        print(f"SMOKE {effort}: n={n} complete={done:.3f} "
              f"acc={sum(r['correct_full'] for r in cell) / n:.3f} "
              f"reasoning={sum(r['reasoning_tokens'] for r in cell) / n:.0f} "
              f"input={sum(r['prompt_tokens'] for r in cell) / n:.0f} "
              f"seconds={sum(r['request_seconds'] for r in cell) / n:.1f}", flush=True)
        for r in cell[:4]:
            print(f"  {r['answer']!r}", flush=True)
        assert done >= SMOKE_MIN_COMPLETE, f"{effort} completes only {done:.3f} of calls"
        assert not any(r["tools_used"] for r in cell), f"{effort} produced a tool item"
        assert all(r["response_model"].startswith(MODEL) for r in cell), f"{effort} changed model"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--design", type=Path, default=DESIGN)
    ap.add_argument("--per-cell", type=int, default=PER_CELL)
    ap.add_argument("--workers", type=int, default=80)
    ap.add_argument("--rpm", type=float, default=KEY_RPM, help="request starts per minute")
    ap.add_argument("--smoke", type=int, default=0, help="items per rung for a gated trial run")
    ap.add_argument("--efforts", nargs="+", default=list(EFFORTS))
    ap.add_argument("--budget-usd", type=float, default=0.0, help="estimated-dollar cap, 0 = none")
    ap.add_argument("--usd-per-mtok", type=float, default=USD_PER_MTOK)
    ap.add_argument("--limit", type=int, default=0,
                    help="answer only the first N questions of the cell round robin, 0 = all")
    ap.add_argument("--out-name", default=f"gateway_{MODEL}", help="run directory in the design")
    ap.add_argument("--prompts", type=Path, default=None,
                    help="frozen prompts to run as given, skipping the Codex-draw prepare step")
    args = ap.parse_args()
    base = args.design / f"gateway_{MODEL}"
    if args.prompts is None:
        prepare(args.design, base, args.per_cell)
    out = args.design / args.out_name
    out.mkdir(parents=True, exist_ok=True)
    run(out, args.workers, args.rpm, args.smoke, tuple(args.efforts), args.budget_usd,
        args.usd_per_mtok, args.prompts or base / "prompts.jsonl", args.limit)


if __name__ == "__main__":
    main()
