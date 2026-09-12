"""Stage-1 hop screen: every unique single-hop sub-question in the corpus asked once at the `none`
rung, then scored back onto each item as a per-hop known vector.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from comptail.config import DATA_DIR, model_tag
from comptail.data.paths import hop_known_path, hopscreen_dir, hopscreen_root
from comptail.data.split import item_from_dict, multihop_from_dict, sniff_item_kind
from comptail.eval.runner import (
    EFFORT_LEVELS,
    REASONING_MODEL_DEFAULT,
    REASONING_SYSTEM,
    golds_for,
    n_hops_of,
    question_for,
)
from comptail.eval.scoring import extract_final_answer, is_correct

RUNG = "none"
QUESTIONS = "questions.jsonl"
PLAN_META = "plan.meta.json"
SCREEN_META = "screen.meta.json"
DEFAULT_SHARDS = 8
DEFAULT_CHUNK = 20_000
# One character per hop in a known vector, chosen so a csv reader can never parse it as a number.
KNOWN, MISSED, UNSCREENED = "+", "-", "?"


def linear_item_files(root: Path | str | None = None) -> list[Path]:
    """Every whole-pool linear items file, chain or 2-hop, never a parallel split or a subset."""
    return [
        path for path in sorted(Path(root or DATA_DIR).glob("*-hop/*/items.jsonl"))
        if sniff_item_kind(path) in ("chain", "twohop")
    ]


def iter_items(path: Path) -> Iterator[Any]:
    """A linear items file's items, parsed as whichever type the file holds."""
    parse = multihop_from_dict if sniff_item_kind(path) == "chain" else item_from_dict
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield parse(json.loads(line))


def hop_labels(item: Any) -> list[str]:
    """The single-hop control labels `a`, `b`, … in chain order, as the sweep names them."""
    return [chr(ord("a") + i) for i in range(n_hops_of(item))]


def hop_questions(item: Any) -> list[str]:
    """One item's single-hop sub-questions in chain order."""
    return [question_for(item, w) for w in hop_labels(item)]


def screen_prompt(question: str) -> str:
    """The `none` rung's user message for one sub-question, byte-identical to
    `build_chat_prompt`.
    """
    return f"{question}{EFFORT_LEVELS[RUNG].instruction}"


def shard_of(questions: Sequence[str], shard: int, shards: int) -> list[str]:
    """Shard `shard` of `shards` by stride, a pure function of the list so the shards partition
    it.
    """
    if not 0 <= shard < shards:
        raise ValueError(f"shard must be in [0, {shards}), got {shard}")
    return list(questions[shard::shards])


def part_path(out_dir: Path, shard: int, shards: int) -> Path:
    """One shard's append-only answer file."""
    return out_dir / f"answers.part{shard:03d}-of-{shards:03d}.jsonl"


def done_path(out_dir: Path, shard: int, shards: int) -> Path:
    """The marker a shard writes once every one of its questions is answered."""
    return part_path(out_dir, shard, shards).with_suffix(".done")


def _read_parts(out_dir: Path) -> Iterator[dict]:
    """Every answer row across the part files, skipping a torn last line from a walltime kill."""
    for path in sorted(out_dir.glob("answers.part*.jsonl")):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def repair_tail(path: Path) -> None:
    """Truncate a part file to its last newline, so an append never glues onto a torn row."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        path.write_bytes(data[: data.rfind(b"\n") + 1])


def done_questions(path: Path) -> set[str]:
    """Questions already answered in one part file."""
    if not path.exists():
        return set()
    out = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                out.add(json.loads(line)["q"])
            except (json.JSONDecodeError, KeyError):
                continue
    return out


def plan(root: Path | str | None = None) -> dict[str, Any]:
    """Write the sorted unique sub-question list and a sidecar counting what it deduplicated."""
    files = linear_item_files(root)
    unique: set[str] = set()
    n_items = n_sub = 0
    for path in files:
        for item in iter_items(path):
            if not item.has_subquestions():
                continue
            qs = hop_questions(item)
            n_items += 1
            n_sub += len(qs)
            unique.update(qs)
    out = hopscreen_root(create=True, root=root)
    questions = sorted(unique)
    with (out / QUESTIONS).open("w", encoding="utf-8") as fh:
        for q in questions:
            fh.write(json.dumps({"q": q}, ensure_ascii=False) + "\n")
    meta = {
        "files": len(files), "items": n_items, "sub_questions": n_sub,
        "unique": len(questions), "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (out / PLAN_META).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_questions(root: Path | str | None = None) -> list[str]:
    """The planned unique sub-question list, in its frozen sorted order."""
    path = hopscreen_root(root=root) / QUESTIONS
    if not path.exists():
        raise SystemExit(f"no plan at {path}; run `python -m comptail.eval.hopscreen plan` first")
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line)["q"] for line in fh if line.strip()]


def screen_shard(
    questions: Sequence[str], backend: Any, out_dir: Path, shard: int, shards: int, *,
    chunk: int = DEFAULT_CHUNK,
) -> int:
    """Answer one shard's pending questions a chunk at a time, appending each chunk so a walltime
    kill loses at most the chunk in flight, and return how many were answered.
    """
    mine = shard_of(questions, shard, shards)
    path = part_path(out_dir, shard, shards)
    repair_tail(path)
    done = done_questions(path)
    pending = [q for q in mine if q not in done]
    print(f"shard {shard}/{shards}: {len(mine)} questions, {len(done)} done, {len(pending)} to go")
    max_new = EFFORT_LEVELS[RUNG].max_new_tokens
    out_dir.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for i in range(0, len(pending), chunk):
            batch = pending[i : i + chunk]
            gens = backend.generate_many([screen_prompt(q) for q in batch], max_new_tokens=max_new)
            for q, g in zip(batch, gens, strict=True):
                row = {"q": q, "text": g.text, "extracted": extract_final_answer(g.text)}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"shard {shard}: {min(i + chunk, len(pending))}/{len(pending)}", flush=True)
    done_path(out_dir, shard, shards).touch()
    return len(pending)


def missing_shards(out_dir: Path, shards: int) -> list[int]:
    """The shards that have not yet written their done marker."""
    return [s for s in range(shards) if not done_path(out_dir, s, shards).exists()]


def load_answers(out_dir: Path) -> dict[str, str]:
    """Every screened sub-question's extracted answer, keyed by question text."""
    return {row["q"]: row["extracted"] for row in _read_parts(out_dir) if "q" in row}


def known_vector(item: Any, answers: dict[str, str]) -> tuple[bool | None, ...]:
    """Per hop, whether the screened answer contains a gold surface form, None where the question
    was never screened.
    """
    out: list[bool | None] = []
    for w in hop_labels(item):
        q = question_for(item, w)
        out.append(is_correct(answers[q], golds_for(item, w)) if q in answers else None)
    return tuple(out)


def encode_known(vec: Sequence[bool | None]) -> str:
    """A known vector as one `+`/`-`/`?` character per hop."""
    return "".join(UNSCREENED if v is None else (KNOWN if v else MISSED) for v in vec)


def write_known(model: str, answers: dict[str, str], root: Path | str | None = None) -> int:
    """Write every linear split's per-item known vectors, returning how many items were written."""
    n = 0
    for path in linear_item_files(root):
        out = hop_known_path(path.parent.name, model, create=True, root=root)
        with out.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["item_id", "known", "n_known", "n_hops", "all_known"])
            for item in iter_items(path):
                if not item.has_subquestions():
                    continue
                vec = known_vector(item, answers)
                w.writerow([
                    item.item_id, encode_known(vec), sum(v is True for v in vec), len(vec),
                    int(all(v is True for v in vec)),
                ])
                n += 1
    return n


def _screen(args: argparse.Namespace) -> None:
    """Load the `none` rung's vLLM backend exactly as the sweep does and answer one shard."""
    from comptail.eval.model import load_backend

    out_dir = hopscreen_dir(args.model, create=True)
    level = EFFORT_LEVELS[RUNG]
    meta = {
        "model": args.model, "rung": RUNG, "seed": args.seed, "shards": args.shards,
        "max_new_tokens": level.max_new_tokens, "enable_thinking": level.enable_thinking,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / SCREEN_META).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    backend = load_backend(
        "vllm", model=args.model, gpu_memory_utilization=args.gpu_mem, chat=True,
        enable_thinking=level.enable_thinking, system=REASONING_SYSTEM,
        thinking_token_budget=level.thinking_token_budget, seed=args.seed,
    )
    screen_shard(load_questions(), backend, out_dir, args.shard, args.shards, chunk=args.chunk)


def _status(args: argparse.Namespace) -> None:
    out_dir = hopscreen_dir(args.model)
    questions = load_questions()
    for s in range(args.shards):
        n = len(done_questions(part_path(out_dir, s, args.shards)))
        total = len(shard_of(questions, s, args.shards))
        flag = "done" if done_path(out_dir, s, args.shards).exists() else "open"
        print(f"shard {s:3d}: {n:>9,} / {total:>9,}  {flag}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan", help="write the unique sub-question list (login node, no GPU)")
    for name in ("screen", "known", "status"):
        p = sub.add_parser(name)
        p.add_argument("--model", default=REASONING_MODEL_DEFAULT)
        p.add_argument("--shards", type=int, default=DEFAULT_SHARDS)
    scr = sub.choices["screen"]
    scr.add_argument("--shard", type=int, required=True)
    scr.add_argument("--seed", type=int, default=0)
    scr.add_argument("--gpu-mem", type=float, default=0.90)
    scr.add_argument("--chunk", type=int, default=DEFAULT_CHUNK)
    sub.choices["known"].add_argument(
        "--partial", action="store_true", help="score whatever is answered, marking the rest '?'"
    )
    args = ap.parse_args()

    if args.cmd == "plan":
        print(json.dumps(plan(), indent=2))
    elif args.cmd == "screen":
        _screen(args)
    elif args.cmd == "status":
        _status(args)
    else:
        out_dir = hopscreen_dir(args.model)
        if (missing := missing_shards(out_dir, args.shards)) and not args.partial:
            raise SystemExit(f"shards {missing} are not done; pass --partial to score anyway")
        n = write_known(args.model, load_answers(out_dir))
        tag = model_tag(args.model)
        print(f"wrote known vectors for {n:,} items under {out_dir / 'known'} ({tag})")


if __name__ == "__main__":
    main()
