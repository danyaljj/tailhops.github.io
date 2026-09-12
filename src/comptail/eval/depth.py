"""The depth ladder: one N-hop question truncated to its leading 1..N hops, asked one depth per
run so a chain's accuracy decay reads off the same items.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from comptail import config
from comptail.config import CLOSED_BOOK, OPEN_BOOK
from comptail.data import CHAIN_SPLITS, GRAPH_SPLITS, SPLITS
from comptail.data.paths import depth_results_path, results_dir
from comptail.eval.runner import (
    EFFORT_LEVELS,
    FULL_HOP,
    REASONING_SYSTEM,
    AnyItem,
    hop_depth,
    hops_for,
    load_split_items,
    n_hops_of,
    question_for,
)

logger = logging.getLogger(__name__)

# The rungs a depth sweep spends on, `xhigh` deliberately excluded: the ladder costs one run per
# depth per rung, and the widest budget buys the least per GPU-hour.
DEPTH_EFFORTS = ("none", "low", "medium", "high")

# How a depth's booleans were obtained, recorded per row so an adopted ladder is never read as an
# independent measurement.
ADOPTED = "adopted"
GENERATED = "generated"


# --- the depth <-> label map --------------------------------------------------
def depth_label(n_hops: int, depth: int) -> str:
    """The label `eval.runner` asks the leading `depth`-hop truncation under, for a chain of
    `n_hops`.
    """
    if not 1 <= depth <= n_hops:
        raise ValueError(f"depth must be in 1..{n_hops}, got {depth}")
    if depth == n_hops:
        return FULL_HOP
    # Depth 1 is hop A's own control; every longer truncation is a `pk` prefix question.
    return "a" if depth == 1 else f"p{depth}"


def label_depth(n_hops: int, label: str) -> int:
    """Inverse of `depth_label`, raising for a label off the leading truncation ladder."""
    for depth in range(1, n_hops + 1):
        if depth_label(n_hops, depth) == label:
            return depth
    raise ValueError(f"{label!r} is not a truncation of a {n_hops}-hop chain")


def depth_labels(n_hops: int) -> tuple[str, ...]:
    """Every truncation label in order, depth 1 first."""
    return tuple(depth_label(n_hops, d) for d in range(1, n_hops + 1))


def item_depths(item: AnyItem) -> tuple[str, ...]:
    """The same, for one item, checked against the labels its own schema actually asks."""
    labels = depth_labels(n_hops_of(item))
    if missing := [w for w in labels if w not in hops_for(item)]:
        raise ValueError(f"{item.item_id} asks no {', '.join(missing)} — is it a chain item?")
    return labels


# --- the per-depth record ------------------------------------------------------
@dataclass
class DepthResult:
    """One item at one truncation depth, which is a single boolean plus its token account."""

    item_id: str
    dataset: str
    condition: str
    depth: int
    n_hops: int
    correct: bool
    model: str = ""
    effort: str | None = None
    n_gen_tokens: int = 0
    n_thinking_tokens: int = 0
    # ADOPTED (re-sliced out of the rung's own run) or GENERATED (asked on its own).
    source: str = ADOPTED

    def __post_init__(self) -> None:
        if not 1 <= self.depth <= self.n_hops:
            raise ValueError(f"{self.item_id}: depth {self.depth} is not in 1..{self.n_hops}")

    @property
    def label(self) -> str:
        return depth_label(self.n_hops, self.depth)


def depth_result_to_dict(r: DepthResult) -> dict:
    return {
        "item_id": r.item_id, "dataset": r.dataset, "condition": r.condition,
        "depth": r.depth, "n_hops": r.n_hops, "correct": r.correct,
        "model": r.model, "effort": r.effort,
        "n_gen_tokens": r.n_gen_tokens, "n_thinking_tokens": r.n_thinking_tokens,
        "source": r.source,
    }


def depth_result_from_dict(d: dict) -> DepthResult:
    return DepthResult(
        item_id=d["item_id"], dataset=d["dataset"], condition=d["condition"],
        depth=int(d["depth"]), n_hops=int(d["n_hops"]), correct=bool(d["correct"]),
        model=d.get("model", ""), effort=d.get("effort"),
        n_gen_tokens=int(d.get("n_gen_tokens", 0)),
        n_thinking_tokens=int(d.get("n_thinking_tokens", 0)),
        source=d.get("source", ADOPTED),
    )


def dump_depth_results(results: Iterable[DepthResult], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(depth_result_to_dict(r), ensure_ascii=False) + "\n")
    return path


def load_depth_results(path: str | Path) -> list[DepthResult]:
    out: list[DepthResult] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(depth_result_from_dict(json.loads(line)))
    return out


# --- adoption: the depth a finished rung already paid for ----------------------
def slice_result(result, depth: int) -> bool:
    """Depth `d` of an `ItemResult` — hop A at 1, prefix `p{d}` between, the composed question at
    N.
    """
    n_hops = len(result.correct_hops)
    if depth == n_hops:
        return bool(result.correct_full)
    if depth == 1:
        return bool(result.correct_hops[0])
    if not result.correct_prefixes:
        raise ValueError(
            f"{result.item_id}: depth {depth} needs correct_prefixes, which this run has none of"
        )
    # `correct_prefixes` runs p2..p(N-1), so depth d is entry d-2.
    return bool(result.correct_prefixes[depth - 2])


def adopt(
    split: str,
    model: str,
    effort: str,
    depth: int,
    *,
    condition: str = CLOSED_BOOK,
    root: Path | str | None = None,
) -> list[DepthResult]:
    """Re-slice one depth out of a rung's frozen run, taking its token account from the traces."""
    from comptail.eval.io import load_results, load_traces

    run = results_dir(split, model, effort, condition=condition, root=root)
    results_file = run / f"results_{split}.jsonl"
    if not results_file.exists() or not results_file.stat().st_size:
        raise FileNotFoundError(f"nothing to adopt: {results_file} is missing or empty")
    results = load_results(results_file)
    want = depth_label(len(results[0].correct_hops), depth)

    # Traces are large and optional, so a missing file costs the token columns and nothing more.
    spend: dict[str, tuple[int, int]] = {}
    traces_file = run / f"traces_{split}.jsonl"
    if traces_file.exists() and traces_file.stat().st_size:
        for trace in load_traces(traces_file):
            for hop in trace.hops:
                if hop.which == want:
                    spend[trace.item_id] = (hop.n_gen_tokens, hop.n_thinking_tokens)
    else:
        logger.warning("no traces beside %s — the token columns will read 0", results_file.name)

    out = []
    for r in results:
        gen, think = spend.get(r.item_id, (0, 0))
        out.append(
            DepthResult(
                item_id=r.item_id, dataset=r.dataset, condition=condition,
                depth=depth, n_hops=len(r.correct_hops), correct=slice_result(r, depth),
                model=r.model or model, effort=r.effort or effort,
                n_gen_tokens=gen, n_thinking_tokens=think, source=ADOPTED,
            )
        )
    return out


# --- generation: a depth nothing has covered -----------------------------------
def _generate_closed(
    items: Sequence[AnyItem], depth: int, *, effort: str, model: str, gpu_mem: float, seed: int
) -> list[DepthResult]:
    """Ask only this depth's question of every item, on the plain single-pass ladder."""
    from comptail.eval.model import load_backend
    from comptail.eval.runner import build_chat_prompt, golds_for
    from comptail.eval.scoring import extract_final_answer, is_correct

    level = EFFORT_LEVELS[effort]
    backend = load_backend(
        "vllm", model=model, chat=True, enable_thinking=level.enable_thinking,
        system=REASONING_SYSTEM, thinking_token_budget=level.thinking_token_budget,
        seed=seed, gpu_memory_utilization=gpu_mem,
    )
    labels = [depth_label(n_hops_of(it), depth) for it in items]
    prompts = [build_chat_prompt(it, w, effort) for it, w in zip(items, labels, strict=True)]
    gens = backend.generate_many(prompts, max_new_tokens=level.max_new_tokens)
    return [
        DepthResult(
            item_id=it.item_id, dataset=it.dataset, condition=CLOSED_BOOK,
            depth=depth, n_hops=n_hops_of(it),
            correct=is_correct(extract_final_answer(gen.text), golds_for(it, w)),
            model=model, effort=effort,
            n_gen_tokens=gen.n_generated, n_thinking_tokens=gen.n_thinking, source=GENERATED,
        )
        for it, w, gen in zip(items, labels, gens, strict=True)
    ]


def _generate_open(
    items: Sequence[AnyItem],
    depth: int,
    *,
    effort: str,
    model: str,
    gpu_mem: float,
    seed: int,
    top_k: int,
    concurrency: int,
) -> list[DepthResult]:
    """The same depth in the agentic retrieval condition, one episode per item."""
    from comptail.agent.loop import new_episode, run_episodes
    from comptail.agent.protocol import SEARCH_SYSTEM
    from comptail.agent.provider import load_provider
    from comptail.agent.runner import preflight
    from comptail.eval.model import load_backend
    from comptail.eval.runner import golds_for
    from comptail.eval.scoring import extract_final_answer, is_correct

    # A dead provider silently reads as an empty result set, so prove search works before the load.
    provider = load_provider()
    preflight(provider)

    level = EFFORT_LEVELS[effort]
    backend = load_backend(
        "vllm", model=model, chat=True, enable_thinking=level.enable_thinking,
        system=SEARCH_SYSTEM, thinking_token_budget=level.thinking_token_budget,
        seed=seed, gpu_memory_utilization=gpu_mem,
    )
    labels = [depth_label(n_hops_of(it), depth) for it in items]
    episodes = [
        new_episode(
            question_for(it, w), golds_for(it, w), system=SEARCH_SYSTEM,
            instruction=level.instruction, thinking_token_budget=level.thinking_token_budget,
            # One search turn per relation this truncation composes, plus a forced-answer round.
            max_turns=hop_depth(it, w) + 1,
        )
        for it, w in zip(items, labels, strict=True)
    ]
    run_episodes(
        episodes, backend, provider, max_new_tokens=level.max_new_tokens,
        top_k=top_k, concurrency=concurrency,
    )
    return [
        DepthResult(
            item_id=it.item_id, dataset=it.dataset, condition=OPEN_BOOK,
            depth=depth, n_hops=n_hops_of(it),
            correct=is_correct(extract_final_answer(ep.answer_text), golds_for(it, w)),
            model=model, effort=effort,
            n_gen_tokens=ep.n_gen_tokens, n_thinking_tokens=ep.n_thinking_tokens,
            source=GENERATED,
        )
        for it, w, ep in zip(items, labels, episodes, strict=True)
    ]


# --- one depth, adopted where it can be ----------------------------------------
def run_depth(
    split: str,
    model: str,
    effort: str,
    depth: int,
    *,
    condition: str = CLOSED_BOOK,
    limit: int | None = None,
    generate: bool = False,
    regenerate: bool = False,
    gpu_mem: float = 0.90,
    seed: int = 0,
    top_k: int = config.SEARCH_TOP_K,
    concurrency: int = 8,
    root: Path | str | None = None,
) -> list[DepthResult]:
    """Freeze one truncation depth of one rung, adopting the rung's own generations when it has
    them.
    """
    items = load_split_items(split)
    if limit is not None:
        items = items[:limit]
    n_hops = n_hops_of(items[0])
    item_depths(items[0])  # proves this schema asks the whole truncation ladder
    if not 1 <= depth <= n_hops:
        raise SystemExit(f"{split} is {n_hops}-hop, so depth {depth} does not exist")

    results: list[DepthResult] | None = None
    if not regenerate:
        try:
            results = adopt(split, model, effort, depth, condition=condition, root=root)
            if limit is not None:
                keep = {it.item_id for it in items}
                results = [r for r in results if r.item_id in keep]
            print(f"[{split}] depth {depth}/{n_hops} adopted from the {effort} run")
        except (FileNotFoundError, ValueError) as exc:
            if not generate:
                # Generation is opt-in, or a stray login-node run silently commits a GPU sweep.
                raise SystemExit(
                    f"cannot adopt depth {depth} of {split}/{effort}: {exc}\n"
                    "Pass --generate to ask the model for this depth instead."
                ) from exc
            print(f"[{split}] cannot adopt depth {depth} ({exc}) -> generating")

    if results is None:
        usable = [it for it in items if it.has_subquestions()]
        if dropped := len(items) - len(usable):
            logger.warning("skipping %d/%d items lacking sub-questions", dropped, len(items))
        if condition == OPEN_BOOK:
            results = _generate_open(
                usable, depth, effort=effort, model=model, gpu_mem=gpu_mem, seed=seed,
                top_k=top_k, concurrency=concurrency,
            )
        else:
            results = _generate_closed(
                usable, depth, effort=effort, model=model, gpu_mem=gpu_mem, seed=seed
            )

    out = depth_results_path(
        split, model, effort, depth, condition=condition, create=True, root=root
    )
    dump_depth_results(results, out)
    acc = sum(r.correct for r in results) / len(results) if results else float("nan")
    level = EFFORT_LEVELS[effort]
    # Written strictly last, so its presence is what a completeness check gates on.
    (out.parent / "run_meta.json").write_text(
        json.dumps(
            {
                # This sidecar key stays "dataset" — it mirrors already-written run_meta.json files.
                "dataset": split, "model": model, "effort": effort, "condition": condition,
                "depth": depth, "n_hops": n_hops, "label": depth_label(n_hops, depth),
                "source": results[0].source if results else GENERATED,
                "thinking_token_budget": level.thinking_token_budget,
                "max_new_tokens": level.max_new_tokens,
                "seed": seed, "n_items": len(results), "acc": acc,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[{split}] depth {depth}/{n_hops}  n={len(results)}  acc={acc:.3f} -> {out}")
    return results


# --- the sbatch chain ----------------------------------------------------------
SLURM_FILE = "scripts/run_depth_sweep.slurm"


def sbatch_chain(
    split: str,
    model: str,
    to_depth: int,
    *,
    condition: str = CLOSED_BOOK,
    efforts: Sequence[str] = DEPTH_EFFORTS,
    from_depth: int = 1,
    seed: int = 0,
    prev: str = "$PREV",
) -> list[list[str]]:
    """One `sbatch` argv per depth, each array task chained to its OWN counterpart in the depth
    below.
    """
    cmds = []
    for depth in range(from_depth, to_depth + 1):
        args = ["sbatch", f"--array=0-{len(efforts) - 1}"]
        if depth > from_depth:
            # `aftercorr` pairs task i with task i, so the rungs stay parallel while the depths
            # within one rung stay strictly sequential — `afterok` would serialize everything.
            args.append(f"--dependency=aftercorr:{prev}")
        args += [
            # `:`-joined because sbatch splits --export on commas and a shell would split on
            # spaces, so neither can separate the rung list.
            f"--export=ALL,DEPTH={depth},CONDITION={condition},EFFORTS={':'.join(efforts)}",
            SLURM_FILE, split, model, str(seed),
        ]
        cmds.append(args)
    return cmds


def _submit(cmds: list[list[str]]) -> None:
    """Run the chain for real, threading each job id into the next `--dependency`."""
    prev: str | None = None
    for args in cmds:
        argv = [a.replace("$PREV", prev) if prev else a for a in args]
        out = subprocess.run(argv, check=True, capture_output=True, text=True).stdout.strip()
        # sbatch prints "Submitted batch job <id>".
        prev = out.rsplit(maxsplit=1)[-1]
        print(f"{out}  ({' '.join(argv[1:4])})")


# --- CLI -----------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _common(p):
        p.add_argument(
            "--split", choices=[*SPLITS, *CHAIN_SPLITS, *GRAPH_SPLITS], required=True
        )
        p.add_argument("--model", default="Qwen/Qwen3.5-9B")
        p.add_argument("--condition", choices=[CLOSED_BOOK, OPEN_BOOK], default=CLOSED_BOOK)
        p.add_argument("--seed", type=int, default=0)
        return p

    p_run = _common(sub.add_parser("run", help="freeze one truncation depth of one rung"))
    p_run.add_argument("--effort", choices=list(EFFORT_LEVELS), required=True)
    p_run.add_argument("--depth", type=int, required=True, help="truncation length, 1..n_hops")
    p_run.add_argument("--limit", type=int, default=None, help="cap items (smoke test)")
    p_run.add_argument(
        "--generate", action="store_true",
        help="ask the model when this depth cannot be adopted (off by default, since that "
        "commits GPU time; without it an unadoptable depth is an error)",
    )
    p_run.add_argument(
        "--regenerate", action="store_true",
        help="ask the model again rather than adopting the rung's own generations",
    )
    p_run.add_argument("--gpu-mem", type=float, default=0.90)
    p_run.add_argument("--top-k", type=int, default=config.SEARCH_TOP_K)
    p_run.add_argument("--search-concurrency", type=int, default=8)

    p_sub = _common(sub.add_parser("submit", help="print (or run) the chained sbatch ladder"))
    p_sub.add_argument("--to-depth", type=int, required=True, help="deepest truncation to queue")
    p_sub.add_argument("--from-depth", type=int, default=1)
    p_sub.add_argument("--efforts", nargs="+", default=list(DEPTH_EFFORTS))
    p_sub.add_argument("--run", action="store_true", help="submit instead of printing")

    args = ap.parse_args()

    if args.cmd == "run":
        run_depth(
            args.split, args.model, args.effort, args.depth,
            condition=args.condition, limit=args.limit,
            generate=args.generate or args.regenerate, regenerate=args.regenerate,
            gpu_mem=args.gpu_mem, seed=args.seed,
            top_k=args.top_k, concurrency=args.search_concurrency,
        )
        return

    cmds = sbatch_chain(
        args.split, args.model, args.to_depth, condition=args.condition,
        efforts=args.efforts, from_depth=args.from_depth, seed=args.seed,
    )
    if args.run:
        _submit(cmds)
        return
    print("# submit in order, capturing each job id as PREV:")
    for cmd in cmds:
        print(" ".join(cmd))
    print(f"\n# {len(cmds)} depths x {len(args.efforts)} rungs, "
          f"the rungs parallel and the depths chained per rung", file=sys.stderr)


if __name__ == "__main__":
    main()
