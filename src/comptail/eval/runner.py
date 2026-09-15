"""Run the composed question and every single-hop control for each item, yielding `correct_full` /
`correct_hops` / `correct_prefixes` whatever the chain length.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlparse

from comptail import config
from comptail.data import (
    BASE_SPLITS,
    CHAIN_SPLITS,
    GRAPH_SPLITS,
    SPLITS,
    load_pool_items,
    on_disk_pools,
)
from comptail.data.graphs import (
    edge_labels,
    graph_hop_specs,
    graph_questions,
    is_leg_label,
)
from comptail.data.paths import items_path, out_path_for
from comptail.data.schema import Entity, GraphItem, MultiHopItem, TwoHopItem
from comptail.eval.model import Generation, ModelBackend, load_backend
from comptail.eval.scoring import extract_final_answer, has_closed_trace, is_correct

logger = logging.getLogger(__name__)


class Condition(str, Enum):
    DIRECT = "direct"     # single-pass, no scaffolding — the core condition
    COT = "cot"           # chain-of-thought (H3)
    RETRIEVAL = "retrieval"  # retrieval-augmented (H3)


class EffortLevel(NamedTuple):
    """One rung of the reasoning-effort ladder for chat/thinking models."""

    enable_thinking: bool  # toggles the model's native thinking mode (Qwen <think>)
    max_new_tokens: int    # output cap = thinking budget + room for the visible answer
    instruction: str       # user-message suffix (held constant across thinking rungs)
    # The enforced effort lever: vLLM forces `</think>` at this many tokens (None = the
    # thinking-off `none` rung, which has no forced cutoff because it never thinks at all).
    thinking_token_budget: int | None = None
    # When set, a trace that hits the budget unclosed is continued past this written transition
    # instead of vLLM splicing a raw `</think>` mid-thought (`model.VLLMBackend._chat_soft_budget`,
    # vllm backend only); never shown to the model except through this literal continuation text.
    reasoning_end_str: str | None = None


# The reasoning-effort ladder (low->high) for every in-process thinking model: effort is
# a vLLM-ENFORCED thinking-token budget with the `instruction` held constant across the FOUR
# thinking rungs whose budget is a real number, so an accuracy move among them is attributable to
# spend alone rather than to a reworded prompt. `xhigh` is the one deliberate exception (below).
# A budget-exhausted trace is continued past `_REASONING_END_STR` rather than cut off mid-thought
# (vLLM 0.24.0's own `thinking_token_budget` forcing has no such transition — it masks logits
# straight to the raw `</think>` token, verified against the installed build's
# `v1/sample/thinking_budget_state.py`); the string names no number, so budget stays undisclosed.
_REASONING_END_STR = (
    "\n\nI've reached my time to think about this, so let me answer based on my reasoning "
    "so far.\n"
)
_ANSWER_TAIL = (
    " then end your reply with the final answer on its own line in the form "
    "'Answer: <answer>'."
)
_INSTRUCTION = " Think about it," + _ANSWER_TAIL
# `xhigh`'s cap tried genuinely unlimited (model's context window minus a prompt buffer) and it
# crashed a multi-turn search episode: a 6-hop composed question gets `hop_depth + 1 = 7` turns,
# and 7 turns each free to spend near the ceiling blew past the 32,768-token context well before
# the episode finished, which vLLM raises as a hard `VLLMValidationError`, not a graceful
# truncation (measured on `article_author_birth_capital_government_father_occupation`, 2026-08-21).
# A follow-up disclosed the real cap to the model instead of forcing an early `</think>` (a `-1`
# "unlimited" thinking budget), but `max_new_tokens` still hard-stops the raw token stream at the
# same place regardless — so the cutoff was never actually unlimited, just relocated from the
# reasoning parser to the length cap, with no headroom reserved for the answer once thinking ran
# the cap out. `xhigh` is now an enforced rung like the other three, just the biggest one.
_XHIGH_MAX_NEW_TOKENS = 16640
EFFORT_LEVELS: dict[str, EffortLevel] = {
    "none": EffortLevel(
        False, 64, " Reply with only the short final answer, nothing else.", None
    ),
    # Binary native thinking toggle for models without a trained effort dial. There is no
    # thinking-token budget or forced transition; max_new_tokens is only a generation guard.
    "thinking": EffortLevel(True, 65536, _INSTRUCTION),
    "low": EffortLevel(True, 1280, _INSTRUCTION, 1024, _REASONING_END_STR),
    "medium": EffortLevel(True, 4352, _INSTRUCTION, 4096, _REASONING_END_STR),
    "high": EffortLevel(True, 8448, _INSTRUCTION, 8192, _REASONING_END_STR),
    "xhigh": EffortLevel(
        True, _XHIGH_MAX_NEW_TOKENS, _INSTRUCTION, _XHIGH_MAX_NEW_TOKENS - 256, _REASONING_END_STR
    ),
}

# Native-effort models set reasoning depth in their chat template, without a thinking-token budget.
NATIVE_EFFORTS = ("none", "low", "medium", "xhigh")
NATIVE_MAX_NEW_TOKENS = 65536


def native_effort_model(model: str) -> bool:
    """Whether the model has the Qwen3.8 native effort dial."""
    return "qwen3.8" in model.lower() or "qwen3_8" in model.lower()


def effort_level(effort: str, *, native: bool = False) -> EffortLevel:
    """Resolve either the enforced budget ladder or the model's native effort ladder."""
    if native:
        if effort not in NATIVE_EFFORTS:
            raise ValueError(f"native effort {effort!r} unsupported; choose from {NATIVE_EFFORTS}")
        return EffortLevel(
            effort != "none", NATIVE_MAX_NEW_TOKENS if effort != "none" else 64,
            _INSTRUCTION if effort != "none" else EFFORT_LEVELS["none"].instruction,
        )
    return EFFORT_LEVELS[effort]


# System prompt for the chat/reasoning path; the per-level suffix lives in EffortLevel.instruction.
REASONING_SYSTEM = (
    "You are a helpful assistant. Answer each question with a short, factual answer."
)


@dataclass
class ItemResult:
    item_id: str
    dataset: str
    condition: str
    # The whole composed chain, whatever its length.
    correct_full: bool
    # Every single-hop control in chain order, one per hop.
    correct_hops: tuple[bool, ...]
    # Intermediate prefixes, empty for a 2-hop item, which has no composition step to isolate.
    correct_prefixes: tuple[bool, ...] = ()
    # optional confidence signals from token logprobs for the calibration diagnostic
    conf_full: float | None = None
    # provenance for multi-model / multi-effort sweeps
    model: str = ""
    effort: str | None = None

    def __post_init__(self) -> None:
        if not self.correct_hops:
            raise ValueError(f"{self.item_id}: correct_hops must hold one entry per hop")
        self.correct_hops = tuple(self.correct_hops)
        self.correct_prefixes = tuple(self.correct_prefixes)

    @property
    def n_hops(self) -> int:
        return len(self.correct_hops)


@dataclass
class SearchCall:
    """One search the model issued during a hop, recorded for the leakage diagnostic."""

    turn: int
    query: str
    results: tuple[dict[str, str], ...] = ()  # title/snippet/link per hit
    # Did a gold surface form appear in the retrieved text — i.e. could the answer be read off?
    gold_in_snippets: bool = False
    ok: bool = True       # False when the emitted call could not be parsed


@dataclass
class HopTrace:
    """The full model output for one hop, kept for inspection (not scoring)."""

    which: str            # FULL_HOP | a hop letter ("a", "b", ...) | a prefix ("p2", ...)
    question: str
    gold: str             # primary gold surface form (bridge for hop A, else answer)
    text: str             # raw generation, incl. the <think> trace
    extracted: str        # extract_final_answer(text) — what was scored
    correct: bool
    # The token account, summed over every turn so it means the same thing in both conditions.
    n_gen_tokens: int          # total generated, thinking trace included
    n_thinking_tokens: int     # of which inside the trace — what the effort budget charges for
    trace_closed: bool    # </think> seen -> finished thinking before the cap
    n_turns: int = 1      # generation rounds, >1 only in the agentic retrieval condition
    # Populated only by the agentic retrieval condition; empty for every single-pass run.
    searches: list[SearchCall] = field(default_factory=list)
    # The last turn alone, so a reader can score the answer without seeing the retrieved snippets.
    final_text: str = ""


@dataclass
class ItemTrace:
    item_id: str
    dataset: str
    model: str
    effort: str | None
    hops: list[HopTrace]


# Few-shot exemplars for the DIRECT condition, kept entity-disjoint from the eval sets
# so a base (non-instruction-tuned) model is framed by the Q/A pattern without answer leakage.
_SHOTS_FULL: tuple[tuple[str, str], ...] = (
    ("Who directed the film in which Leonardo DiCaprio played Jack Dawson?", "James Cameron"),
    ("What is the capital of the country where the Eiffel Tower is located?", "Paris"),
    ("Who wrote the novel that the film Blade Runner is based on?", "Philip K. Dick"),
    ("In which city was the composer of the Ninth Symphony born?", "Bonn"),
)
_SHOTS_SINGLE: tuple[tuple[str, str], ...] = (
    ("director of Jurassic Park?", "Steven Spielberg"),
    ("capital of Italy?", "Rome"),
    ("author of Hamlet?", "William Shakespeare"),
    ("country of Mount Kilimanjaro?", "Tanzania"),
)

_HEADER = "Answer each question with a short, factual answer.\n\n"


# The composed question's label, one name for the whole chain whatever its length.
FULL_HOP = "full"

AnyItem = TwoHopItem | MultiHopItem | GraphItem


def n_hops_of(item: AnyItem) -> int:
    return item.n_hops if isinstance(item, MultiHopItem | GraphItem) else 2


def _nodes(item: AnyItem) -> tuple[Entity, ...]:
    """Head, bridge(s) and answer in chain order, for any item type."""
    return item.nodes if isinstance(item, MultiHopItem | GraphItem) else item.entities()


def _sub_questions(item: AnyItem) -> tuple[str | None, ...]:
    if isinstance(item, MultiHopItem | GraphItem):
        return item.sub_questions
    return (item.sub_q_a, item.sub_q_b)


def _prefix_questions(item: AnyItem) -> tuple[str, ...]:
    """A chain's intermediate prefixes, or a parallel item's legs, both held as one fact each."""
    if isinstance(item, GraphItem):
        return item.leg_questions
    return item.prefix_questions if isinstance(item, MultiHopItem) else ()


def hop_specs(item: AnyItem) -> tuple[tuple[str, int], ...]:
    """Every question asked of one item as (label, index of the node it is scored against)."""
    # A parallel item's edges are a DAG, so it carries its own table rather than a positional one.
    if isinstance(item, GraphItem):
        return graph_hop_specs(item)
    nodes = _nodes(item)
    specs = [(FULL_HOP, len(nodes) - 1)]
    specs += [(chr(ord("a") + i), i + 1) for i in range(n_hops_of(item))]
    # A prefix of length k stops at node k, so hop k+1 is the step it leaves out.
    specs += [(f"p{k}", k) for k in range(2, 2 + len(_prefix_questions(item)))]
    return tuple(specs)


def hops_for(item: AnyItem) -> tuple[str, ...]:
    """Every label asked of one item: the composed question, each hop, then each prefix."""
    return tuple(label for label, _ in hop_specs(item))


def hop_depth(item: AnyItem, which: str) -> int:
    """How many relations `which`'s own question composes, i.e. how many search turns it needs."""
    if which == FULL_HOP:
        return n_hops_of(item)
    if isinstance(item, GraphItem) and is_leg_label(which):
        start, stop = item.leg_spans[int(which[1:]) - 1]
        return stop - start
    if not isinstance(item, GraphItem) and is_leg_label(which):
        return int(which[1:])
    return 1


def golds_for(item: AnyItem, which: str) -> tuple[str, ...]:
    """Hop `i` is scored against node `i+1`; the composed question and prefix `pk` against their
    own terminal node.
    """
    nodes = _nodes(item)
    for label, idx in hop_specs(item):
        if label == which:
            return nodes[idx].surface_forms()
    raise ValueError(f"which must be one of {hops_for(item)}, got {which!r}")


def question_for(item: AnyItem, which: str) -> str:
    # A parallel item's labels index a DAG, so they are looked up rather than parsed positionally.
    if isinstance(item, GraphItem):
        questions = graph_questions(item)
        if which not in questions:
            raise ValueError(f"which must be one of {hops_for(item)}, got {which!r}")
        return questions[which]
    if which == FULL_HOP:
        return item.question
    if is_leg_label(which):
        prefixes = _prefix_questions(item)
        k = int(which[1:])
        if not 0 <= k - 2 < len(prefixes):
            raise ValueError(f"which must be one of {hops_for(item)}, got {which!r}")
        return prefixes[k - 2]
    subs = _sub_questions(item)
    i = ord(which) - ord("a") if len(which) == 1 and which.isalpha() else -1
    if not 0 <= i < len(subs):
        labels = "/".join(repr(w) for w in hops_for(item))
        raise ValueError(f"which must be one of {labels}, got {which!r}")
    if subs[i] is None:
        raise ValueError(f"item {item.item_id} has no sub-question {which!r}")
    return subs[i]  # type: ignore[return-value]


def asks_composed(item: AnyItem, which: str) -> bool:
    """Whether a label asks a composed question, so it takes the multi-fact exemplars."""
    if which == FULL_HOP:
        return True
    # A parallel item's leg controls and combination are composed too; a chain's prefixes stay on
    # the single-fact shots so every prompt already on disk is byte-unchanged.
    if isinstance(item, GraphItem):
        return is_leg_label(which) or which == edge_labels(item)[-1]
    return False


def build_prompt(item: AnyItem, which: str, condition: Condition) -> str:
    """Construct the DIRECT few-shot prompt for the composed question or one single-hop control."""
    if condition is not Condition.DIRECT:
        raise NotImplementedError(f"{condition.value} prompts not yet implemented (H3)")
    shots = _SHOTS_FULL if asks_composed(item, which) else _SHOTS_SINGLE
    question = question_for(item, which)
    lines = [_HEADER]
    for q, a in shots:
        lines.append(f"Question: {q}\nAnswer: {a}\n\n")
    lines.append(f"Question: {question}\nAnswer:")
    return "".join(lines)


def build_chat_prompt(item: AnyItem, which: str, effort: str) -> str:
    """User-message text for the chat/reasoning path; the backend supplies the system prompt and
    chat
    template.
    """
    question = question_for(item, which)
    return f"{question}{EFFORT_LEVELS[effort].instruction}"


def _mean_logprob(gen: Generation) -> float | None:
    lps = gen.token_logprobs
    return sum(lps) / len(lps) if lps else None


def evaluate_item(
    item: AnyItem,
    backend: ModelBackend,
    condition: Condition = Condition.DIRECT,
) -> ItemResult:
    """Evaluate one item across the composed question and every single-hop control."""
    gens = [backend.generate(build_prompt(item, w, condition)) for w in hops_for(item)]
    return score_item(item, condition, *gens)


def score_item(
    item: AnyItem,
    condition: Condition,
    gen_full: Generation,
    *hop_gens: Generation,
    reasoning: bool = False,
    model: str = "",
    effort: str | None = None,
) -> ItemResult:
    """Assemble one `ItemResult` from the composed generation plus one per hop, extracting the final
    answer in `reasoning` mode.
    """
    pick = extract_final_answer if reasoning else (lambda t: t)
    nodes = _nodes(item)
    scored = {
        label: is_correct(pick(gen.text), nodes[idx].surface_forms())
        for (label, idx), gen in zip(hop_specs(item), (gen_full, *hop_gens), strict=True)
    }
    correct_hops = tuple(
        v for k, v in scored.items() if k != FULL_HOP and not is_leg_label(k)
    )
    correct_prefixes = tuple(v for k, v in scored.items() if is_leg_label(k))
    return ItemResult(
        item_id=item.item_id,
        dataset=item.dataset,
        condition=condition.value,
        correct_full=scored[FULL_HOP],
        correct_hops=correct_hops,
        correct_prefixes=correct_prefixes,
        conf_full=_mean_logprob(gen_full),
        model=model,
        effort=effort,
    )


def item_trace(
    item: AnyItem,
    gen_full: Generation,
    *hop_gens: Generation,
    reasoning: bool,
    model: str,
    effort: str | None,
) -> ItemTrace:
    """Bundle one item's raw generations, one per hop label, into an `ItemTrace`."""
    pick = extract_final_answer if reasoning else (lambda t: t)
    specs = [
        (which, gen, golds_for(item, which))
        for which, gen in zip(hops_for(item), (gen_full, *hop_gens), strict=True)
    ]
    hops = [
        HopTrace(
            which=which,
            question=question_for(item, which),
            gold=golds[0] if golds else "",
            # Prefer the gateway's reasoning summary, else the raw generation.
            text=gen.reasoning_summary if gen.reasoning_summary is not None else gen.text,
            extracted=pick(gen.text),
            correct=is_correct(pick(gen.text), golds),
            # Both halves of the account, so a single-pass run is comparable to a search episode.
            n_gen_tokens=gen.n_generated,
            n_thinking_tokens=gen.n_thinking,
            # Did it finish reasoning within budget? A "length" finish mirrors an unclosed trace.
            trace_closed=(
                gen.finish_reason != "length"
                if gen.finish_reason is not None
                else has_closed_trace(gen.text)
            ),
        )
        for which, gen, golds in specs
    ]
    return ItemTrace(
        item_id=item.item_id, dataset=item.dataset, model=model, effort=effort, hops=hops
    )


def run_eval(
    items: Sequence[AnyItem],
    backend: ModelBackend,
    condition: Condition = Condition.DIRECT,
    *,
    effort: str | None = None,
    model: str = "",
    max_new_tokens: int = 32,
    out_path: str | Path | None = None,
    traces_path: str | Path | None = None,
) -> list[ItemResult]:
    """Evaluate a whole split in one batched pass, skipping items without both single-hop
    controls and optionally freezing results to `out_path` and raw generations to `traces_path`.
    """
    reasoning = effort is not None
    if reasoning:
        if native_effort_model(model):
            effort_level(effort, native=True)
        elif effort not in EFFORT_LEVELS:
            raise ValueError(f"unknown effort {effort!r}; choose from {list(EFFORT_LEVELS)}")
        max_new_tokens = effort_level(effort, native=native_effort_model(model)).max_new_tokens
        condition = Condition.DIRECT if effort == "none" else Condition.COT

    usable = [it for it in items if it.has_subquestions()]
    dropped = len(items) - len(usable)
    if dropped:
        logger.warning("skipping %d/%d items lacking sub-questions", dropped, len(items))

    # Generations per item: the composed question plus one control per hop, uniform across a
    # split because every item shares its schema's hop count.
    n_gen = len(hops_for(usable[0])) if usable else 3

    prompts: list[str] = []
    for it in usable:
        for which in hops_for(it):
            prompts.append(
                build_chat_prompt(it, which, effort)  # type: ignore[arg-type]
                if reasoning
                else build_prompt(it, which, condition)
            )

    # API backends stream so a mid-run crash keeps every item already paid for; vLLM
    # falls back to the one-shot batch path.
    if hasattr(backend, "generate_iter"):
        return _run_streaming(
            backend, usable, prompts, condition,
            reasoning=reasoning, model=model, effort=effort,
            max_new_tokens=max_new_tokens, out_path=out_path, traces_path=traces_path,
        )

    gens = backend.generate_many(prompts, max_new_tokens=max_new_tokens)

    results = [
        score_item(
            it,
            condition,
            *gens[n_gen * i : n_gen * (i + 1)],
            reasoning=reasoning,
            model=model,
            effort=effort,
        )
        for i, it in enumerate(usable)
    ]

    if out_path is not None:
        from comptail.eval.io import dump_results

        dump_results(results, out_path)

    if traces_path is not None:
        from comptail.eval.io import dump_traces

        traces = [
            item_trace(
                it, *gens[n_gen * i : n_gen * (i + 1)],
                reasoning=reasoning, model=model, effort=effort,
            )
            for i, it in enumerate(usable)
        ]
        dump_traces(traces, traces_path)
    return results


def _run_streaming(
    backend,
    usable: list,
    prompts: list[str],
    condition: Condition,
    *,
    reasoning: bool,
    model: str,
    effort: str | None,
    max_new_tokens: int,
    out_path: str | Path | None,
    traces_path: str | Path | None,
) -> list[ItemResult]:
    """Consume `backend.generate_iter`, scoring + persisting each item as its three generations
    complete.
    """
    import json

    from tqdm import tqdm

    from comptail.eval.io import result_to_dict, trace_to_dict

    n_items = len(usable)
    n_gen = len(hops_for(usable[0])) if usable else 3
    gens: list = [None] * (n_gen * n_items)
    remaining = [n_gen] * n_items                  # generations still pending per item
    results: list[ItemResult | None] = [None] * n_items

    def _open(p):
        p = Path(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p.open("w", encoding="utf-8")

    out_fh = _open(out_path) if out_path is not None else None
    traces_fh = _open(traces_path) if traces_path is not None else None
    try:
        for idx, gen in tqdm(
            backend.generate_iter(prompts, max_new_tokens=max_new_tokens),
            total=len(prompts), desc="gateway", unit="req",
        ):
            gens[idx] = gen
            i = idx // n_gen
            remaining[i] -= 1
            if remaining[i]:
                continue
            # Every hop for item i is in — score and flush it now.
            it = usable[i]
            item_gens = gens[n_gen * i : n_gen * (i + 1)]
            results[i] = score_item(
                it, condition, *item_gens,
                reasoning=reasoning, model=model, effort=effort,
            )
            if out_fh is not None:
                out_fh.write(json.dumps(result_to_dict(results[i]), ensure_ascii=False) + "\n")
                out_fh.flush()
            if traces_fh is not None:
                trace = item_trace(
                    it, *item_gens, reasoning=reasoning, model=model, effort=effort,
                )
                traces_fh.write(json.dumps(trace_to_dict(trace), ensure_ascii=False) + "\n")
                traces_fh.flush()
    finally:
        if out_fh is not None:
            out_fh.close()
        if traces_fh is not None:
            traces_fh.close()
    return [r for r in results if r is not None]


# --- CLI -----------------------------------------------------------------------
REASONING_MODEL_DEFAULT = "Qwen/Qwen3.5-9B"
# Every in-process thinking model reaches the rungs through the same `EFFORT_LEVELS` budget.
REASONING_MODEL_QWEN3 = "Qwen/Qwen3-8B"


# Server-side OpenAI `reasoning_effort` values, distinct from the in-process `EFFORT_LEVELS`
# ladder. Not every model accepts every value here — gpt-5-mini/nano use "minimal" as their
# lowest rung, gpt-5.6-sol rejects "minimal" and uses "none" instead (400 from the gateway,
# discovered 2026-09-10 after a whole "minimal" rung silently recorded as empty completions —
# see CLAUDE.md's fail-soft gateway note). The full set is listed so `--reasoning-effort all`
# can still be overridden per rung by the caller; a model that rejects a value fails loudly per
# request rather than being pre-validated here.
OPENAI_REASONING_EFFORTS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]


def load_split_items(split: str) -> list[AnyItem]:
    """Load a split's frozen items as whichever type its slug declares."""
    return load_pool_items(split, items_path(split))


def _summary(results) -> str:
    n = len(results)
    if not n:
        return "no items"
    acc = lambda f: sum(f(r) for r in results) / n  # noqa: E731
    n_hops = max(r.n_hops for r in results)
    per_hop = "  ".join(
        f"acc_{chr(ord('A') + h)}={acc(lambda r, h=h: r.correct_hops[h]):.3f}"
        for h in range(n_hops)
    )
    return f"n={n}  acc_{n_hops}hop={acc(lambda r: r.correct_full):.3f}  {per_hop}"



def run_one(
    split: str,
    backend,
    condition: Condition,
    limit: int | None,
    max_new: int,
    *,
    effort: str | None = None,
    model: str = "",
    save_traces: bool = True,
    out_path: Path | None = None,
    traces_path: Path | None = None,
    meta: dict | None = None,
    item_ids: set[str] | None = None,
) -> None:
    items = load_split_items(split)
    if item_ids is not None:
        items = [it for it in items if it.item_id in item_ids]
    if limit is not None:
        items = items[:limit]
    # Callers pass the destination; fall back to the flat legacy path for the base greedy run.
    if out_path is None:
        out_path = out_path_for(split, "vllm", model, None)
    print(f"[{split}] evaluating {len(items)} items -> {out_path}")
    if traces_path is not None:
        print(f"[{split}] caching reasoning traces -> {traces_path}")
    results = run_eval(
        items,
        backend,
        condition,
        effort=effort,
        model=model,
        max_new_tokens=max_new,
        out_path=out_path,
        traces_path=traces_path,
    )
    if meta is not None:
        # The sidecar's own key stays "dataset" — it mirrors already-written run_meta.json files.
        sidecar = {**meta, "dataset": split, "n_items": len(results),
                   "timestamp": datetime.now(timezone.utc).isoformat()}
        (out_path.parent / "run_meta.json").write_text(
            json.dumps(sidecar, indent=2), encoding="utf-8"
        )
    print(f"[{split}] {_summary(results)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--split",
        nargs="+",
        # A webapp-built split never joins the registry, so the choice set is unioned against
        # what is actually on disk (`item_kind` already sniffs either kind correctly).
        choices=sorted({*SPLITS, *CHAIN_SPLITS, *GRAPH_SPLITS, *on_disk_pools()}) + ["all"],
        default=["all"],
        help="one or more splits, run in-process under a single model load, or 'all'",
    )
    ap.add_argument("--backend", choices=["vllm", "transformers", "openai", "workers-ai"], default="vllm")
    ap.add_argument(
        "--model",
        default=None,
        help="model id. in-process: HF id (defaults to base OLMo, or "
        f"{REASONING_MODEL_DEFAULT} with --effort; any thinking model, e.g. "
        f"{REASONING_MODEL_QWEN3}, sweeps the same enforced thinking-token budgets). "
        "openai: gateway model id (defaults to config.GATEWAY_MODEL).",
    )
    ap.add_argument(
        "--effort",
        choices=list(EFFORT_LEVELS),
        default=None,
        help="in-process reasoning-effort level (enables chat/thinking mode). The "
        "lever is an enforced thinking-token budget (vLLM forces </think> at the "
        "rung's budget); higher rungs allow more thinking tokens.",
    )
    ap.add_argument(
        "--base-url", default=None, help="openai gateway base URL (else config.GATEWAY_BASE_URL)"
    )
    ap.add_argument(
        "--reasoning-effort",
        choices=[*OPENAI_REASONING_EFFORTS, "all"],
        default="all",
        help="openai only: gateway reasoning budget, or 'all' to sweep every budget",
    )
    ap.add_argument("--condition", choices=[c.value for c in Condition], default="direct")
    ap.add_argument("--limit", type=int, default=None, help="cap items per split")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument(
        "--save-traces",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="cache raw <think> traces to traces_*.jsonl (in-process reasoning runs "
        "only; on by default). Use --no-save-traces to skip.",
    )
    ap.add_argument(
        "--seed", type=int, default=None,
        help="decoding seed for the sampled chat/reasoning path (reproducibility)",
    )
    ap.add_argument(
        "--gpu-mem", type=float, default=0.90, help="vLLM gpu_memory_utilization (vllm only)"
    )
    ap.add_argument(
        "--tensor-parallel-size", type=int, default=1,
        help="number of GPUs sharding one vLLM model (vllm only)",
    )
    ap.add_argument(
        "--item-ids-file", default=None,
        help="json list of item_ids to restrict a split to (a fixed random sample), applied "
        "before --limit",
    )
    ap.add_argument(
        "--out-root", default=None,
        help="write under this root instead of the default data/results/ tree, e.g. to keep a "
        "sampled sweep from colliding with a full-split run",
    )
    args = ap.parse_args()

    item_ids: set[str] | None = None
    if args.item_ids_file is not None:
        item_ids = set(json.loads(Path(args.item_ids_file).read_text(encoding="utf-8")))

    condition = Condition(args.condition)
    splits = list(BASE_SPLITS) if "all" in args.split else list(dict.fromkeys(args.split))
    # Declared here because the gateway and in-process branches below both assign them.
    traces_path: Path | None
    meta: dict | None

    # --- gateway path: sweep the OpenAI reasoning budgets ---
    if args.backend in ("openai", "workers-ai"):
        model = args.model or config.GATEWAY_MODEL or config.DEFAULT_MODEL
        base_url = args.base_url or (
            "https://gateway.engineering.jhu.edu/gateway/workers-ai/v1"
            if args.backend == "workers-ai" else config.GATEWAY_BASE_URL
        )
        efforts = (
            OPENAI_REASONING_EFFORTS if args.reasoning_effort == "all"
            else [args.reasoning_effort]
        )
        if args.backend == "workers-ai" and any(e not in ("none", "low", "medium", "xhigh") for e in efforts):
            raise ValueError("Workers AI Qwen3.8 efforts are none, low, medium, xhigh")
        host = urlparse(base_url).netloc if base_url else None
        for budget in efforts:
            print(f"== reasoning_effort={budget} ==")
            backend = load_backend(
                args.backend,
                model=model,
                base_url=base_url,
                api_key=config.GATEWAY_API_KEY,
                reasoning_effort=budget,
                max_completion_tokens=config.GATEWAY_MAX_COMPLETION_TOKENS,
                concurrency=config.GATEWAY_CONCURRENCY,
            )
            for name in splits:
                out_path = out_path_for(name, "openai", model, budget, root=args.out_root)
                traces_path = out_path.parent / f"traces_{name}.jsonl"
                meta = {"model": model, "backend": args.backend,
                        "reasoning_effort": budget, "gateway_host": host}
                # effort=None because the gateway's visible content is already the final answer.
                run_one(
                    name, backend, condition, args.limit, args.max_new_tokens,
                    effort=None, model=model, out_path=out_path,
                    traces_path=traces_path, meta=meta, item_ids=item_ids,
                )
        return

    # --- in-process path (vllm / transformers), optionally the local effort ladder ---
    reasoning = args.effort is not None
    model = args.model or (REASONING_MODEL_DEFAULT if reasoning else None)

    backend_kwargs: dict = {}
    if args.backend == "vllm":
        backend_kwargs["gpu_memory_utilization"] = args.gpu_mem
        backend_kwargs["tensor_parallel_size"] = args.tensor_parallel_size
    if model is not None:
        backend_kwargs["model"] = model
    if reasoning:
        native = native_effort_model(model)
        level = effort_level(args.effort, native=native)
        backend_kwargs.update(
            chat=True, enable_thinking=level.enable_thinking, system=REASONING_SYSTEM,
            thinking_token_budget=level.thinking_token_budget, seed=args.seed,
        )
        if native and level.enable_thinking:
            backend_kwargs["reasoning_effort"] = args.effort
        if args.backend == "vllm":
            # Only the vllm backend implements the soft-continuation path at all.
            backend_kwargs["reasoning_end_str"] = level.reasoning_end_str

    backend = load_backend(args.backend, **backend_kwargs)
    for name in splits:
        # Reasoning runs land in the results/{model}/{split}/{effort}/ tree; base runs stay flat.
        out_path = out_path_for(name, args.backend, model or "", args.effort, root=args.out_root)
        traces_path = None
        meta = None
        if reasoning:
            if args.save_traces:
                traces_path = out_path.parent / f"traces_{name}.jsonl"
            lever = (
                "native_reasoning_effort" if native and level.enable_thinking
                else "thinking_token_budget" if level.thinking_token_budget is not None
                else "thinking_on" if level.enable_thinking else "thinking_off"
            )
            meta = {
                "model": model, "effort": args.effort,
                "backend": args.backend, "seed": args.seed,
                # How hard this rung pushed, recorded so a frozen run is self-describing.
                "effort_lever": lever,
                "reasoning_effort": args.effort if native and level.enable_thinking else None,
                "thinking_token_budget": level.thinking_token_budget,
                "max_new_tokens": level.max_new_tokens,
                # Recorded for reproducibility only; never sent to the model except as the
                # literal continuation text of a trace that hit the budget unclosed.
                "reasoning_end_str": (
                    level.reasoning_end_str if args.backend == "vllm" else None
                ),
            }
        run_one(
            name,
            backend,
            condition,
            args.limit,
            args.max_new_tokens,
            effort=args.effort,
            model=model or "",
            save_traces=args.save_traces,
            out_path=out_path,
            traces_path=traces_path,
            meta=meta,
            item_ids=item_ids,
        )


if __name__ == "__main__":
    main()
