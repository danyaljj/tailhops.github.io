"""Diversity-covering selection over ranked skeletons, since top-k on any scalar returns near
duplicates.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from comptail.data.relgraph import Signature

# How much of the kernel each channel carries, summing to 1 so a similarity is a share.
W_HEAD, W_TAIL, W_RELS, W_SHAPE = 0.35, 0.35, 0.20, 0.10
# How hard a candidate is penalized for resembling one already chosen, in quality units.
DEFAULT_LAMBDA = 0.7
# Rows ranked into the pool the kernel is built over, per row finally selected.
POOL_PER_PICK = 20


@dataclass(frozen=True)
class Shape:
    """Everything the kernel reads about one candidate, derived once per row."""

    pids: tuple[str, ...]
    head: dict[str, float]
    tail: dict[str, float]
    n_hops: int
    terminal_literal: bool


def _unit(counts: dict[str, int]) -> dict[str, float]:
    """One class signature as an L2-normalized vector, so a cosine is a plain dot product."""
    norm = math.sqrt(sum(float(v) * v for v in counts.values()))
    return {k: v / norm for k, v in counts.items()} if norm else {}


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    """The dot product of two already-normalized signatures, iterating the shorter one."""
    if not a or not b:
        return 0.0
    if len(b) < len(a):
        a, b = b, a
    return sum(v * b[k] for k, v in a.items() if k in b)


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


def shape_of(pids: Sequence[str], subj_sigs: Signature, obj_sigs: Signature, *,
             terminal_literal: bool = False) -> Shape:
    """One candidate's kernel inputs, read off the signatures relgraph already measured."""
    return Shape(
        pids=tuple(pids),
        head=_unit(subj_sigs.get(pids[0], {})),
        tail=_unit(obj_sigs.get(pids[-1], {})),
        n_hops=len(pids),
        terminal_literal=terminal_literal,
    )


def similarity(a: Shape, b: Shape) -> float:
    """How nearly two candidates are the same question, which a scalar ranking cannot see."""
    same_shape = float(a.n_hops == b.n_hops and a.terminal_literal == b.terminal_literal)
    return (W_HEAD * _cosine(a.head, b.head)
            + W_TAIL * _cosine(a.tail, b.tail)
            + W_RELS * _jaccard(frozenset(a.pids), frozenset(b.pids))
            + W_SHAPE * same_shape)


def kernel(shapes: Sequence[Shape]) -> np.ndarray:
    """The full pairwise similarity matrix, which is why the pool is capped before it is built."""
    n = len(shapes)
    out = np.zeros((n, n), dtype=float)
    for i in range(n):
        out[i, i] = 1.0
        for j in range(i + 1, n):
            out[i, j] = out[j, i] = similarity(shapes[i], shapes[j])
    return out


def normalized_quality(values: Sequence[float]) -> np.ndarray:
    """Scores onto [0, 1] in log space, so lambda trades against a similarity share."""
    logs = np.array([math.log10(max(float(v), 1.0)) for v in values])
    lo, hi = logs.min(initial=0.0), logs.max(initial=0.0)
    return (logs - lo) / (hi - lo) if hi > lo else np.ones_like(logs)


def select(sims: np.ndarray, quality: np.ndarray, k: int,
           lam: float = DEFAULT_LAMBDA) -> list[int]:
    """Greedy maximal-marginal-relevance: the best row first, then whichever best-scoring row least
    resembles anything already taken.
    """
    n = len(quality)
    chosen: list[int] = []
    # The running max similarity to the chosen set, which is what makes this a set function.
    closest = np.zeros(n, dtype=float)
    available = np.ones(n, dtype=bool)
    for _ in range(min(k, n)):
        score = np.where(available, quality - lam * closest, -np.inf)
        pick = int(np.argmax(score))
        chosen.append(pick)
        available[pick] = False
        closest = np.maximum(closest, sims[pick])
    return chosen


def select_rows(rows: Sequence[dict], k: int, subj_sigs: Signature, obj_sigs: Signature, *,
                lam: float = DEFAULT_LAMBDA, score: str = "est_pool") -> list[dict]:
    """`k` skeleton rows spanning the candidate space rather than its highest-scoring corner."""
    pool = list(rows[:max(k * POOL_PER_PICK, k)])
    if len(pool) <= k:
        return pool
    shapes = [shape_of(r["relations"].split(">"), subj_sigs, obj_sigs,
                       terminal_literal=r.get("terminal_literal") == "True")
              for r in pool]
    quality = normalized_quality([r[score] for r in pool])
    return [pool[i] for i in select(kernel(shapes), quality, k, lam)]
