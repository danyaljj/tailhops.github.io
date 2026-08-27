"""The accuracy decay of one chain across its own leading truncations, so a drop reads as the cost
of ADDING a hop rather than as the question being hard.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from comptail.analysis.penalty import PenaltyStats
from comptail.analysis.stats import wilson
from comptail.config import CLOSED_BOOK
from comptail.data.paths import depth_results_path, results_dir
from comptail.eval.depth import ADOPTED, load_depth_results, slice_result
from comptail.eval.io import load_results


@dataclass(frozen=True)
class DepthLadder:
    """One rung's accuracy at every truncation depth, indexed from 1 rather than 0."""

    dataset: str
    model: str
    effort: str
    condition: str
    n_hops: int
    # Per depth 1..n_hops, in order.
    n: tuple[int, ...]
    acc: tuple[float, ...]
    # Per HOP 1..n_hops — the single-hop controls, empty when the rung's own run is unavailable.
    acc_hop: tuple[float, ...] = ()
    # Where each depth's booleans came from, so an adopted ladder is never read as independent.
    source: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.acc) != self.n_hops or len(self.n) != self.n_hops:
            raise ValueError(f"{self.dataset}: a {self.n_hops}-hop ladder needs that many rungs")

    def at(self, depth: int) -> float:
        return self.acc[depth - 1]

    def interval(self, depth: int) -> tuple[float, float]:
        """Wilson bounds on this depth's accuracy."""
        n = self.n[depth - 1]
        _, lo, hi = wilson(round(self.acc[depth - 1] * n), n)
        return lo, hi

    def stats(self, depth: int) -> PenaltyStats:
        """This depth read as its own chain, so `penalty` and `has_headroom` are the repo's own."""
        if not self.acc_hop:
            raise ValueError(f"{self.dataset}: no single-hop controls, so no penalty is defined")
        return PenaltyStats(
            n=self.n[depth - 1],
            acc_full=self.acc[depth - 1],
            acc_hops=self.acc_hop[:depth],
            # A d-hop chain's prefixes are truncations 2..d-1, which is this ladder's own middle.
            acc_prefixes=self.acc[1 : depth - 1],
        )

    @property
    def expected(self) -> tuple[float | None, ...]:
        """Per depth, the prefix below it held as one fact times the hop it adds — None at depth 1,
        which adds nothing.

        At depth 2 this coincides with the full independence product, since the prefix below is
        hop A's own control, which is why `stats(2).penalty_marginal` is None where this is not.
        """
        if not self.acc_hop:
            return (None,) * self.n_hops
        return (None, *(self.acc[d - 2] * self.acc_hop[d - 1] for d in range(2, self.n_hops + 1)))

    @property
    def marginal(self) -> tuple[float | None, ...]:
        """What adding each hop cost beyond what the depth below and that hop alone predict."""
        return tuple(
            None if e is None else a - e for a, e in zip(self.acc, self.expected, strict=True)
        )

    @property
    def product(self) -> tuple[float, ...]:
        """The running full-independence baseline, every hop up to here known separately."""
        out, running = [], 1.0
        for a in self.acc_hop:
            running *= a
            out.append(running)
        return tuple(out)


def _rate(flags: list[bool]) -> float:
    return sum(flags) / len(flags) if flags else float("nan")


def load_depth_ladder(
    dataset: str,
    model: str,
    effort: str,
    *,
    condition: str = CLOSED_BOOK,
    root: Path | str | None = None,
) -> DepthLadder:
    """Read one rung's ladder, preferring the frozen `depth/{d}/` files and falling back to slicing
    the rung's own run, which already asked every truncation.
    """
    run = results_dir(dataset, model, effort, condition=condition, root=root)
    rung_file = run / f"results_{dataset}.jsonl"
    rung = load_results(rung_file) if rung_file.exists() and rung_file.stat().st_size else []

    n_hops = 0
    if rung:
        n_hops = len(rung[0].correct_hops)
    else:
        # No rung file, so the depth files themselves have to say how long the chain is.
        for guess in sorted(
            (p for p in (run / "depth").glob("*") if p.name.isdigit()),
            key=lambda p: int(p.name),
            reverse=True,
        ):
            rows = load_depth_results(guess / f"results_{dataset}.jsonl")
            if rows:
                n_hops = rows[0].n_hops
                break
    if not n_hops:
        raise FileNotFoundError(f"no {condition}/{effort} results for {dataset} under {run}")

    ns, accs, sources = [], [], []
    for depth in range(1, n_hops + 1):
        path = depth_results_path(dataset, model, effort, depth, condition=condition, root=root)
        if path.exists() and path.stat().st_size:
            rows = load_depth_results(path)
            ns.append(len(rows))
            accs.append(_rate([r.correct for r in rows]))
            sources.append(rows[0].source if rows else ADOPTED)
        elif rung:
            ns.append(len(rung))
            accs.append(_rate([slice_result(r, depth) for r in rung]))
            sources.append(ADOPTED)
        else:
            raise FileNotFoundError(f"depth {depth} of {dataset}/{effort} has no results")

    acc_hop = tuple(
        _rate([r.correct_hops[h] for r in rung]) for h in range(n_hops)
    ) if rung else ()
    return DepthLadder(
        dataset=dataset, model=model, effort=effort, condition=condition, n_hops=n_hops,
        n=tuple(ns), acc=tuple(accs), acc_hop=acc_hop, source=tuple(sources),
    )
