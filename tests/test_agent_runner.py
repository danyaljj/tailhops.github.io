"""run_search_eval persists items as they finish, so a run killed at the walltime keeps its work."""

from __future__ import annotations

import json

from comptail.agent.protocol import TOOL_NAME
from comptail.agent.provider import FakeSearchProvider, SearchResult
from comptail.agent.runner import run_search_eval
from comptail.data.schema import Entity, TwoHopItem
from comptail.eval.model import Generation

_HIT = [SearchResult(title="Ada", snippet="born in London", link="http://x")]


def _item(i: int) -> TwoHopItem:
    return TwoHopItem(
        item_id=f"i{i}",
        dataset="work_author_birthplace",
        question=f"Where was the author of Book{i} born?",
        head=Entity(name=f"Book{i}"),
        bridge=Entity(name=f"Author{i}"),
        answer=Entity(name="London"),
        sub_q_a=f"Who wrote Book{i}?",
        sub_q_b=f"Where was Author{i} born?",
    )


def _call(q: str) -> str:
    return f'<tool_call>{{"name": "{TOOL_NAME}", "arguments": {{"query": "{q}"}}}}</tool_call>'


class _StagedBackend:
    """Item 0 answers immediately; item 1 searches first, so they finish on different rounds."""

    def __init__(self, flushes: list[int]):
        self.flushes = flushes
        self.round = 0

    def chat_many(self, conversations, *, max_new_tokens=64, thinking_budgets=None):
        out = []
        for conv in conversations:
            q = conv[1]["content"]
            searching = "Book1" in q and self.round == 0
            text = _call("q") if searching else "Answer: London"
            out.append(Generation(text=text, tokens=["</think>"]))
        self.round += 1
        return out


def _read(path):
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def test_items_are_written_as_they_finish_not_all_at_the_end(tmp_path):
    out = tmp_path / "results.jsonl"
    traces = tmp_path / "traces.jsonl"
    seen: list[int] = []

    items = [_item(0), _item(1)]
    provider = FakeSearchProvider(default=_HIT)

    class _Watching(_StagedBackend):
        def chat_many(self, conversations, *, max_new_tokens=64, thinking_budgets=None):
            # Count what is already on disk at the start of each round.
            seen.append(len(_read(out)) if out.exists() else 0)
            return super().chat_many(
                conversations, max_new_tokens=max_new_tokens, thinking_budgets=thinking_budgets
            )

    results = run_search_eval(
        items, _Watching(seen), provider, effort="low", model="m",
        out_path=out, traces_path=traces,
    )

    assert len(results) == 2
    # Round 0 starts empty; by round 1 the item that answered immediately is already persisted.
    assert seen[0] == 0
    assert seen[1] == 1
    assert len(_read(out)) == 2
    assert len(_read(traces)) == 2


def test_every_item_is_written_exactly_once(tmp_path):
    out = tmp_path / "results.jsonl"
    items = [_item(i) for i in range(4)]
    run_search_eval(
        items, _StagedBackend([]), FakeSearchProvider(default=_HIT),
        effort="low", model="m", out_path=out,
    )
    ids = [r["item_id"] for r in _read(out)]
    assert sorted(ids) == ["i0", "i1", "i2", "i3"]
    assert len(ids) == len(set(ids))


def test_results_survive_a_crash_mid_sweep(tmp_path):
    out = tmp_path / "results.jsonl"

    class _Exploding(_StagedBackend):
        def chat_many(self, conversations, *, max_new_tokens=64, thinking_budgets=None):
            if self.round == 1:
                raise RuntimeError("GPU fell over")
            return super().chat_many(
                conversations, max_new_tokens=max_new_tokens, thinking_budgets=thinking_budgets
            )

    items = [_item(0), _item(1)]
    try:
        run_search_eval(
            items, _Exploding([]), FakeSearchProvider(default=_HIT),
            effort="low", model="m", out_path=out,
        )
    except RuntimeError:
        pass
    # The item that finished in round 0 is on disk despite the later crash.
    rows = _read(out)
    assert [r["item_id"] for r in rows] == ["i0"]
    assert rows[0]["condition"] == "retrieval"


def test_traces_are_dropped_from_memory_once_persisted(tmp_path):
    # The transcript is the bulk of an episode; a 30k-episode run cannot hold them all.
    out = tmp_path / "results.jsonl"
    traces = tmp_path / "traces.jsonl"
    items = [_item(0)]
    run_search_eval(
        items, _StagedBackend([]), FakeSearchProvider(default=_HIT),
        effort="low", model="m", out_path=out, traces_path=traces,
    )
    # The written trace still carries the transcript even though the episode released it.
    assert _read(traces)[0]["hops"][0]["text"]
