"""Both BrowseComp runners, offline: the closed-book batch and the incremental open-book loop."""

from __future__ import annotations

import json

from comptail.agent.protocol import TOOL_NAME
from comptail.agent.provider import FakeSearchProvider, SearchResult
from comptail.browsecomp.runner import run_browsecomp_eval
from comptail.browsecomp.schema import BrowseCompItem
from comptail.browsecomp.search_runner import run_browsecomp_search_eval
from comptail.eval.model import Generation

_REPLY = "Explanation: because.\nExact Answer: Utrecht\nConfidence: 85%"
_HIT = [SearchResult(title="Treaty", snippet="signed at Utrecht", link="http://x")]
_MISS = [SearchResult(title="Nothing", snippet="unrelated text", link="http://y")]


def _item(i: int) -> BrowseCompItem:
    return BrowseCompItem(
        item_id=f"browsecomp-{i:04d}",
        dataset="browsecomp_sample",
        question=f"Where was treaty {i} signed?",
        answer="Utrecht",
    )


def _call(q: str) -> str:
    return f'<tool_call>{{"name": "{TOOL_NAME}", "arguments": {{"query": "{q}"}}}}</tool_call>'


def _read(path):
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


class _Batch:
    """Closed-book backend answering every prompt with the official format."""

    def generate_many(self, prompts, *, max_new_tokens=64):
        return [Generation(text=_REPLY, tokens=["</think>"]) for _ in prompts]


class _StagedBackend:
    """Item 0 answers immediately; item 1 searches first, so they finish on different rounds."""

    def __init__(self):
        self.round = 0
        self.conversations: list[list[dict[str, str]]] = []

    def chat_many(self, conversations, *, max_new_tokens=64, thinking_budgets=None):
        self.conversations = [list(c) for c in conversations]
        out = []
        for conv in conversations:
            searching = "treaty 1" in conv[1]["content"] and self.round == 0
            text = _call("treaty") if searching else _REPLY
            out.append(Generation(text=text, tokens=["</think>"]))
        self.round += 1
        return out


def test_the_closed_book_runner_writes_one_scored_row_per_item(tmp_path):
    out = tmp_path / "results.jsonl"
    traces = tmp_path / "traces.jsonl"
    results = run_browsecomp_eval(
        [_item(0), _item(1)], _Batch(), effort="low", model="m",
        out_path=out, traces_path=traces,
    )
    assert [r.item_id for r in results] == ["browsecomp-0000", "browsecomp-0001"]
    assert all(r.correct_match for r in results)
    assert len(_read(out)) == 2
    # One hop per item, labelled so inspect_traces' default `--which` finds it.
    assert [h["which"] for h in _read(traces)[0]["hops"]] == ["2hop"]


def test_the_closed_book_runner_records_the_stated_confidence():
    results = run_browsecomp_eval([_item(0)], _Batch(), effort="low")
    assert results[0].confidence == 85.0
    assert results[0].extracted == "Utrecht"


def test_open_book_items_are_written_as_they_finish_not_all_at_the_end(tmp_path):
    out = tmp_path / "results.jsonl"
    traces = tmp_path / "traces.jsonl"
    seen: list[int] = []

    class _Watching(_StagedBackend):
        def chat_many(self, conversations, *, max_new_tokens=64, thinking_budgets=None):
            seen.append(len(_read(out)) if out.exists() else 0)
            return super().chat_many(
                conversations, max_new_tokens=max_new_tokens, thinking_budgets=thinking_budgets
            )

    results = run_browsecomp_search_eval(
        [_item(0), _item(1)], _Watching(), FakeSearchProvider(default=_HIT),
        effort="low", model="m", out_path=out, traces_path=traces,
    )
    assert len(results) == 2
    # Round 0 starts empty; by round 1 the item that answered immediately is already persisted.
    assert seen[0] == 0
    assert seen[1] == 1
    assert len(_read(out)) == 2
    assert len(_read(traces)) == 2


def test_open_book_results_survive_a_crash_mid_sweep(tmp_path):
    out = tmp_path / "results.jsonl"

    class _Exploding(_StagedBackend):
        def chat_many(self, conversations, *, max_new_tokens=64, thinking_budgets=None):
            if self.round == 1:
                raise RuntimeError("GPU fell over")
            return super().chat_many(
                conversations, max_new_tokens=max_new_tokens, thinking_budgets=thinking_budgets
            )

    try:
        run_browsecomp_search_eval(
            [_item(0), _item(1)], _Exploding(), FakeSearchProvider(default=_HIT),
            effort="low", model="m", out_path=out,
        )
    except RuntimeError:
        pass
    rows = _read(out)
    assert [r["item_id"] for r in rows] == ["browsecomp-0000"]
    assert rows[0]["condition"] == "retrieval"


def test_every_open_book_item_is_written_exactly_once(tmp_path):
    out = tmp_path / "results.jsonl"
    run_browsecomp_search_eval(
        [_item(i) for i in range(4)], _StagedBackend(), FakeSearchProvider(default=_HIT),
        effort="low", model="m", out_path=out,
    )
    ids = [r["item_id"] for r in _read(out)]
    assert sorted(ids) == [f"browsecomp-{i:04d}" for i in range(4)]
    assert len(ids) == len(set(ids))


def test_transcripts_are_released_once_the_trace_is_on_disk(tmp_path):
    traces = tmp_path / "traces.jsonl"
    run_browsecomp_search_eval(
        [_item(0)], _StagedBackend(), FakeSearchProvider(default=_HIT),
        effort="low", model="m", out_path=tmp_path / "r.jsonl", traces_path=traces,
    )
    hop = _read(traces)[0]["hops"][0]
    # The written trace keeps the transcript, and the final turn alone for the judge to read.
    assert hop["text"]
    assert hop["final_text"] == _REPLY


def test_gold_leakage_is_flagged_when_a_snippet_contains_the_answer(tmp_path):
    out = tmp_path / "results.jsonl"
    run_browsecomp_search_eval(
        [_item(1)], _StagedBackend(), FakeSearchProvider(default=_HIT),
        effort="low", model="m", out_path=out,
    )
    row = _read(out)[0]
    assert row["gold_in_snippets"] is True
    assert row["n_searches"] == 1


def test_a_clean_snippet_leaves_the_leakage_flag_down(tmp_path):
    out = tmp_path / "results.jsonl"
    run_browsecomp_search_eval(
        [_item(1)], _StagedBackend(), FakeSearchProvider(default=_MISS),
        effort="low", model="m", out_path=out,
    )
    assert _read(out)[0]["gold_in_snippets"] is False


def test_the_forced_answer_note_asks_for_the_browsecomp_format():
    # `none` has no thinking budget, so use a rung whose account can actually be exhausted.
    class _Spending(_StagedBackend):
        def chat_many(self, conversations, *, max_new_tokens=64, thinking_budgets=None):
            gens = super().chat_many(
                conversations, max_new_tokens=max_new_tokens, thinking_budgets=thinking_budgets
            )
            # Overspend the low rung's 256-token account on the first turn.
            return [
                Generation(text=g.text, n_reasoning_tokens=9999, n_output_tokens=9999)
                for g in gens
            ]

    spending = _Spending()
    run_browsecomp_search_eval(
        [_item(1)], spending, FakeSearchProvider(default=_HIT), effort="low", model="m"
    )
    injected = "\n".join(
        m["content"] for conv in [spending.conversations[-1]] for m in conv if m["role"] == "user"
    )
    assert "Exact Answer" in injected
    assert "'Answer: <answer>'" not in injected
