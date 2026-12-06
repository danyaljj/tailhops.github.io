"""The event-driven open-book driver, on a fake engine and a fake search."""

from __future__ import annotations

import argparse
import fcntl
import json
import threading
import time
from datetime import datetime, timezone

import pytest

from comptail.agent.asyncrun import (
    BREAKER_WINDOW,
    HALT_FILE,
    OpenEpisode,
    TurnOutput,
    advance,
    apply_search,
    assign_units,
    build_row,
    claim_episodes,
    drive,
    final_answer,
    new_open_episode,
    quarantine,
    read_rows,
    rescore,
    rescore_row,
    results_path,
    split_turn,
    write_halt,
)
from comptail.agent.health import Verdict
from comptail.agent.protocol import FORCED_ANSWER_NOTE, MALFORMED_CALL_NOTE
from comptail.agent.provider import SearchResult

CALL = '<tool_call>{"name": "search", "arguments": {"query": "q"}}</tool_call>'


def _item(item_id: str = "a", hops: int = 2, **extra) -> dict:
    return {
        "item_id": item_id, "split": "s", "hops": hops, "bucket": "d3", "pv_geomean": 1000.0,
        "question": "Q?", "prompt": "few-shot Q?\nAnswer:", "golds": ["Paris"],
        "source_item": item_id, "native": True, **extra,
    }


def _turn(text: str, finish: str = "stop", tokens: int = 10) -> TurnOutput:
    return TurnOutput(
        text=text, output_tokens=tokens, reasoning_tokens=0, prompt_tokens=5, finish_reason=finish,
    )


class ScriptedEngine:
    """Each key plays its own script, one finished turn per step."""

    def __init__(self, script=None, default=None) -> None:
        self.script = script or {}
        self.default = default or []
        self.active: list[str] = []
        self.requests: list[tuple[str, list[dict], int]] = []
        self.calls: dict[str, int] = {}
        self.aborted: list[str] = []

    def count_prompt(self, messages, effort) -> int:
        return sum(len(m["content"]) for m in messages)

    def submit(self, key, messages, effort, max_tokens) -> None:
        self.requests.append((key, [dict(m) for m in messages], max_tokens))
        self.active.append(key)

    def step(self):
        time.sleep(0.001)
        done, self.active = self.active, []
        out = []
        for key in done:
            n = self.calls.get(key, 0)
            self.calls[key] = n + 1
            turns = self.script.get(key.split("|")[0], self.default)
            out.append((key, _turn(turns[min(n, len(turns) - 1)])))
        return out

    def abort(self, keys) -> None:
        self.aborted += keys


def _episodes(ids, effort="none", hops=2):
    return [new_open_episode(_item(i, hops), effort, "fewshot") for i in ids]


def test_first_prompt_is_byte_identical_to_the_closed_book_prompt():
    item = _item()
    assert new_open_episode(item, "low", "fewshot").messages[1]["content"] == item["prompt"]


def test_generation_keeps_running_while_another_episode_waits_on_search():
    release = threading.Event()
    answered_while_blocked: list[str] = []

    def search(query: str) -> list[SearchResult]:
        assert release.wait(10)
        return [SearchResult("t", "Paris is here", "u")]

    def sink(episode: OpenEpisode) -> None:
        if not release.is_set():
            answered_while_blocked.append(episode.item["item_id"])
        if episode.item["item_id"] == "quick":
            release.set()

    engine = ScriptedEngine({"slow": [CALL, "Paris"], "quick": ["Paris"]})
    drive(_episodes(["slow", "quick"]), engine, search, sink, max_seqs=1, search_backlog=8)
    # With one slot and a blocked search, lockstep would deadlock before `quick` ever ran.
    assert answered_while_blocked == ["quick"]
    assert engine.calls["slow|none"] == 2


def test_the_model_is_warned_before_its_last_turn():
    ep = new_open_episode(_item(hops=1), "none", "fewshot")
    assert ep.max_turns == 2
    assert advance(ep, _turn(CALL)) == "q"
    apply_search(ep, "q", [])
    assert ep.messages[-1]["content"].endswith(FORCED_ANSWER_NOTE)


def test_no_warning_before_a_turn_that_may_still_search():
    ep = new_open_episode(_item(hops=2), "none", "fewshot")
    assert advance(ep, _turn(CALL)) == "q"
    apply_search(ep, "q", [])
    assert FORCED_ANSWER_NOTE not in ep.messages[-1]["content"]


def test_a_tool_call_on_the_last_turn_is_no_answer():
    ep = new_open_episode(_item(hops=1), "none", "fewshot")
    advance(ep, _turn(CALL))
    apply_search(ep, "q", [])
    assert advance(ep, _turn(CALL)) is None
    assert ep.end_reason == "forced_tool_call"
    assert build_row(ep, "h")["correct_full"] is False


def test_a_malformed_call_earns_a_correction_turn():
    ep = new_open_episode(_item(), "none", "fewshot")
    assert advance(ep, _turn("<tool_call>{not json")) is None
    assert ep.end_reason == ""
    assert ep.messages[-1]["content"] == MALFORMED_CALL_NOTE
    assert ep.searches[-1]["error"] == "malformed_call"


def test_the_output_cap_is_shared_across_the_episode():
    engine = ScriptedEngine({"a": [CALL, "Paris"]})
    drive(_episodes(["a"]), engine, lambda q: [], lambda e: None, max_output_tokens=25)
    assert [r[2] for r in engine.requests] == [25, 15]


def test_an_exhausted_output_cap_ends_the_episode_with_no_answer():
    done: list[OpenEpisode] = []
    engine = ScriptedEngine({"a": [CALL, "Paris"]})
    drive(_episodes(["a"]), engine, lambda q: [], done.append, max_output_tokens=10)
    assert done[0].end_reason == "token_cap"
    assert build_row(done[0], "h")["answer_complete"] is False


def test_a_truncated_turn_is_no_answer():
    ep = new_open_episode(_item(), "low", "fewshot")
    assert advance(ep, _turn("thinking on and on", "length")) is None
    assert ep.end_reason == "token_cap"


def test_an_unclosed_trace_is_no_answer_under_the_closed_book_rule():
    ep = new_open_episode(_item(), "low", "fewshot")
    assert advance(ep, _turn("Paris, I think")) is None
    assert ep.end_reason == "unclosed_trace"
    assert build_row(ep, "h")["correct_full"] is False


def test_an_answer_written_at_the_end_of_an_unclosed_trace_counts():
    ep = new_open_episode(_item(), "low", "fewshot")
    assert advance(ep, _turn("So the city it is.\nNeed final only Answer: Paris")) is None
    assert ep.end_reason == "answered_in_trace"
    row = build_row(ep, "h")
    assert (row["answer"], row["correct_full"], row["answer_complete"]) == ("Paris", True, True)


def test_an_answer_mentioned_earlier_in_an_unclosed_trace_does_not_count():
    ep = new_open_episode(_item(), "low", "fewshot")
    assert advance(ep, _turn("Answer: Paris maybe.\nLet me keep looping")) is None
    assert ep.end_reason == "unclosed_trace"
    assert build_row(ep, "h")["correct_full"] is False


def test_a_call_inside_an_unclosed_trace_searches_and_keeps_the_trace_as_reasoning():
    ep = new_open_episode(_item(), "low", "fewshot")
    assert advance(ep, _turn(f"Let me look. {CALL}")) == "q"
    assert ep.messages[-1]["reasoning"] == "Let me look."
    assert ep.messages[-1]["reasoning_content"] == "Let me look."
    assert ep.messages[-1]["content"] == CALL


def test_a_prior_trace_is_exposed_in_the_field_vllm_reads():
    ep = new_open_episode(_item(), "low", "fewshot")
    assert advance(ep, _turn(f"Thinking.</think>\n\n{CALL}")) == "q"
    assert ep.messages[-1]["reasoning"] == "Thinking."
    assert ep.messages[-1]["content"] == CALL


def test_a_trace_mentioning_a_call_after_closing_is_not_a_search():
    ep = new_open_episode(_item(), "low", "fewshot")
    assert advance(ep, _turn("Maybe <tool_call> later.</think>\n\nParis")) is None
    assert ep.answer == "Paris"
    assert build_row(ep, "h")["correct_full"] is True


def test_split_turn_keeps_the_none_rung_visible():
    assert split_turn("Paris", False) == ("", False, "Paris")
    assert split_turn("x</think>Paris", False) == ("", False, "Paris")
    assert split_turn("x</think>Paris", True) == ("x", True, "Paris")
    assert split_turn("Paris", True) == ("Paris", False, "")


def test_final_answer_reads_past_a_preamble():
    assert final_answer("The chain is:\n- a to b\n- capital: **Paris**") == "- capital: **Paris**"
    assert final_answer("I looked it up.\nAnswer: Paris") == "Paris"


def test_the_closed_book_first_line_rule_is_scored_beside_the_answer():
    ep = new_open_episode(_item(), "none", "fewshot")
    advance(ep, _turn("The chain is:\nAnswer: Paris"))
    row = build_row(ep, "h")
    assert (row["correct_full"], row["correct_first_line"]) == (True, False)


def test_a_failed_search_is_not_read_as_an_empty_result():
    done: list[OpenEpisode] = []

    def search(query):
        raise RuntimeError("blocked")

    engine = ScriptedEngine({"a": [CALL, "Paris"]})
    drive(_episodes(["a"]), engine, search, done.append)
    row = build_row(done[0], "h")
    assert (row["n_searches"], row["n_search_failed"]) == (1, 1)
    assert "No results." in done[0].messages[3]["content"]


def test_gold_in_snippets_uses_the_scoring_matcher():
    ep = new_open_episode(_item(), "none", "fewshot")
    advance(ep, _turn(CALL))
    apply_search(ep, "q", [SearchResult("t", "the city of paris", "u")])
    assert ep.searches[0]["gold_in_snippets"] is True
    assert build_row(ep, "h")["gold_in_snippets"] is True


def test_a_search_outage_trips_the_breaker_and_aborts_generation():
    def search(query):
        raise RuntimeError("blocked")

    ids = [f"i{n}" for n in range(BREAKER_WINDOW * 2)]
    engine = ScriptedEngine(default=[CALL, CALL, "Paris"])
    done: list[OpenEpisode] = []
    stats = drive(_episodes(ids), engine, search, done.append, max_seqs=32, search_backlog=64)
    assert stats.tripped
    assert len(done) < len(ids)


def test_a_stop_request_aborts_what_is_generating():
    engine = ScriptedEngine(default=["Paris"])
    stats = drive(_episodes(["a"]), engine, lambda q: [], lambda e: None, should_stop=lambda: True)
    assert stats.done == {}


def test_units_partition_the_design_with_the_same_cell_mix():
    items = [_item(f"{h}-{i}", h) for h in (2, 3) for i in range(32)]
    units = assign_units(items, 4)
    assert sorted(r["item_id"] for rows in units.values() for r in rows) == sorted(
        r["item_id"] for r in items
    )
    for rows in units.values():
        assert sum(r["hops"] == 2 for r in rows) == 8
        assert sum(r["hops"] == 3 for r in rows) == 8


def test_units_ignore_input_order():
    items = [_item(f"{h}-{i}", h) for h in (2, 3) for i in range(9)]
    assert assign_units(items, 4) == assign_units(list(reversed(items)), 4)


def test_claims_skip_a_unit_another_worker_holds_and_what_is_saved(tmp_path):
    units = {0: [_item("a"), _item("b")], 1: [_item("c")]}
    results_path(tmp_path, "none", 0).write_text(
        json.dumps({"item_id": "a", "config_sha256": "h"}) + "\n"
    )
    held_a: list = []
    first = claim_episodes(tmp_path, units, ["none"], "fewshot", "h", held_a)
    assert next(first).item["item_id"] == "b"
    # The first worker still holds unit 0, so a second worker starts on unit 1.
    second = list(claim_episodes(tmp_path, units, ["none"], "fewshot", "h", []))
    assert [e.item["item_id"] for e in second] == ["c"]


def test_read_rows_recovers_only_a_torn_final_line(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text('{"a": 1}\n{"a":')
    assert read_rows(path) == [{"a": 1}]
    assert path.read_text() == '{"a": 1}\n'


def _old_row(text: str, effort: str = "low") -> dict:
    """A row as a worker written before the `answered_in_trace` rule would have stored it."""
    ep = new_open_episode(_item(), effort, "fewshot")
    advance(ep, _turn(text))
    row = build_row(ep, "h")
    row.update(answer="", answer_complete=False, end_reason="unclosed_trace",
               correct_full=False, correct_first_line=False)
    return row


def test_rescore_reproduces_what_the_current_worker_writes():
    text = "So the city it is.\nNeed final only Answer: Paris"
    ep = new_open_episode(_item(), "low", "fewshot")
    advance(ep, _turn(text))
    new = build_row(ep, "h")
    old = _old_row(text)
    assert rescore_row(old, ["Paris"]) is True
    assert old.pop("rescored_from") == "unclosed_trace"
    assert {k: v for k, v in old.items() if k != "timestamp"} == {
        k: v for k, v in new.items() if k != "timestamp"
    }


def test_rescore_leaves_a_trace_with_no_final_answer_alone():
    row = _old_row("Answer: Paris maybe.\nLet me keep looping")
    before = dict(row)
    assert rescore_row(row, ["Paris"]) is False
    assert row == before


def test_rescore_skips_a_unit_a_worker_may_still_be_appending_to(tmp_path):
    import argparse

    items = [_item("a"), _item("b")]
    (tmp_path / "native").mkdir()
    (tmp_path / "native" / "prompts.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in items)
    )
    out = tmp_path / "open_book"
    out.mkdir()
    (out / "experiment.json").write_text(json.dumps({"units": 1}))
    path = results_path(out, "low", 0)
    partial = json.dumps({**_old_row("x\nAnswer: Paris"), "item_id": "a"}) + "\n"
    path.write_text(partial)
    args = argparse.Namespace(design_dir=str(tmp_path), out_name="open_book", dry_run=False)
    rescore(args)
    assert path.read_text() == partial
    path.write_text(partial + json.dumps({**_old_row("y"), "item_id": "b"}) + "\n")
    rescore(args)
    rows = read_rows(path)
    assert [r["end_reason"] for r in rows] == ["answered_in_trace", "unclosed_trace"]
    assert len(list(out.glob("pre-rescore-*/results-low-00.jsonl.gz"))) == 1


def test_a_worker_refills_a_block_another_worker_abandoned(tmp_path):
    units = {0: [_item("a")], 1: [_item("b")]}
    (tmp_path / "locks").mkdir()
    other = (tmp_path / "locks" / "none-00.lock").open("a")
    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    claims = claim_episodes(tmp_path, units, ["none"], "fewshot", "h", [])
    assert next(claims).item["item_id"] == "b"
    other.close()
    assert next(claims).item["item_id"] == "a"


def _quarantine_args(tmp_path):
    return argparse.Namespace(design_dir=str(tmp_path), out_name="o", dry_run=False)


def _halted_run(tmp_path):
    out = tmp_path / "o"
    (out / "locks").mkdir(parents=True)
    (out / "experiment.json").write_text(
        json.dumps({"search_region": "us-en", "search_backend": "yahoo"})
    )
    write_halt(out, Verdict("low_relevance", 1000.0, "d"), "0")
    stamp = lambda t: datetime.fromtimestamp(t, timezone.utc).isoformat()  # noqa: E731
    results_path(out, "none", 0).write_text("".join(
        json.dumps({"item_id": i, "timestamp": stamp(t)}) + "\n"
        for i, t in (("before", 999.0), ("after", 1001.0))
    ))
    return out


def test_quarantine_sets_aside_rows_from_the_onset_and_clears_the_halt(tmp_path, monkeypatch):
    out = _halted_run(tmp_path)
    monkeypatch.setattr("comptail.agent.cache.CACHE_DIR", tmp_path / "c")
    quarantine(_quarantine_args(tmp_path))
    assert [r["item_id"] for r in read_rows(results_path(out, "none", 0))] == ["before"]
    assert not (out / HALT_FILE).exists()
    assert len(list(out.glob(f"quarantine-*/{HALT_FILE}"))) == 1


def test_quarantine_refuses_while_a_worker_holds_a_block(tmp_path):
    out = _halted_run(tmp_path)
    held = (out / "locks" / "none-00.lock").open("a")
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with pytest.raises(SystemExit, match="still holds"):
        quarantine(_quarantine_args(tmp_path))
    assert (out / HALT_FILE).exists()


def test_the_first_halt_is_never_replaced(tmp_path):
    write_halt(tmp_path, Verdict("first", 1.0, ""), "0")
    write_halt(tmp_path, Verdict("second", 2.0, ""), "1")
    assert json.loads((tmp_path / HALT_FILE).read_text())["reason"] == "first"


def test_item_order_issues_each_question_at_every_rung_before_the_next(tmp_path):
    units = {0: [_item("a"), _item("c")], 1: [_item("b")]}
    results_path(tmp_path, "low", 0).write_text(
        json.dumps({"item_id": "a", "config_sha256": "h"}) + "\n"
    )
    rank = {"a": 0, "b": 1, "c": 2}
    claims = claim_episodes(
        tmp_path, units, ["low", "xhigh"], "fewshot", "h", [], "item", rank
    )
    assert [(e.item["item_id"], e.effort, e.item["_unit"]) for e in claims] == [
        ("a", "xhigh", 0), ("b", "low", 1), ("b", "xhigh", 1), ("c", "low", 0), ("c", "xhigh", 0),
    ]
