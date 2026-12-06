"""How a Qwen answer is scored, and how a checkpoint survives a killed job."""

import json
from types import SimpleNamespace

import pytest

from comptail.eval.checkpoint import read_checkpoint
from comptail.eval.qwen_sweep import score_output

ITEM = {"item_id": "test-Q1", "split": "test", "hops": 6, "bucket": "d1", "pv_geomean": 30.0,
        "prompt": "Question?", "golds": ["Belgium"]}
CLOSE = 99


def output(text, tokens, finish="stop", metrics=None):
    return SimpleNamespace(outputs=[SimpleNamespace(text=text, token_ids=tokens,
                                                    finish_reason=finish)],
                           prompt_token_ids=[1, 2], metrics=metrics)


def test_a_trace_cut_off_by_the_length_cap_is_not_an_answer():
    row = score_output(ITEM, "xhigh", output("Belgium is a possibility", [10, 11, 12], "length"),
                       CLOSE, "hash")
    assert not row["correct_full"] and not row["answer_complete"]
    assert row["reasoning_tokens"] == 3 and row["answer"] == ""


def test_only_text_after_the_trace_is_scored():
    row = score_output(ITEM, "low", output("Belgium? reconsider</think>France", [10, CLOSE, 12]),
                       CLOSE, "hash")
    assert row["answer"] == "France" and not row["correct_full"]
    assert row["reasoning_tokens"] == 2 and row["trace_closed"]
    good = score_output(ITEM, "low", output("check</think>Belgium", [10, CLOSE, 12]), CLOSE, "h")
    assert good["correct_full"]


def test_thinking_off_scores_the_whole_output():
    row = score_output(ITEM, "none", output("Belgium", [10]), CLOSE, "hash")
    assert row["correct_full"] and row["reasoning_tokens"] == 0


def test_timings_come_from_vllm_request_stats(monkeypatch):
    monkeypatch.setattr("comptail.eval.vllm_sweep.time.time", lambda: 100.0)
    metrics = SimpleNamespace(arrival_time=90.0, first_token_latency=2.0, last_token_ts=25.0,
                              first_token_ts=22.0, scheduled_ts=20.0, queued_ts=18.0)
    row = score_output(ITEM, "medium", output("check</think>Belgium", [10, CLOSE, 12],
                                              metrics=metrics), CLOSE, "hash")
    assert (row["request_seconds"], row["inference_seconds"], row["ttft_seconds"],
            row["queue_seconds"]) == (10.0, 5.0, 2.0, 2.0)


def test_only_a_torn_last_line_is_recovered(tmp_path):
    path = tmp_path / "results.jsonl"
    row = {"item_id": "Q1", "effort": "none"}
    path.write_text(json.dumps(row) + '\n{"item_id":')
    assert read_checkpoint(path) == [row]
    assert [json.loads(line) for line in path.read_text().splitlines()] == [row]
    path.write_text("{broken}\n" + json.dumps(row) + "\n")
    with pytest.raises(json.JSONDecodeError):
        read_checkpoint(path)
