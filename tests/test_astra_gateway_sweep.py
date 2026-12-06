"""Offline tests for the Astra gateway sweep's request and response handling."""
from __future__ import annotations

import time

from comptail.eval.astra_gateway_sweep import (
    Budget,
    Pacer,
    is_budget_rejection,
    parse_response,
    request_body,
    round_robin_cells,
    score_row,
)


def _item() -> dict[str, object]:
    return {"item_id": "x", "split": "s", "hops": 2, "bucket": "d3", "pv_geomean": 10.0,
            "prompt": "Q", "golds": ["Paris"], "source_item": "s-Q1", "native": False, "shard": 0}


def _payload(text: str, status: str = "completed") -> dict[str, object]:
    return {"id": "r", "model": "gpt-6-astra", "status": status,
            "output": [{"type": "reasoning", "summary": [{"text": "thought"}]},
                       {"type": "message", "content": [{"type": "output_text", "text": text}]}],
            "usage": {"input_tokens": 9, "output_tokens": 7,
                      "output_tokens_details": {"reasoning_tokens": 4},
                      "input_tokens_details": {"cached_tokens": 2}}}


def test_pacer_spaces_consecutive_starts() -> None:
    pacer = Pacer(rpm=1200.0)
    start = time.monotonic()
    for _ in range(3):
        pacer.wait()
    assert time.monotonic() - start >= 0.09


def test_only_a_budget_429_counts_as_a_budget_rejection() -> None:
    assert is_budget_rejection(429, '{"error":"KEY_BUDGET_EXCEEDED"}')
    assert not is_budget_rejection(429, '{"error":"GATEWAY_KEY_RPM_LIMITED"}')
    assert not is_budget_rejection(503, '{"error":"KEY_BUDGET_EXCEEDED"}')


def test_request_offers_no_tools_and_sets_the_rung() -> None:
    body = request_body("Q", "xhigh")
    assert "tools" not in body and body["reasoning"]["effort"] == "xhigh"


def test_parse_response_reads_answer_summary_and_usage() -> None:
    parsed = parse_response(_payload("Paris\nextra"))
    assert parsed["text"] == "Paris\nextra" and parsed["reasoning"] == "thought"
    assert (parsed["reasoning_tokens"], parsed["cached_prompt_tokens"]) == (4, 2)
    assert parsed["tools"] == []


def test_parse_response_reports_a_tool_item() -> None:
    payload = _payload("Paris")
    payload["output"].append({"type": "web_search_call"})
    assert parse_response(payload)["tools"] == ["web_search_call"]


def test_score_row_uses_the_first_line_and_rejects_an_incomplete_response() -> None:
    row = score_row(_item(), "low", parse_response(_payload("Paris\nextra")), 1.0, "h")
    assert row["answer"] == "Paris" and row["correct_full"] and row["answer_complete"]
    cut = score_row(_item(), "low", parse_response(_payload("Paris", "incomplete")), 1.0, "h")
    assert cut["answer"] == "" and not cut["correct_full"] and not cut["answer_complete"]


def test_round_robin_cells_takes_one_item_per_cell_in_turn() -> None:
    items = [{"hops": h, "bucket": b, "n": i} for i, (h, b) in enumerate(
        [(2, "d1"), (2, "d1"), (4, "d2"), (2, "d1"), (4, "d2"), (6, "d3")])]
    assert [r["n"] for r in round_robin_cells(items)] == [0, 2, 5, 1, 4, 3]


def test_budget_refuses_the_call_that_would_pass_the_cap() -> None:
    budget = Budget(cap_usd=3.0, usd_per_mtok=1e6)
    held = budget.reserve()
    assert held == 1.0
    budget.settle(held, {"prompt_tokens": 1, "output_tokens": 1})
    assert budget.spent == 2.0 and budget.reserve() is None
