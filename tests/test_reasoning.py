"""Offline unit tests for the reasoning-effort path (no model / no network).

Covers final-answer extraction from a `<think>` trace, the effort ladder, the
chat-prompt builder, and result provenance round-tripping.
"""

from comptail.data.schema import Entity, TwoHopItem
from comptail.eval.io import dump_results, dump_traces, load_results, load_traces
from comptail.eval.model import Generation, sampling_config
from comptail.eval.runner import (
    EFFORT_LEVELS,
    HopTrace,
    ItemResult,
    ItemTrace,
    build_chat_prompt,
    run_eval,
)
from comptail.eval.scoring import extract_final_answer, is_correct

ITEM = TwoHopItem(
    item_id="t-1",
    dataset="wd_birthplace",
    question="Where was the author of Foo born?",
    head=Entity("Foo"),
    bridge=Entity("Jane Author"),
    answer=Entity("Springfield"),
    sub_q_a="Who was the author of Foo?",
    sub_q_b="Where was Jane Author born?",
)


# --- extract_final_answer -------------------------------------------------

def test_extract_takes_text_after_closed_think():
    text = "<think>The author is Jane, born in Springfield.</think>\nAnswer: Springfield"
    assert extract_final_answer(text) == "Springfield"


def test_extract_prefers_last_answer_marker():
    text = "Answer: first guess\nAnswer: Springfield"
    assert extract_final_answer(text) == "Springfield"


def test_extract_falls_back_to_last_line_without_marker():
    text = "<think>reasoning...</think>\nSpringfield"
    assert extract_final_answer(text) == "Springfield"


def test_extract_no_think_plain_answer():
    assert extract_final_answer("Springfield") == "Springfield"


def test_extract_unclosed_think_does_not_leak_marker_scoring():
    # Budget exhausted mid-trace: no closing tag, no answer. Salvage the tail but
    # it must not spuriously match a different answer.
    text = "<think>Let me think about Jane Author and where"
    out = extract_final_answer(text)
    assert not is_correct(out, ["Springfield"])


def test_extraction_then_is_correct_ignores_scratchpad_mention():
    # The gold string appears only inside the trace; extraction must strip it so a
    # wrong final answer is scored wrong.
    text = "<think>Could be Springfield?</think>\nAnswer: Shelbyville"
    assert not is_correct(extract_final_answer(text), ["Springfield"])


# --- effort ladder + chat prompt -----------------------------------------

def test_effort_ladder_order_and_shape():
    assert list(EFFORT_LEVELS) == ["none", "low", "medium", "high", "xhigh"]
    budgets = [tok for _, tok in EFFORT_LEVELS.values()]
    assert budgets == sorted(budgets)  # monotonically increasing
    assert EFFORT_LEVELS["none"][0] is False  # thinking off
    assert all(think for think, _ in list(EFFORT_LEVELS.values())[1:])  # on otherwise


def test_chat_prompt_none_is_terse():
    p = build_chat_prompt(ITEM, "2hop", "none")
    assert ITEM.question in p
    assert "step by step" not in p.lower()


def test_chat_prompt_thinking_asks_for_answer_marker():
    p = build_chat_prompt(ITEM, "2hop", "high")
    assert ITEM.question in p
    assert "step by step" in p.lower()
    assert "Answer:" in p


def test_chat_prompt_hop_selection():
    assert ITEM.sub_q_a in build_chat_prompt(ITEM, "a", "low")
    assert ITEM.sub_q_b in build_chat_prompt(ITEM, "b", "low")


# --- decoding config (thinking must not be greedy) -----------------------

def test_base_completion_is_greedy():
    cfg = sampling_config(chat=False, enable_thinking=False)
    assert cfg == {"temperature": 0.0}


def test_thinking_path_samples_not_greedy():
    cfg = sampling_config(chat=True, enable_thinking=True)
    assert cfg["temperature"] > 0  # not greedy
    assert cfg["top_p"] == 0.95 and cfg["top_k"] == 20 and cfg["min_p"] == 0.0


def test_non_thinking_chat_samples_with_its_own_defaults():
    cfg = sampling_config(chat=True, enable_thinking=False)
    assert cfg["temperature"] > 0
    assert cfg["top_p"] == 0.8  # non-thinking recommendation differs from thinking


def test_explicit_overrides_win_and_seed_passes_through():
    cfg = sampling_config(chat=True, enable_thinking=True, temperature=0.9, seed=7)
    assert cfg["temperature"] == 0.9
    assert cfg["seed"] == 7


# --- provenance round-trip -----------------------------------------------

def test_result_provenance_roundtrips(tmp_path):
    r = ItemResult(
        "t-1", "wd_birthplace", "cot", True, True, False,
        conf_2hop=-0.4, model="Qwen/Qwen3-8B", effort="high",
    )
    path = dump_results([r], tmp_path / "r.jsonl")
    loaded = load_results(path)[0]
    assert loaded == r
    assert loaded.model == "Qwen/Qwen3-8B"
    assert loaded.effort == "high"


def test_legacy_result_without_provenance_loads(tmp_path):
    # A pre-sweep file has no model/effort keys; load must default them.
    import json
    path = tmp_path / "legacy.jsonl"
    path.write_text(json.dumps({
        "item_id": "x", "dataset": "2wiki", "condition": "direct",
        "correct_2hop": True, "correct_a": False, "correct_b": True,
        "conf_2hop": None,
    }) + "\n")
    r = load_results(path)[0]
    assert r.model == "" and r.effort is None


# --- reasoning-trace caching ---------------------------------------------

def test_trace_roundtrips(tmp_path):
    t = ItemTrace(
        item_id="t-1", dataset="wd_birthplace", model="Qwen/Qwen3-8B", effort="high",
        hops=[
            HopTrace(
                which="2hop", question="Q?", gold="Springfield",
                text="<think>...</think>\nAnswer: Springfield", extracted="Springfield",
                correct=True, n_gen_tokens=42, trace_closed=True,
            ),
        ],
    )
    path = dump_traces([t], tmp_path / "traces.jsonl")
    loaded = load_traces(path)[0]
    assert loaded == t


class _FakeBackend:
    """Returns a canned reasoning trace per hop so run_eval can be exercised offline.

    The 2-hop trace answers correctly (a closed <think> + Answer:), so the cached
    trace's extracted answer and correctness can be asserted without a real model.
    """

    def __init__(self):
        self._answers = {"2hop": "Springfield", "a": "Jane Author", "b": "Springfield"}
        self._i = 0

    def generate_many(self, prompts, *, max_new_tokens=64):
        order = ("2hop", "a", "b")
        out = []
        for k, _ in enumerate(prompts):
            ans = self._answers[order[k % 3]]
            text = f"<think>reasoning about it</think>\nAnswer: {ans}"
            out.append(Generation(text=text, token_logprobs=[-0.1, -0.2], tokens=["a", "b"]))
        return out

    def generate(self, prompt, *, max_new_tokens=64):
        return self.generate_many([prompt], max_new_tokens=max_new_tokens)[0]


def test_run_eval_caches_traces(tmp_path):
    traces_path = tmp_path / "traces.jsonl"
    run_eval(
        [ITEM], _FakeBackend(), effort="high", model="Qwen/Qwen3-8B",
        out_path=tmp_path / "results.jsonl", traces_path=traces_path,
    )
    traces = load_traces(traces_path)
    assert len(traces) == 1
    hop2 = next(h for h in traces[0].hops if h.which == "2hop")
    # Full raw trace is kept, and the scored answer is extracted from it.
    assert "<think>" in hop2.text
    assert hop2.extracted == "Springfield" and hop2.correct
    assert hop2.trace_closed and hop2.n_gen_tokens == 2
