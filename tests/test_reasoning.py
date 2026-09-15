"""Offline unit tests for the reasoning-effort path: trace extraction, the effort ladder, the chat-
prompt builder, and provenance round-tripping.
"""

from comptail.data.schema import Entity, TwoHopItem
from comptail.eval.io import dump_results, dump_traces, load_results, load_traces
from comptail.eval.model import Generation, is_qwen35, sampling_config
from comptail.eval.runner import (
    EFFORT_LEVELS,
    HopTrace,
    ItemResult,
    ItemTrace,
    build_chat_prompt,
    run_eval,
)
from comptail.eval.scoring import extract_final_answer, has_closed_trace, is_correct

ITEM = TwoHopItem(
    item_id="t-1",
    dataset="work_author_birthplace",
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
    # Budget exhausted mid-trace, so the salvaged tail must not spuriously match another answer.
    text = "<think>Let me think about Jane Author and where"
    out = extract_final_answer(text)
    assert not is_correct(out, ["Springfield"])


def test_extraction_then_is_correct_ignores_scratchpad_mention():
    # The gold appears only inside the trace, so stripping it must score the answer wrong.
    text = "<think>Could be Springfield?</think>\nAnswer: Shelbyville"
    assert not is_correct(extract_final_answer(text), ["Springfield"])


# --- Gemma 4 trace delimiters (<|channel>thought ... <channel|>) ----------

def test_extract_takes_text_after_gemma_channel_close():
    text = (
        "<|channel>thought\nThe author is Jane, born in Springfield."
        "<channel|>Answer: Springfield"
    )
    assert extract_final_answer(text) == "Springfield"


def test_extract_gemma_answer_without_marker():
    text = "<|channel>thought\nReasoning about Jane Author.<channel|>Springfield"
    assert extract_final_answer(text) == "Springfield"


def test_extract_unclosed_gemma_trace_drops_opener():
    # A dangling opener is dropped, mirroring the Qwen unclosed-<think> case.
    text = "<|channel>thought\nLet me think about Jane Author and where"
    assert not is_correct(extract_final_answer(text), ["Springfield"])


def test_has_closed_trace_accepts_both_families():
    assert has_closed_trace("<think>x</think> y")
    assert has_closed_trace("<|channel>thought\nx<channel|> y")
    assert not has_closed_trace("<|channel>thought\nunfinished")


# --- effort ladder + chat prompt -----------------------------------------

def test_effort_ladder_order_and_shape():
    assert list(EFFORT_LEVELS) == ["none", "thinking", "low", "medium", "high", "xhigh"]
    budgets = [EFFORT_LEVELS[e].max_new_tokens for e in ("none", "low", "medium", "high", "xhigh")]
    assert budgets == sorted(budgets)  # monotonically increasing
    assert EFFORT_LEVELS["none"].enable_thinking is False  # thinking off
    assert all(lvl.enable_thinking for lvl in list(EFFORT_LEVELS.values())[1:])  # on otherwise
    assert EFFORT_LEVELS["thinking"].thinking_token_budget is None
    assert EFFORT_LEVELS["thinking"].reasoning_end_str is None


def test_chat_prompt_none_is_terse():
    p = build_chat_prompt(ITEM, "full", "none")
    assert ITEM.question in p
    assert "step by step" not in p.lower()


def test_chat_prompt_thinking_asks_to_think_and_for_answer_marker():
    p = build_chat_prompt(ITEM, "full", "high")
    assert ITEM.question in p
    assert "think" in p.lower()
    assert "Answer:" in p


def test_chat_prompt_hop_selection():
    assert ITEM.sub_q_a in build_chat_prompt(ITEM, "a", "low")
    assert ITEM.sub_q_b in build_chat_prompt(ITEM, "b", "low")


def test_effort_instruction_is_held_constant_across_thinking_rungs():
    # The prompt must NOT vary across thinking rungs, or an accuracy move would confound
    # spend with a reworded prompt.
    thinking = ["low", "medium", "high", "xhigh"]
    instrs = {build_chat_prompt(ITEM, "full", e) for e in thinking}
    assert len(instrs) == 1  # identical wording at every thinking rung
    # ...and it still requests the machine-readable answer marker.
    assert "Answer:" in instrs.pop()
    # `none` asks for no reasoning at all.
    assert "think" not in build_chat_prompt(ITEM, "full", "none").lower()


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


def test_gemma_uses_its_own_recommended_sampling():
    # Gemma 4's recommendation differs from Qwen3's and must be selected by model id.
    cfg = sampling_config(chat=True, enable_thinking=True, model="google/gemma-4-E2B-it")
    assert cfg["temperature"] == 1.0 and cfg["top_p"] == 0.95 and cfg["top_k"] == 64
    off = sampling_config(chat=True, enable_thinking=False, model="google/gemma-4-E2B-it")
    assert off["temperature"] == 1.0 and off["top_k"] == 64


def test_non_gemma_model_keeps_qwen_defaults():
    # An unrecognised / Qwen model id keeps the existing recommendation.
    cfg = sampling_config(chat=True, enable_thinking=True, model="Qwen/Qwen3-8B")
    assert cfg["top_k"] == 20


# --- Qwen3.5: family detection + its own recommended sampling --------------

def test_qwen35_detected_and_not_confused_with_qwen3():
    # "Qwen3.5" contains "qwen3", so a substring test in the wrong order would misroute it.
    assert is_qwen35("Qwen/Qwen3.5-9B")
    assert is_qwen35("qwen3_5")  # config model_type spelling
    assert not is_qwen35("Qwen/Qwen3-8B")
    assert not is_qwen35("google/gemma-4-E2B-it")


def test_qwen35_uses_its_own_recommended_sampling():
    # Qwen3.5 wants hotter sampling plus a presence penalty, not Qwen3's defaults.
    cfg = sampling_config(chat=True, enable_thinking=True, model="Qwen/Qwen3.5-9B")
    assert cfg["temperature"] == 1.0 and cfg["top_p"] == 0.95
    assert cfg["top_k"] == 20 and cfg["presence_penalty"] == 1.5
    off = sampling_config(chat=True, enable_thinking=False, model="Qwen/Qwen3.5-9B")
    assert off["temperature"] == 0.7 and off["top_p"] == 0.8
    assert off["presence_penalty"] == 1.5
    # Qwen3 gets no presence penalty (it never asked for one).
    assert "presence_penalty" not in sampling_config(
        chat=True, enable_thinking=True, model="Qwen/Qwen3-8B"
    )


def test_effort_ladder_is_a_monotonic_enforced_gradient():
    thinking = ["low", "medium", "high", "xhigh"]
    budgets = [EFFORT_LEVELS[e].thinking_token_budget for e in thinking]
    assert budgets == sorted(budgets)  # strictly rising enforced spend
    assert all(b is not None and b > 0 for b in budgets)
    # `none` thinks not at all; every thinking rung, `xhigh` included, is enforced with headroom.
    assert EFFORT_LEVELS["none"].enable_thinking is False
    assert EFFORT_LEVELS["none"].thinking_token_budget is None
    assert all(lvl.enable_thinking for lvl in list(EFFORT_LEVELS.values())[1:])


def test_effort_ladder_leaves_room_to_state_the_answer():
    # max_new_tokens must exceed the thinking budget, or a truncation would score as a miss.
    for effort, lvl in EFFORT_LEVELS.items():
        if lvl.thinking_token_budget is not None and lvl.thinking_token_budget > 0:
            assert lvl.max_new_tokens > lvl.thinking_token_budget, effort


def test_run_eval_sizes_token_cap_off_the_effort_ladder(tmp_path):
    # The ladder is model-independent, so any thinking model gets the same cap at "low".
    seen: list[int] = []

    class _Recorder(_FakeBackend):
        def generate_many(self, prompts, *, max_new_tokens=64):
            seen.append(max_new_tokens)
            return super().generate_many(prompts, max_new_tokens=max_new_tokens)

    run_eval([ITEM], _Recorder(), effort="low", model="Qwen/Qwen3.5-9B",
             out_path=tmp_path / "a.jsonl")
    run_eval([ITEM], _Recorder(), effort="low", model="Qwen/Qwen3-8B",
             out_path=tmp_path / "b.jsonl")
    assert seen == [EFFORT_LEVELS["low"].max_new_tokens] * 2


# --- provenance round-trip -----------------------------------------------

def test_result_provenance_roundtrips(tmp_path):
    r = ItemResult(
        "t-1", "work_author_birthplace", "cot", True, (True, False),
        conf_full=-0.4, model="Qwen/Qwen3-8B", effort="high",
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
        "item_id": "x", "dataset": "work_author_birthplace", "condition": "direct",
        "correct_full": True, "correct_hops": [False, True],
        "conf_full": None,
    }) + "\n")
    r = load_results(path)[0]
    assert r.model == "" and r.effort is None


# --- reasoning-trace caching ---------------------------------------------

def test_trace_roundtrips(tmp_path):
    t = ItemTrace(
        item_id="t-1", dataset="work_author_birthplace", model="Qwen/Qwen3-8B", effort="high",
        hops=[
            HopTrace(
                which="full", question="Q?", gold="Springfield",
                text="<think>...</think>\nAnswer: Springfield", extracted="Springfield",
                correct=True, n_gen_tokens=42, n_thinking_tokens=30, trace_closed=True,
            ),
        ],
    )
    path = dump_traces([t], tmp_path / "traces.jsonl")
    loaded = load_traces(path)[0]
    assert loaded == t


class _FakeBackend:
    """Returns a canned reasoning trace per hop so run_eval can be exercised offline."""

    def __init__(self):
        self._answers = {"full": "Springfield", "a": "Jane Author", "b": "Springfield"}
        self._i = 0

    def generate_many(self, prompts, *, max_new_tokens=64):
        order = ("full", "a", "b")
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
    hop2 = next(h for h in traces[0].hops if h.which == "full")
    # Full raw trace is kept, and the scored answer is extracted from it.
    assert "<think>" in hop2.text
    assert hop2.extracted == "Springfield" and hop2.correct
    assert hop2.trace_closed and hop2.n_gen_tokens == 2
