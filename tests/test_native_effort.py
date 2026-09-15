"""Verify native effort reaches the chat template without a thinking-token budget."""

from types import SimpleNamespace

import pytest

from comptail.eval.model import VLLMBackend, sampling_config
from comptail.eval.runner import NATIVE_EFFORTS, effort_level


def test_native_ladder_has_only_supported_rungs():
    assert NATIVE_EFFORTS == ("none", "low", "medium", "xhigh")
    for effort in NATIVE_EFFORTS[1:]:
        level = effort_level(effort, native=True)
        assert level.enable_thinking
        assert level.thinking_token_budget is None
        assert level.reasoning_end_str is None
        assert level.max_new_tokens == effort_level("low", native=True).max_new_tokens
    with pytest.raises(ValueError):
        effort_level("high", native=True)


def test_vllm_native_chat_passes_effort_without_budget_or_continuation():
    backend = object.__new__(VLLMBackend)
    backend.model = "Qwen/Qwen3.8-27B"
    backend.chat = True
    backend.enable_thinking = True
    backend.system = None
    backend.reasoning_effort = "medium"
    backend.thinking_token_budget = None
    backend.reasoning_end_str = None
    backend._reattach_think_open = True
    backend._sampling = dict.fromkeys(
        ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "seed")
    )
    calls = []

    def chat(conversations, params, **kwargs):
        calls.append((conversations, params, kwargs))
        out = SimpleNamespace(text="brief</think>\nAnswer: X", token_ids=[],
                              logprobs=[], finish_reason="stop")
        return [SimpleNamespace(outputs=[out])]

    backend._vllm = SimpleNamespace(SamplingParams=lambda **kwargs: kwargs)
    backend._llm = SimpleNamespace(chat=chat)
    [gen] = backend.generate_many(["q"], max_new_tokens=65536)
    assert gen.finish_reason == "stop"
    assert gen.text.startswith("<think>\nbrief")
    assert len(calls) == 1
    assert calls[0][2]["chat_template_kwargs"] == {
        "enable_thinking": True, "reasoning_effort": "medium"
    }
    assert "thinking_token_budget" not in calls[0][1]
    assert calls[0][1]["max_tokens"] == 65536


def test_native_multiturn_preserves_reasoning_without_nested_think_tags():
    backend = object.__new__(VLLMBackend)
    backend.model = "Qwen/Qwen3.8-27B"
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "<think>step one</think>\nAnswer: X"},
        {"role": "user", "content": "follow-up"},
    ]
    converted = backend._native_conversation(messages)
    assert converted[1] == {
        "role": "assistant", "reasoning_content": "step one", "content": "Answer: X"
    }
    assert messages[1]["content"].startswith("<think>")


def test_qwen38_uses_its_recommended_thinking_sampling():
    cfg = sampling_config(chat=True, enable_thinking=True, model="Qwen/Qwen3.8-27B")
    assert cfg["temperature"] == 1.0
    assert cfg["presence_penalty"] == 0.0
