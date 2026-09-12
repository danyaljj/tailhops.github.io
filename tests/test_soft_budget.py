"""Offline unit tests for `VLLMBackend`'s soft-continuation reasoning budget: a trace that hits
its budget unclosed is continued past a written transition rather than spliced with a raw
`</think>`. Exercises `_chat_soft_budget`/`_merge_generation` directly against a fake `._llm` and
fake `vllm.SamplingParams`, bypassing `__init__` so the real (GPU-only) vLLM import is never
touched.
"""

from types import SimpleNamespace

from comptail.eval.model import VLLMBackend

REASONING_END_STR = "\n\n[TRANSITION]\n"


class _FakeLP:
    def __init__(self, logprob: float, decoded_token: str) -> None:
        self.logprob = logprob
        self.decoded_token = decoded_token


class _FakeCompletionOutput:
    def __init__(self, text: str, tokens: list[str], finish_reason: str) -> None:
        self.text = text
        self.token_ids = list(range(len(tokens)))
        self.finish_reason = finish_reason
        self.logprobs = [{i: _FakeLP(-0.1, tok)} for i, tok in enumerate(tokens)]


class _FakeRequestOutput:
    def __init__(self, output: _FakeCompletionOutput) -> None:
        self.outputs = [output]


class _FakeSamplingParams:
    """Records the kwargs it was built with instead of doing anything with them."""

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs


def _make_backend(chat_script: list[list[_FakeRequestOutput]]) -> tuple[VLLMBackend, list[dict]]:
    """A `VLLMBackend` with `__init__` bypassed, its `._llm.chat` replaying `chat_script` in
    order and recording each call's `chat_template_kwargs`.
    """
    backend = object.__new__(VLLMBackend)
    backend.model = "Qwen/Qwen3.5-9B"
    backend.chat = True
    backend.enable_thinking = True
    backend.thinking_token_budget = 10
    backend.reasoning_end_str = REASONING_END_STR
    backend._sampling = {
        "temperature": None, "top_p": None, "top_k": None,
        "min_p": None, "presence_penalty": None, "seed": None,
    }
    backend._reattach_think_open = True
    backend._vllm = SimpleNamespace(SamplingParams=_FakeSamplingParams)
    calls: list[dict] = []

    def fake_chat(
        conversations, params, chat_template_kwargs=None,
        add_generation_prompt=True, continue_final_message=False,
    ):
        calls.append({
            "conversations": conversations, "params": params,
            "chat_template_kwargs": chat_template_kwargs,
            "add_generation_prompt": add_generation_prompt,
            "continue_final_message": continue_final_message,
        })
        return chat_script.pop(0)

    backend._llm = SimpleNamespace(chat=fake_chat)
    return backend, calls


def test_closed_within_budget_needs_no_continuation():
    # The trace closed and the model stopped on its own (finish_reason="stop"): one call only.
    out = _FakeRequestOutput(
        _FakeCompletionOutput("<think>done</think>\nAnswer: X", ["a", "b"], "stop")
    )
    backend, calls = _make_backend([[out]])
    [gen] = backend._chat_soft_budget([[{"role": "user", "content": "q"}]], max_new_tokens=64)
    assert len(calls) == 1
    assert gen.text == "<think>done</think>\nAnswer: X"
    assert gen.n_output_tokens == 2


def test_unclosed_trace_is_continued_past_the_transition():
    p1 = _FakeRequestOutput(
        _FakeCompletionOutput("<think>still reasoning about it", ["a", "b", "c"], "length")
    )
    p2 = _FakeRequestOutput(
        _FakeCompletionOutput("</think>\nAnswer: X", ["d", "e"], "stop")
    )
    backend, calls = _make_backend([[p1], [p2]])
    [gen] = backend._chat_soft_budget([[{"role": "user", "content": "q"}]], max_new_tokens=64)

    assert len(calls) == 2
    # The transition text is written into the continued conversation, never the original prompt.
    cont_msg = calls[1]["conversations"][0][-1]
    assert cont_msg["role"] == "assistant"
    assert REASONING_END_STR in cont_msg["content"]
    assert calls[1]["continue_final_message"] is True
    assert calls[1]["add_generation_prompt"] is False
    # The merged text carries both phases and the transition, in order.
    assert gen.text.startswith("<think>still reasoning about it")
    assert REASONING_END_STR in gen.text
    assert gen.text.endswith("Answer: X")
    # Spend counts only sampled tokens (3 + 2), never the written transition.
    assert gen.n_output_tokens == 5


def test_length_cut_but_already_closed_is_continued_without_a_transition():
    # Budget-exhausted by length, but the trace itself had already closed before the cutoff —
    # e.g. still writing the answer. No transition should be injected in this case.
    p1 = _FakeRequestOutput(
        _FakeCompletionOutput("<think>done</think>\nAnswer: par", ["a", "b", "c"], "length")
    )
    p2 = _FakeRequestOutput(_FakeCompletionOutput("tial X", ["d"], "stop"))
    backend, calls = _make_backend([[p1], [p2]])
    [gen] = backend._chat_soft_budget([[{"role": "user", "content": "q"}]], max_new_tokens=64)

    cont_msg = calls[1]["conversations"][0][-1]
    assert REASONING_END_STR not in cont_msg["content"]
    assert gen.text == "<think>done</think>\nAnswer: partial X"


def test_second_phase_budget_is_the_reserved_headroom():
    p1 = _FakeRequestOutput(_FakeCompletionOutput("<think>x", ["a"], "length"))
    p2 = _FakeRequestOutput(_FakeCompletionOutput("</think>\nAnswer: X", ["b"], "stop"))
    backend, calls = _make_backend([[p1], [p2]])
    backend._chat_soft_budget([[{"role": "user", "content": "q"}]], max_new_tokens=64)
    # budget=10 (see _make_backend), so the continuation gets the remaining 54 tokens.
    assert calls[1]["params"].kwargs["max_tokens"] == 54
    assert calls[0]["params"].kwargs["max_tokens"] == 10
