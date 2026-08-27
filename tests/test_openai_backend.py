"""Offline unit tests for the OpenAI-gateway backend and the eval output paths, using a fake
``openai``
module that records requests and returns scripted content.
"""

from __future__ import annotations

import sys
import types

import pytest

from comptail.config import OPEN_BOOK, model_tag
from comptail.data.paths import out_path_for
from comptail.eval.model import OpenAIChatBackend
from comptail.eval.runner import _mean_logprob


# --- minimal Responses-API shape the backend walks (output items + usage/status) --
class _Text:
    def __init__(self, text):
        self.type = "output_text"
        self.text = text


class _MessageItem:
    def __init__(self, text):
        self.type = "message"
        self.content = [_Text(text)]


class _SummaryText:
    def __init__(self, text):
        self.type = "summary_text"
        self.text = text


class _ReasoningItem:
    def __init__(self, summaries):
        self.type = "reasoning"
        self.summary = [_SummaryText(s) for s in summaries]


class _Usage:
    def __init__(self, reasoning_tokens):
        self.output_tokens_details = types.SimpleNamespace(
            reasoning_tokens=reasoning_tokens
        )


class _FakeResponse:
    def __init__(self, content, *, summary=(), reasoning_tokens=None, status="completed",
                 incomplete_reason=None):
        output = []
        if summary:
            output.append(_ReasoningItem(list(summary)))
        if content is not None:
            output.append(_MessageItem(content))
        self.output = output
        self.usage = _Usage(reasoning_tokens) if reasoning_tokens is not None else None
        self.status = status
        self.incomplete_details = (
            types.SimpleNamespace(reason=incomplete_reason) if incomplete_reason else None
        )


def _fake_openai_module() -> types.ModuleType:
    """A stand-in `openai` module whose client records `responses.create` calls and returns a
    scripted
    response.
    """
    mod = types.ModuleType("openai")
    mod.CALLS = []  # type: ignore[attr-defined]
    mod.INIT_KWARGS = {}  # type: ignore[attr-defined]
    mod.RESPONSE_CONTENT = "James Cameron"  # type: ignore[attr-defined]
    # extra _FakeResponse kwargs (summary, reasoning_tokens, status, ...)
    mod.RESPONSE_KW = {}  # type: ignore[attr-defined]

    class _Responses:
        def create(self, **kwargs):
            mod.CALLS.append(kwargs)  # type: ignore[attr-defined]
            content = mod.RESPONSE_CONTENT  # type: ignore[attr-defined]
            if callable(content):
                content = content(kwargs["input"])
            return _FakeResponse(content, **mod.RESPONSE_KW)  # type: ignore[attr-defined]

    class OpenAI:
        def __init__(self, **kwargs):
            mod.INIT_KWARGS = kwargs  # type: ignore[attr-defined]
            self.responses = _Responses()

    mod.OpenAI = OpenAI  # type: ignore[attr-defined]
    return mod


@pytest.fixture
def fake_openai(monkeypatch):
    mod = _fake_openai_module()
    monkeypatch.setitem(sys.modules, "openai", mod)
    return mod


def _backend(**kwargs):
    defaults = dict(
        model="gpt-5-nano-2025-08-07",
        base_url="https://gw.example/v1",
        api_key="secret",
        reasoning_effort="low",
        max_completion_tokens=1234,
    )
    defaults.update(kwargs)
    return OpenAIChatBackend(**defaults)


def test_generate_maps_prompt_and_reasoning_params(fake_openai):
    backend = _backend()
    prompt = "Question: Who directed X?\nAnswer:"
    gen = backend.generate(prompt)

    assert gen.text == "James Cameron"
    call = fake_openai.CALLS[-1]
    assert call["model"] == "gpt-5-nano-2025-08-07"
    # A bare `input` string + reasoning{effort, summary}, with the cap as `max_output_tokens`.
    assert call["input"] == prompt
    assert call["reasoning"] == {"effort": "low", "summary": "detailed"}
    assert call["max_output_tokens"] == 1234
    assert "messages" not in call
    # Reasoning models reject a non-default temperature — we must not send one.
    assert "temperature" not in call
    # openai client wired with the gateway base_url + key.
    assert fake_openai.INIT_KWARGS["base_url"] == "https://gw.example/v1"
    assert fake_openai.INIT_KWARGS["api_key"] == "secret"


def test_generate_truncates_to_first_line(fake_openai):
    fake_openai.RESPONSE_CONTENT = "  James Cameron  \nstray second line\nmore"
    gen = _backend().generate("Question: q\nAnswer:")
    assert gen.text == "James Cameron"


def test_generate_has_no_logprobs_so_conf_is_none(fake_openai):
    gen = _backend().generate("Question: q\nAnswer:")
    assert gen.token_logprobs == []
    assert gen.tokens == []
    assert _mean_logprob(gen) is None


def test_none_content_maps_to_empty_text(fake_openai):
    fake_openai.RESPONSE_CONTENT = None
    gen = _backend().generate("Question: q\nAnswer:")
    assert gen.text == ""


def test_generate_many_preserves_order(fake_openai):
    # Echo each prompt's answer token so out-of-order thread completion is visible.
    fake_openai.RESPONSE_CONTENT = lambda prompt: prompt.split(":")[-1].strip()
    backend = _backend(concurrency=4)
    prompts = [f"Answer: a{i}" for i in range(10)]
    gens = backend.generate_many(prompts)
    assert [g.text for g in gens] == [f"a{i}" for i in range(10)]


def test_generate_many_survives_a_failing_request(fake_openai):
    # A transient failure on ONE request becomes an empty Generation rather than sinking the batch.
    def _content(prompt):
        if prompt.endswith("a3"):
            raise RuntimeError("Error 1101: Worker threw exception")
        return prompt.split(":")[-1].strip()

    fake_openai.RESPONSE_CONTENT = _content
    gens = _backend(concurrency=4).generate_many([f"Answer: a{i}" for i in range(6)])
    texts = [g.text for g in gens]
    assert texts[3] == ""  # the failing request -> empty, in its original slot
    assert texts[:3] + texts[4:] == ["a0", "a1", "a2", "a4", "a5"]


def test_captures_reasoning_summary_and_tokens(fake_openai):
    # The reasoning summary and token count come back on the Generation.
    fake_openai.RESPONSE_KW = {
        "summary": ["The director is James Cameron.", "He was born in Kapuskasing."],
        "reasoning_tokens": 128,
    }
    gen = _backend().generate("Question: q\nAnswer:")
    assert gen.reasoning_summary == (
        "The director is James Cameron.\n\nHe was born in Kapuskasing."
    )
    assert gen.n_reasoning_tokens == 128
    assert gen.finish_reason == "stop"


def test_truncated_reasoning_maps_to_length_finish_reason(fake_openai):
    # Reasoning exhausting max_output_tokens must read out as finish_reason "length".
    fake_openai.RESPONSE_CONTENT = None
    fake_openai.RESPONSE_KW = {
        "reasoning_tokens": 64,
        "status": "incomplete",
        "incomplete_reason": "max_output_tokens",
    }
    gen = _backend().generate("Question: q\nAnswer:")
    assert gen.text == ""
    assert gen.finish_reason == "length"
    assert gen.n_reasoning_tokens == 64


def test_missing_base_url_or_key_raises():
    with pytest.raises(ValueError, match="base_url"):
        OpenAIChatBackend(base_url=None, api_key="k")
    with pytest.raises(ValueError, match="api_key"):
        OpenAIChatBackend(base_url="https://gw/v1", api_key=None)


# --- output-path plumbing, defined once in comptail.config -------------------


def test_model_tag_slug():
    assert model_tag("gpt-5-nano-2025-08-07") == "gpt-5-nano-2025-08-07"
    assert model_tag("gpt/5:nano") == "gpt-5-nano"
    # Lowercased, so a model id's casing cannot fork one sweep across two directories.
    assert model_tag("Qwen/Qwen3.5-9B") == "qwen-qwen3.5-9b"
    assert model_tag("Qwen/Qwen3-8B") == model_tag("qwen/qwen3-8B")
    # The runners and plots must agree, since one writes the tree the other reads.
    from comptail.analysis.plots import model_tag as plots_model_tag
    assert plots_model_tag("Qwen/Qwen3.5-9B") == model_tag("Qwen/Qwen3.5-9B")


def test_the_plot_path_helper_matches_what_the_runners_write():
    # plots.run_results_path used to reimplement this; it now delegates to the one definition.
    from comptail.analysis.plots import run_results_path
    ds = "work_author_birthplace"
    assert run_results_path(ds, "Qwen/Qwen3.5-9B", "low", condition=OPEN_BOOK) == (
        out_path_for(ds, "vllm", "Qwen/Qwen3.5-9B", "low", condition=OPEN_BOOK)
    )


def test_out_path_openai_keys_on_model_and_effort():
    p = out_path_for("work_author_birthplace", "openai", "gpt-5-nano-2025-08-07", "minimal")
    assert p.parts[-7:] == (
        "results", "gpt-5-nano-2025-08-07", "2-hop", "work_author_birthplace", "closed-book",
        "minimal", "results_work_author_birthplace.jsonl",
    )


def test_out_path_inprocess_base_greedy_stays_in_the_pool_directory():
    # Base greedy run (no effort) writes beside the items it read, not into the sweep tree.
    p = out_path_for("work_author_birthplace", "vllm", "allenai/OLMo-2-1124-7B", None)
    assert p.name == "results_work_author_birthplace.jsonl"
    assert p.parts[-3:-1] == ("2-hop", "work_author_birthplace")


def test_out_path_inprocess_reasoning_uses_model_effort_folder():
    # The --effort ladder shares the openai layout so sweeps don't overwrite each other.
    p = out_path_for("work_author_birthplace", "vllm", "google/gemma-4-E2B-it", "high")
    assert p.parts[-7:] == (
        "results", "google-gemma-4-e2b-it", "2-hop", "work_author_birthplace", "closed-book",
        "high", "results_work_author_birthplace.jsonl",
    )


def test_the_sweep_tree_sorts_by_hop_like_the_data_tree():
    # A 3-hop pool's results sit under 3-hop, so one model's runs read in chain-length order.
    p = out_path_for("work_author_school_year", "vllm", "Qwen/Qwen3.5-9B", "high")
    assert p.parts[-5:-3] == ("3-hop", "work_author_school_year")


def test_each_condition_owns_a_directory_under_the_dataset_slug():
    # Both ladders sweep the same rung names, so only the condition dir keeps them apart.
    closed = out_path_for("work_author_birthplace", "vllm", "Qwen/Qwen3.5-9B", "low")
    openbk = out_path_for(
        "work_author_birthplace", "vllm", "Qwen/Qwen3.5-9B", "low", condition=OPEN_BOOK
    )
    assert closed.parts[-3:-1] == ("closed-book", "low")
    assert openbk.parts[-3:-1] == ("open-book", "low")
    # Same rung, different tree — neither can overwrite the other.
    assert closed.parent.parent != openbk.parent.parent
