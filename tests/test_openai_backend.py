"""Offline unit tests for the OpenAI-gateway backend and the eval output paths.

No network: a fake ``openai`` module (the real one need not be installed) records
the outgoing request and returns scripted content, so we can pin the message
mapping, the reasoning params, the first-line truncation, and the empty-logprob
behaviour without hitting a gateway.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

from comptail.eval.model import OpenAIChatBackend
from comptail.eval.runner import _mean_logprob


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeResponse:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


def _fake_openai_module() -> types.ModuleType:
    """A stand-in `openai` module whose client records calls + returns scripted content."""
    mod = types.ModuleType("openai")
    mod.CALLS = []  # type: ignore[attr-defined]
    mod.INIT_KWARGS = {}  # type: ignore[attr-defined]
    mod.RESPONSE_CONTENT = "James Cameron"  # type: ignore[attr-defined]

    class _Completions:
        def create(self, **kwargs):
            mod.CALLS.append(kwargs)  # type: ignore[attr-defined]
            content = mod.RESPONSE_CONTENT  # type: ignore[attr-defined]
            if callable(content):
                content = content(kwargs["messages"][0]["content"])
            return _FakeResponse(content)

    class _Chat:
        def __init__(self):
            self.completions = _Completions()

    class OpenAI:
        def __init__(self, **kwargs):
            mod.INIT_KWARGS = kwargs  # type: ignore[attr-defined]
            self.chat = _Chat()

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
    assert call["messages"] == [{"role": "user", "content": prompt}]
    assert call["reasoning_effort"] == "low"
    assert call["max_completion_tokens"] == 1234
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


def test_missing_base_url_or_key_raises():
    with pytest.raises(ValueError, match="base_url"):
        OpenAIChatBackend(base_url=None, api_key="k")
    with pytest.raises(ValueError, match="api_key"):
        OpenAIChatBackend(base_url="https://gw/v1", api_key=None)


# --- output-path plumbing in scripts/run_eval.py -----------------------------

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_eval.py"


def _load_run_eval():
    spec = importlib.util.spec_from_file_location("run_eval_script", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_model_tag_slug():
    re_mod = _load_run_eval()
    assert re_mod._model_tag("gpt-5-nano-2025-08-07") == "gpt-5-nano-2025-08-07"
    assert re_mod._model_tag("gpt/5:nano") == "gpt-5-nano"


def test_out_path_openai_keys_on_model_and_effort():
    re_mod = _load_run_eval()
    p = re_mod.out_path_for("wd_birthplace", "openai", "gpt-5-nano-2025-08-07", "minimal")
    assert p.parts[-4:] == (
        "results", "gpt-5-nano-2025-08-07", "minimal", "results_wd_birthplace.jsonl",
    )


def test_out_path_inprocess_backend_stays_flat():
    re_mod = _load_run_eval()
    p = re_mod.out_path_for("wd_birthplace", "vllm", "allenai/OLMo-2-1124-7B", None)
    assert p.name == "results_wd_birthplace.jsonl"
    assert p.parent.name == "data"
