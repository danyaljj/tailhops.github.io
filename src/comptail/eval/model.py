"""Model backend abstraction for OLMo base models.

Target: vLLM for throughput + token logprobs (the calibration diagnostic needs
logprobs); a transformers backend covers machines without vLLM. Both satisfy the
same `ModelBackend` protocol so `runner.py` is backend-agnostic.

STATUS: interface defined; backends stubbed. Implement `generate` for each.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from comptail.config import DEFAULT_MODEL


@dataclass
class Generation:
    """One model response with the signals the study consumes."""

    text: str
    # token -> logprob for the generated answer span; enables the calibration
    # diagnostic (is the model confidently wrong on rare bridges?).
    token_logprobs: list[float] = field(default_factory=list)
    tokens: list[str] = field(default_factory=list)


@runtime_checkable
class ModelBackend(Protocol):
    def generate(self, prompt: str, *, max_new_tokens: int = 64) -> Generation: ...


class VLLMBackend:
    """vLLM-backed OLMo. Preferred for batch throughput + logprobs."""

    def __init__(self, model: str = DEFAULT_MODEL, **kwargs) -> None:
        self.model = model
        self._kwargs = kwargs
        # TODO: lazily construct `vllm.LLM(model, ...)` and a SamplingParams with
        # logprobs enabled. Import vllm inside __init__ so the package imports
        # without the `eval` extra installed.

    def generate(self, prompt: str, *, max_new_tokens: int = 64) -> Generation:
        raise NotImplementedError("VLLMBackend.generate not yet implemented")


class TransformersBackend:
    """HF transformers fallback. Slower; fine for small-scale dev."""

    def __init__(self, model: str = DEFAULT_MODEL, device: str = "auto", **kwargs) -> None:
        self.model = model
        self.device = device
        self._kwargs = kwargs
        # TODO: lazily load AutoModelForCausalLM + AutoTokenizer; use
        # output_scores / return_dict_in_generate to recover token logprobs.

    def generate(self, prompt: str, *, max_new_tokens: int = 64) -> Generation:
        raise NotImplementedError("TransformersBackend.generate not yet implemented")


def load_backend(name: str = "vllm", **kwargs) -> ModelBackend:
    """Factory: `load_backend("vllm")` or `load_backend("transformers")`."""
    backends = {"vllm": VLLMBackend, "transformers": TransformersBackend}
    if name not in backends:
        raise ValueError(f"unknown backend {name!r}; choose from {sorted(backends)}")
    return backends[name](**kwargs)
