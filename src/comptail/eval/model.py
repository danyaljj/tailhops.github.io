"""Model backend abstraction for OLMo base models.

Target: vLLM for throughput + token logprobs (the calibration diagnostic needs
logprobs); a transformers backend covers machines without vLLM. Both satisfy the
same `ModelBackend` protocol so `runner.py` is backend-agnostic.

STATUS: interface defined; backends stubbed. Implement `generate` for each.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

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

    def generate_many(
        self, prompts: list[str], *, max_new_tokens: int = 64
    ) -> list[Generation]:
        """Batched generation. The runner flattens a whole dataset into one call
        so vLLM can batch it; the transformers fallback loops."""
        ...


# Greedy decoding stops at the first newline: base-model answers are a single
# line completing the "Answer:" prompt, and the few-shot exemplars are also
# newline-delimited, so a runaway generation would otherwise re-ask its own
# questions.
_STOP = ["\n"]


class VLLMBackend:
    """vLLM-backed OLMo. Preferred for batch throughput + logprobs."""

    def __init__(self, model: str = DEFAULT_MODEL, **kwargs) -> None:
        self.model = model
        # vLLM is a heavy, Linux+CUDA-only import; keep it inside __init__ so the
        # package (and the offline test suite) imports without the eval extra.
        import vllm

        self._vllm = vllm
        # gpu_memory_utilization/dtype/etc. are pass-through so the caller can pin
        # a device or shrink the KV cache when the GPUs are contended.
        self._llm = vllm.LLM(model=model, **kwargs)

    def _params(self, max_new_tokens: int):
        # Greedy (temperature=0); logprobs=1 gives the chosen token's logprob,
        # which feeds the calibration diagnostic (conf_2hop).
        return self._vllm.SamplingParams(
            temperature=0.0,
            max_tokens=max_new_tokens,
            logprobs=1,
            stop=_STOP,
        )

    def generate(self, prompt: str, *, max_new_tokens: int = 64) -> Generation:
        return self.generate_many([prompt], max_new_tokens=max_new_tokens)[0]

    def generate_many(
        self, prompts: list[str], *, max_new_tokens: int = 64
    ) -> list[Generation]:
        """Batched throughput path: one vLLM call over all prompts at once."""
        outputs = self._llm.generate(prompts, self._params(max_new_tokens))
        return [self._to_generation(o) for o in outputs]

    @staticmethod
    def _to_generation(request_output) -> Generation:
        out = request_output.outputs[0]
        token_logprobs: list[float] = []
        tokens: list[str] = []
        # out.logprobs is a per-position dict {token_id: Logprob(...)}; pull the
        # entry for the token actually chosen at that position.
        for tok_id, pos in zip(out.token_ids, out.logprobs or [], strict=False):
            lp = pos.get(tok_id)
            if lp is None:
                continue
            token_logprobs.append(lp.logprob)
            tokens.append(lp.decoded_token or "")
        return Generation(
            text=out.text.strip(), token_logprobs=token_logprobs, tokens=tokens
        )


class TransformersBackend:
    """HF transformers fallback. Slower; fine for small-scale dev / no vLLM."""

    def __init__(self, model: str = DEFAULT_MODEL, device: str = "auto", **kwargs) -> None:
        self.model = model
        self.device = device
        # Heavy imports stay local (see VLLMBackend note).
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self._tok = AutoTokenizer.from_pretrained(model)
        # Annotated Any: the transformers stubs type `.generate` awkwardly on the
        # base class, and this fallback path is not the typed contract callers use.
        self._model: Any = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=torch.bfloat16, device_map=device, **kwargs
        )
        self._model.eval()

    def generate(self, prompt: str, *, max_new_tokens: int = 64) -> Generation:
        torch = self._torch
        inputs = self._tok(prompt, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            out: Any = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self._tok.eos_token_id,
            )
        gen_ids = out.sequences[0, inputs["input_ids"].shape[1] :]
        token_logprobs: list[float] = []
        tokens: list[str] = []
        for score, tok_id in zip(out.scores, gen_ids, strict=False):
            logprob = torch.log_softmax(score[0], dim=-1)[tok_id].item()
            token_logprobs.append(logprob)
            tokens.append(str(self._tok.decode(tok_id)))
        text = str(self._tok.decode(gen_ids, skip_special_tokens=True))
        # Match the vLLM stop=["\n"] behaviour: keep only the first line.
        text = text.split("\n", 1)[0].strip()
        return Generation(text=text, token_logprobs=token_logprobs, tokens=tokens)

    def generate_many(
        self, prompts: list[str], *, max_new_tokens: int = 64
    ) -> list[Generation]:
        return [self.generate(p, max_new_tokens=max_new_tokens) for p in prompts]


def load_backend(name: str = "vllm", **kwargs) -> ModelBackend:
    """Factory: `load_backend("vllm")` or `load_backend("transformers")`."""
    backends = {"vllm": VLLMBackend, "transformers": TransformersBackend}
    if name not in backends:
        raise ValueError(f"unknown backend {name!r}; choose from {sorted(backends)}")
    return backends[name](**kwargs)
