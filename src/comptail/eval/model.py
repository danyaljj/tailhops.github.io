"""Model backend abstraction for OLMo base models.

Target: vLLM for throughput + token logprobs (the calibration diagnostic needs
logprobs); a transformers backend covers machines without vLLM. Both satisfy the
same `ModelBackend` protocol so `runner.py` is backend-agnostic.

STATUS: interface defined; backends stubbed. Implement `generate` for each.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from comptail.config import (
    DEFAULT_MODEL,
    GATEWAY_CONCURRENCY,
    GATEWAY_MAX_COMPLETION_TOKENS,
)

logger = logging.getLogger(__name__)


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


def sampling_config(
    *,
    chat: bool,
    enable_thinking: bool,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Decoding parameters keyed on the mode.

    Base completion is greedy (`temperature=0`) — it is the reproducible frequency
    instrument. Reasoning/instruct models degrade badly under greedy decoding
    (repetition, truncated traces), so the chat path *samples* with the
    model-recommended settings (Qwen3: thinking 0.6 / 0.95 / 20, non-thinking
    0.7 / 0.8 / 20; `min_p=0`). Any explicit argument overrides the default.
    """
    if not chat:
        return {"temperature": 0.0}
    if enable_thinking:
        cfg: dict[str, Any] = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
    else:
        cfg = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}
    for key, val in (
        ("temperature", temperature), ("top_p", top_p), ("top_k", top_k),
        ("min_p", min_p), ("seed", seed),
    ):
        if val is not None:
            cfg[key] = val
    return cfg


class VLLMBackend:
    """vLLM-backed model. Preferred for batch throughput + logprobs.

    Two modes. Base (default): prompts are raw completion text and generation
    stops at the first newline (OLMo few-shot). Chat (`chat=True`): each prompt is
    a user message wrapped with `system` and run through the tokenizer's chat
    template — required for instruct/reasoning models. In chat mode the newline
    stop is dropped (it would truncate a `<think>` block) and `enable_thinking`
    toggles the reasoning trace via the template.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        chat: bool = False,
        enable_thinking: bool = False,
        system: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        seed: int | None = None,
        **kwargs,
    ) -> None:
        self.model = model
        self.chat = chat
        self.enable_thinking = enable_thinking
        self.system = system
        # Decoding overrides for the chat/sampling path (None -> model-recommended).
        self._sampling: dict[str, Any] = {
            "temperature": temperature, "top_p": top_p, "top_k": top_k,
            "min_p": min_p, "seed": seed,
        }
        # vLLM is a heavy, Linux+CUDA-only import; keep it inside __init__ so the
        # package (and the offline test suite) imports without the eval extra.
        import vllm

        self._vllm = vllm
        # gpu_memory_utilization/dtype/etc. are pass-through so the caller can pin
        # a device or shrink the KV cache when the GPUs are contended.
        self._llm = vllm.LLM(model=model, **kwargs)

    def _params(self, max_new_tokens: int):
        # Greedy for base completion; sampled for chat/reasoning (see
        # `sampling_config`). logprobs=1 gives the chosen token's logprob for the
        # calibration diagnostic (conf_2hop). No newline stop in chat mode — a
        # reasoning trace spans many lines.
        cfg = sampling_config(
            chat=self.chat, enable_thinking=self.enable_thinking, **self._sampling
        )
        return self._vllm.SamplingParams(
            max_tokens=max_new_tokens,
            logprobs=1,
            stop=None if self.chat else _STOP,
            **cfg,
        )

    def _messages(self, user: str) -> list[dict[str, str]]:
        msgs: list[dict[str, str]] = []
        if self.system:
            msgs.append({"role": "system", "content": self.system})
        msgs.append({"role": "user", "content": user})
        return msgs

    def generate(self, prompt: str, *, max_new_tokens: int = 64) -> Generation:
        return self.generate_many([prompt], max_new_tokens=max_new_tokens)[0]

    def generate_many(
        self, prompts: list[str], *, max_new_tokens: int = 64
    ) -> list[Generation]:
        """Batched throughput path: one vLLM call over all prompts at once."""
        params = self._params(max_new_tokens)
        if self.chat:
            # list[Any]: vLLM's ChatCompletionMessageParam union is invariant and
            # over-specific; our plain dict messages are the accepted shape.
            conversations: list[Any] = [self._messages(p) for p in prompts]
            outputs = self._llm.chat(
                conversations,
                params,
                chat_template_kwargs={"enable_thinking": self.enable_thinking},
            )
        else:
            outputs = self._llm.generate(prompts, params)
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

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        device: str = "auto",
        *,
        chat: bool = False,
        enable_thinking: bool = False,
        system: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        seed: int | None = None,
        **kwargs,
    ) -> None:
        self.model = model
        self.device = device
        self.chat = chat
        self.enable_thinking = enable_thinking
        self.system = system
        self._sampling: dict[str, Any] = {
            "temperature": temperature, "top_p": top_p, "top_k": top_k,
            "min_p": min_p, "seed": seed,
        }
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
        # Any: the transformers chat-template stubs type the return awkwardly (str
        # vs. token ids), like `_model` above; this fallback path is not the typed
        # contract callers rely on.
        text_in: Any = prompt
        if self.chat:
            msgs = ([{"role": "system", "content": self.system}] if self.system else [])
            msgs.append({"role": "user", "content": prompt})
            text_in = self._tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        inputs = self._tok(text_in, return_tensors="pt").to(self._model.device)
        # Greedy for base completion; sampled for chat/reasoning (mirrors the vLLM
        # backend via the shared `sampling_config`).
        cfg = sampling_config(
            chat=self.chat, enable_thinking=self.enable_thinking, **self._sampling
        )
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "return_dict_in_generate": True,
            "output_scores": True,
            "pad_token_id": self._tok.eos_token_id,
        }
        seed = cfg.pop("seed", None)
        if self.chat:
            if seed is not None:
                torch.manual_seed(seed)
            gen_kwargs.update(do_sample=True, **cfg)
        else:
            gen_kwargs["do_sample"] = False
        with torch.no_grad():
            out: Any = self._model.generate(**inputs, **gen_kwargs)
        gen_ids = out.sequences[0, inputs["input_ids"].shape[1] :]
        token_logprobs: list[float] = []
        tokens: list[str] = []
        for score, tok_id in zip(out.scores, gen_ids, strict=False):
            logprob = torch.log_softmax(score[0], dim=-1)[tok_id].item()
            token_logprobs.append(logprob)
            tokens.append(str(self._tok.decode(tok_id)))
        text = str(self._tok.decode(gen_ids, skip_special_tokens=True))
        # Base mode mirrors the vLLM stop=["\n"] (keep the first line); chat mode
        # keeps the full multi-line reasoning trace for downstream extraction.
        text = text.strip() if self.chat else text.split("\n", 1)[0].strip()
        return Generation(text=text, token_logprobs=token_logprobs, tokens=tokens)

    def generate_many(
        self, prompts: list[str], *, max_new_tokens: int = 64
    ) -> list[Generation]:
        return [self.generate(p, max_new_tokens=max_new_tokens) for p in prompts]


class OpenAIChatBackend:
    """OpenAI-Chat-Completions-compatible API gateway (e.g. gpt-5-nano).

    Satisfies the same `ModelBackend` protocol as the in-process backends, so the
    runner's few-shot "Question:/Answer:" prompts and containment scoring are
    unchanged. Reasoning-model realities shape a few choices:

    * Reasoning tokens count against the completion cap, so the runner's tiny
      `max_new_tokens` is ignored in favour of a generous `max_completion_tokens`;
      the visible answer is then truncated to the first line to mirror the vLLM
      `stop=["\\n"]` convention scoring assumes.
    * Reasoning models return no content logprobs, so `Generation.token_logprobs`
      is always empty and the downstream `conf_2hop` is `None`.
    * `temperature` is not sent (reasoning models reject non-default values).
    * Chat Completions has no server-side batching, so `generate_many` fans the
      prompts out over a bounded thread pool.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
        max_completion_tokens: int = GATEWAY_MAX_COMPLETION_TOKENS,
        concurrency: int = GATEWAY_CONCURRENCY,
        max_retries: int = 5,
        **kwargs,
    ) -> None:
        if not base_url:
            raise ValueError(
                "OpenAIChatBackend needs a base_url "
                "(set COMPTAIL_GATEWAY_BASE_URL in .env or pass --base-url)"
            )
        if not api_key:
            raise ValueError(
                "OpenAIChatBackend needs an api_key (set WSE_API_KEY in .env)"
            )
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_completion_tokens = max_completion_tokens
        self.concurrency = max(1, concurrency)
        # openai is an optional dep; keep the import local so the package and the
        # offline test suite import without it (mirrors the vLLM/torch backends).
        import openai

        self._client = openai.OpenAI(
            base_url=base_url, api_key=api_key, max_retries=max_retries, **kwargs
        )

    def generate(self, prompt: str, *, max_new_tokens: int = 64) -> Generation:
        # `max_new_tokens` is intentionally ignored: reasoning tokens share the
        # completion budget, so we use the generous `max_completion_tokens`.
        params: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens": self.max_completion_tokens,
        }
        if self.reasoning_effort is not None:
            params["reasoning_effort"] = self.reasoning_effort
        resp = self._client.chat.completions.create(**params)
        content = resp.choices[0].message.content or ""
        # Mirror the vLLM stop=["\n"] behaviour: keep only the first line.
        text = content.strip().split("\n", 1)[0].strip()
        return Generation(text=text, token_logprobs=[], tokens=[])

    def generate_many(
        self, prompts: list[str], *, max_new_tokens: int = 64
    ) -> list[Generation]:
        """Concurrent fan-out (no server-side batching), order preserved."""
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            gens = list(
                pool.map(
                    lambda p: self.generate(p, max_new_tokens=max_new_tokens), prompts
                )
            )
        empty = sum(1 for g in gens if not g.text)
        if empty:
            logger.warning(
                "%d/%d completions were empty (raise COMPTAIL_GATEWAY_MAX_TOKENS "
                "if the reasoning budget is exhausting the completion cap)",
                empty,
                len(gens),
            )
        return gens


def load_backend(name: str = "vllm", **kwargs) -> ModelBackend:
    """Factory: `load_backend("vllm" | "transformers" | "openai")`."""
    backends = {
        "vllm": VLLMBackend,
        "transformers": TransformersBackend,
        "openai": OpenAIChatBackend,
    }
    if name not in backends:
        raise ValueError(f"unknown backend {name!r}; choose from {sorted(backends)}")
    return backends[name](**kwargs)
