"""vLLM / transformers / OpenAI-gateway backends behind one `ModelBackend` protocol, so `runner.py`
is
backend-agnostic.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from comptail.config import (
    DEFAULT_MODEL,
    GATEWAY_CONCURRENCY,
    GATEWAY_MAX_COMPLETION_TOKENS,
    GATEWAY_REASONING_SUMMARY,
    GATEWAY_USER_AGENT,
    VLLM_MAX_MODEL_LEN,
)
from comptail.eval.scoring import count_thinking_tokens, has_closed_trace

logger = logging.getLogger(__name__)


@dataclass
class Generation:
    """One model response with the signals the study consumes."""

    text: str
    # token -> logprob for the generated answer span, enabling the calibration diagnostic.
    token_logprobs: list[float] = field(default_factory=list)
    tokens: list[str] = field(default_factory=list)
    # Responses-API signals about the hidden reasoning; None for backends that don't surface them.
    reasoning_summary: str | None = None
    # Backend-reported token account; None means "fall back to counting `tokens`".
    n_reasoning_tokens: int | None = None
    n_output_tokens: int | None = None
    finish_reason: str | None = None

    @property
    def n_generated(self) -> int:
        """Total generated tokens, thinking trace included."""
        return self.n_output_tokens if self.n_output_tokens is not None else len(self.tokens)

    @property
    def n_thinking(self) -> int:
        """Tokens spent inside the reasoning trace, i.e. what the effort budget charges for."""
        if self.n_reasoning_tokens is not None:
            return self.n_reasoning_tokens
        return count_thinking_tokens(self.tokens)[0]


# Placeholder for an unfilled slot in an order-preserving buffer; never mutated.
_EMPTY_GEN = Generation(text="")


@runtime_checkable
class ModelBackend(Protocol):
    def generate(self, prompt: str, *, max_new_tokens: int = 64) -> Generation: ...

    def generate_many(
        self, prompts: list[str], *, max_new_tokens: int = 64
    ) -> list[Generation]:
        """Batched generation over a whole split flattened into one call."""
        ...


# Greedy decoding stops at the first newline so a runaway generation can't re-ask its own questions.
_STOP = ["\n"]

# Opening delimiter of a Qwen-style reasoning trace (see `scoring._THINK_OPENERS`).
_THINK_OPEN = "<think>"

# Distinguishes "argument not passed" from the thinking-off rung's meaningful `None` budget.
_UNSET: Any = object()


def is_qwen35(model: str) -> bool:
    """True for the Qwen3.5 family; every call site must test this *before* any `qwen3` fallback,
    since the id contains "qwen3" as a substring.
    """
    m = model.lower()
    return "qwen3.5" in m or "qwen3_5" in m


def is_qwen38(model: str) -> bool:
    """True for Qwen3.8 models with a native chat-template reasoning-effort dial."""
    m = model.lower()
    return "qwen3.8" in m or "qwen3_8" in m


def _recommended_chat_sampling(model: str, enable_thinking: bool) -> dict[str, Any]:
    """Model-family-recommended decoding for the chat/reasoning path, keyed on the model id."""
    if "gemma" in model.lower():
        return {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0}
    if is_qwen38(model):
        hot = {"temperature": 1.0, "top_p": 0.95} if enable_thinking else {
            "temperature": 0.7, "top_p": 0.8
        }
        return {**hot, "top_k": 20, "min_p": 0.0,
                "presence_penalty": 0.0 if enable_thinking else 1.5}
    if is_qwen35(model):
        # Ordered before the Qwen3 fallback below: "qwen3.5" contains "qwen3".
        hot = {"temperature": 1.0, "top_p": 0.95} if enable_thinking else {
            "temperature": 0.7, "top_p": 0.8
        }
        return {**hot, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}
    if enable_thinking:
        return {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
    return {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}


def sampling_config(
    *,
    chat: bool,
    enable_thinking: bool,
    model: str = "",
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    presence_penalty: float | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Decoding parameters keyed on the mode and model family: greedy for base completion,
    model-recommended sampling for chat, with any explicit argument overriding the default.
    """
    if not chat:
        return {"temperature": 0.0}
    cfg: dict[str, Any] = _recommended_chat_sampling(model, enable_thinking)
    for key, val in (
        ("temperature", temperature), ("top_p", top_p), ("top_k", top_k),
        ("min_p", min_p), ("presence_penalty", presence_penalty), ("seed", seed),
    ):
        if val is not None:
            cfg[key] = val
    return cfg


class VLLMBackend:
    """vLLM-backed model in base-completion or `chat` mode, where `thinking_token_budget` is the
    enforced effort dial (see `runner.EFFORT_LEVELS`).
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
        presence_penalty: float | None = None,
        thinking_token_budget: int | None = None,
        reasoning_effort: str | None = None,
        reasoning_end_str: str | None = None,
        seed: int | None = None,
        **kwargs,
    ) -> None:
        self.model = model
        self.chat = chat
        self.enable_thinking = enable_thinking
        self.system = system
        self.thinking_token_budget = thinking_token_budget
        self.reasoning_effort = reasoning_effort
        if reasoning_effort is not None and thinking_token_budget is not None:
            raise ValueError("native reasoning_effort cannot be combined with a thinking budget")
        # Set only on `generate_many`'s chat path (see `_chat_soft_budget`): when given, a
        # budget-exhausted trace is continued past this written transition instead of vLLM
        # splicing in a raw forced `</think>` mid-thought.
        self.reasoning_end_str = reasoning_end_str
        # Decoding overrides for the chat/sampling path (None -> model-recommended).
        self._sampling: dict[str, Any] = {
            "temperature": temperature, "top_p": top_p, "top_k": top_k,
            "min_p": min_p, "presence_penalty": presence_penalty, "seed": seed,
        }
        # Qwen3.5's chat template spends the opening `<think>` on the prompt, so re-attach
        # it and hand downstream code the same trace shape every other backend produces.
        self._reattach_think_open = chat and enable_thinking and (
            is_qwen35(model) or is_qwen38(model)
        )
        if thinking_token_budget is not None:
            # Without a reasoning parser vLLM silently ignores the budget, so default to
            # `qwen3` (verified for both Qwen families; other families must pass their own).
            kwargs.setdefault("reasoning_parser", "qwen3")
            # `thinking_token_budget` needs vLLM's V1 model runner, pinned here because it
            # must be set before the engine is built below.
            _v2 = os.environ.get("VLLM_USE_V2_MODEL_RUNNER")
            if _v2 not in (None, "0"):
                logger.warning(
                    "overriding VLLM_USE_V2_MODEL_RUNNER=%s -> 0: thinking_token_budget "
                    "needs the V1 model runner", _v2,
                )
            os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
        if is_qwen35(model) or is_qwen38(model):
            # This study is text-only with short prompts, so skip Qwen3.5's vision tower
            # and cap its 262144-token default context.
            kwargs.setdefault("language_model_only", True)
            kwargs.setdefault("max_model_len", 131072 if is_qwen38(model) else VLLM_MAX_MODEL_LEN)
        # vLLM is a heavy, Linux+CUDA-only import, so keep it out of module scope.
        import vllm

        self._vllm = vllm
        # gpu_memory_utilization/dtype/etc. pass through so the caller can pin a device.
        self._llm = vllm.LLM(model=model, **kwargs)

    def _params(self, max_new_tokens: int, thinking_token_budget: Any = _UNSET):
        # logprobs=1 gives the chosen token's logprob for conf_full; chat mode drops the
        # newline stop because a reasoning trace spans many lines.
        cfg = sampling_config(
            chat=self.chat, enable_thinking=self.enable_thinking, model=self.model,
            **self._sampling,
        )
        # `_UNSET` (not None) means "use the instance budget", since None is the thinking-off rung.
        if thinking_token_budget is _UNSET:
            thinking_token_budget = self.thinking_token_budget
        if thinking_token_budget is not None:
            # -1 is vLLM's "unlimited": the trace is then bounded only by max_tokens.
            cfg["thinking_token_budget"] = thinking_token_budget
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

    def _chat_template_kwargs(self) -> dict[str, Any]:
        """Pass trained effort to the template without imposing a token-based thinking budget."""
        kwargs: dict[str, Any] = {"enable_thinking": self.enable_thinking}
        if getattr(self, "reasoning_effort", None) is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort
        return kwargs

    def _native_conversation(self, conversation: list[dict[str, str]]) -> list[dict[str, str]]:
        """Expose prior Qwen3.8 reasoning in the field its multi-turn template expects."""
        if not is_qwen38(self.model):
            return conversation
        converted = []
        for message in conversation:
            if message.get("role") == "assistant" and message.get("content", "").startswith(
                _THINK_OPEN
            ) and "</think>" in message["content"]:
                reasoning, answer = message["content"].split("</think>", 1)
                converted.append({
                    **message,
                    "reasoning_content": reasoning[len(_THINK_OPEN):].strip(),
                    "content": answer.strip(),
                })
            else:
                converted.append(message)
        return converted

    def generate(self, prompt: str, *, max_new_tokens: int = 64) -> Generation:
        return self.generate_many([prompt], max_new_tokens=max_new_tokens)[0]

    def generate_many(
        self, prompts: list[str], *, max_new_tokens: int = 64
    ) -> list[Generation]:
        """Batched throughput path: one vLLM call over all prompts at once."""
        if self.chat:
            # list[Any] because vLLM's ChatCompletionMessageParam union is invariant.
            conversations: list[Any] = [self._messages(p) for p in prompts]
            if (
                self.reasoning_end_str is not None
                and self.enable_thinking
                and self.thinking_token_budget is not None
            ):
                return self._chat_soft_budget(conversations, max_new_tokens)
            outputs = self._llm.chat(
                conversations,
                self._params(max_new_tokens),
                chat_template_kwargs=self._chat_template_kwargs(),
            )
        else:
            outputs = self._llm.generate(prompts, self._params(max_new_tokens))
        return [self._to_generation(o) for o in outputs]

    def _chat_soft_budget(
        self, conversations: list[Any], max_new_tokens: int
    ) -> list[Generation]:
        """Cap the reasoning trace at `self.thinking_token_budget` with no forced end token, then
        continue only a trace that hit that cap unclosed past a written `self.reasoning_end_str`
        transition, so the model reaches its own `</think>` rather than having one spliced in.
        """
        # Only called (from `generate_many`) once both are confirmed non-None.
        assert self.thinking_token_budget is not None
        assert self.reasoning_end_str is not None
        budget = self.thinking_token_budget
        reasoning_end_str = self.reasoning_end_str
        outs1 = self._llm.chat(
            conversations,
            self._vllm.SamplingParams(
                max_tokens=budget, logprobs=1, stop=None,
                **sampling_config(
                    chat=True, enable_thinking=self.enable_thinking, model=self.model,
                    **self._sampling,
                ),
            ),
            chat_template_kwargs=self._chat_template_kwargs(),
        )
        results: list[Generation | None] = [None] * len(conversations)
        cont_conversations: list[Any] = []
        cont_prefixes: list[str] = []
        cont_indices: list[int] = []
        for i, (conv, out) in enumerate(zip(conversations, outs1, strict=True)):
            if out.outputs[0].finish_reason != "length":
                # Finished on its own (trace closed and answered, or stopped early) inside the
                # thinking budget alone — nothing to continue.
                results[i] = self._to_generation(out)
                continue
            raw = out.outputs[0].text
            prefix = f"{_THINK_OPEN}\n{raw}" if (
                self._reattach_think_open and not raw.startswith(_THINK_OPEN)
            ) else raw
            if not has_closed_trace(prefix):
                prefix += reasoning_end_str
            cont_indices.append(i)
            cont_prefixes.append(prefix)
            cont_conversations.append([*conv, {"role": "assistant", "content": prefix}])
        if cont_conversations:
            outs2 = self._llm.chat(
                cont_conversations,
                self._vllm.SamplingParams(
                    max_tokens=max(max_new_tokens - budget, 1), logprobs=1, stop=None,
                    **sampling_config(
                        chat=True, enable_thinking=self.enable_thinking, model=self.model,
                        **self._sampling,
                    ),
                ),
                chat_template_kwargs=self._chat_template_kwargs(),
                # `continue_final_message` is `.chat()`'s own parameter, not a template kwarg,
                # and vLLM requires `add_generation_prompt=False` alongside it.
                add_generation_prompt=False,
                continue_final_message=True,
            )
            for i, prefix, out1, out2 in zip(
                cont_indices, cont_prefixes, (outs1[i] for i in cont_indices), outs2,
                strict=True,
            ):
                results[i] = self._merge_generation(out1, prefix, out2)
        assert all(r is not None for r in results)
        return results  # type: ignore[return-value]

    def _merge_generation(self, out1, prefix: str, out2) -> Generation:
        """Splice a budget-capped generation and its post-transition continuation into one
        `Generation`, crediting only sampled tokens (not the written transition) to spend.
        """
        tok1, lp1 = self._token_logprobs(out1)
        tok2, lp2 = self._token_logprobs(out2)
        text = (prefix + out2.outputs[0].text).strip()
        if self._reattach_think_open and not text.startswith(_THINK_OPEN):
            text = f"{_THINK_OPEN}\n{text}"
        tokens = tok1 + tok2
        return Generation(
            text=text,
            token_logprobs=lp1 + lp2,
            tokens=tokens,
            n_reasoning_tokens=self._count_thinking(tokens),
            n_output_tokens=len(out1.outputs[0].token_ids) + len(out2.outputs[0].token_ids),
        )

    def chat_many(
        self,
        conversations: list[list[dict[str, str]]],
        *,
        max_new_tokens: int = 64,
        thinking_budgets: list[int | None] | None = None,
    ) -> list[Generation]:
        """Batched multi-turn chat over full message lists, each conversation carrying its own
        thinking budget (see `agent.budget.EpisodeBudget`).
        """
        if not self.chat:
            # A base-mode backend would decode greedily and stop at the first newline.
            raise ValueError("chat_many needs a backend built with chat=True")
        if not conversations:
            return []
        convs: list[Any] = [self._native_conversation(conv) for conv in conversations]
        if thinking_budgets is None:
            params: Any = self._params(max_new_tokens)
        else:
            if len(thinking_budgets) != len(conversations):
                raise ValueError(
                    f"got {len(thinking_budgets)} budgets for {len(conversations)} conversations"
                )
            # One SamplingParams per conversation, since the budget varies across the batch.
            params = [self._params(max_new_tokens, b) for b in thinking_budgets]
        outputs = self._llm.chat(
            convs,
            params,
            chat_template_kwargs=self._chat_template_kwargs(),
        )
        return [self._to_generation(o) for o in outputs]

    def _token_logprobs(self, request_output) -> tuple[list[str], list[float]]:
        """The chosen token and its logprob at every generated position, in order."""
        out = request_output.outputs[0]
        tokens: list[str] = []
        token_logprobs: list[float] = []
        # out.logprobs is a per-position dict, so pull the entry for the chosen token.
        for tok_id, pos in zip(out.token_ids, out.logprobs or [], strict=False):
            lp = pos.get(tok_id)
            if lp is None:
                continue
            token_logprobs.append(lp.logprob)
            tokens.append(lp.decoded_token or "")
        return tokens, token_logprobs

    def _to_generation(self, request_output) -> Generation:
        out = request_output.outputs[0]
        tokens, token_logprobs = self._token_logprobs(request_output)
        text = out.text.strip()
        if self._reattach_think_open and not text.startswith(_THINK_OPEN):
            # The template already spent the opener on the prompt (see __init__).
            text = f"{_THINK_OPEN}\n{text}"
        return Generation(
            text=text,
            token_logprobs=token_logprobs,
            tokens=tokens,
            # Reported here because only the backend knows whether a trace was opened at all.
            n_reasoning_tokens=self._count_thinking(tokens),
            n_output_tokens=len(out.token_ids),
            finish_reason=out.finish_reason,
        )

    def _count_thinking(self, tokens: list[str]) -> int:
        """Thinking spend for one generation, zero whenever the mode cannot produce a trace."""
        if not (self.chat and self.enable_thinking):
            return 0
        return count_thinking_tokens(tokens)[0]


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
        presence_penalty: float | None = None,
        thinking_token_budget: int | None = None,
        reasoning_effort: str | None = None,
        seed: int | None = None,
        **kwargs,
    ) -> None:
        if thinking_token_budget is not None:
            # No transformers equivalent exists, and accepting it would silently run the
            # whole budget ladder unbudgeted.
            raise NotImplementedError(
                "thinking_token_budget is only supported by the vllm backend; "
                f"run {model} with --backend vllm (or drop the budget ladder)."
            )
        self.model = model
        self.device = device
        self.chat = chat
        self.enable_thinking = enable_thinking
        self.reasoning_effort = reasoning_effort
        self.system = system
        # See VLLMBackend.__init__ — Qwen3.5's template spends the opener on the prompt.
        self._reattach_think_open = chat and enable_thinking and (
            is_qwen35(model) or is_qwen38(model)
        )
        self._sampling: dict[str, Any] = {
            "temperature": temperature, "top_p": top_p, "top_k": top_k,
            "min_p": min_p, "presence_penalty": presence_penalty, "seed": seed,
        }
        # Heavy imports stay local (see VLLMBackend note).
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self._tok = AutoTokenizer.from_pretrained(model)
        # Annotated Any because the transformers stubs type `.generate` awkwardly.
        self._model: Any = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=torch.bfloat16, device_map=device, **kwargs
        )
        self._model.eval()

    def generate(self, prompt: str, *, max_new_tokens: int = 64) -> Generation:
        torch = self._torch
        # Any because the chat-template stubs type the return awkwardly (str vs. token ids).
        text_in: Any = prompt
        if self.chat:
            msgs = ([{"role": "system", "content": self.system}] if self.system else [])
            msgs.append({"role": "user", "content": prompt})
            template_kwargs = {"enable_thinking": self.enable_thinking}
            if self.reasoning_effort is not None:
                template_kwargs["reasoning_effort"] = self.reasoning_effort
            text_in = self._tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                **template_kwargs,
            )
        inputs = self._tok(text_in, return_tensors="pt").to(self._model.device)
        # Mirrors the vLLM backend via the shared `sampling_config`.
        cfg = sampling_config(
            chat=self.chat, enable_thinking=self.enable_thinking, model=self.model,
            **self._sampling,
        )
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "return_dict_in_generate": True,
            "output_scores": True,
            "pad_token_id": self._tok.eos_token_id,
        }
        seed = cfg.pop("seed", None)
        # Dropped because HF's GenerationConfig has no faithful `presence_penalty` equivalent.
        if cfg.pop("presence_penalty", None) is not None:
            logger.debug("presence_penalty is unsupported by transformers; ignoring")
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
        # Base mode mirrors the vLLM stop=["\n"]; chat mode keeps the full trace.
        text = text.strip() if self.chat else text.split("\n", 1)[0].strip()
        if self._reattach_think_open and not text.startswith(_THINK_OPEN):
            text = f"{_THINK_OPEN}\n{text}"
        n_thinking = (
            count_thinking_tokens(tokens)[0] if self.chat and self.enable_thinking else 0
        )
        return Generation(
            text=text,
            token_logprobs=token_logprobs,
            tokens=tokens,
            n_reasoning_tokens=n_thinking,
            n_output_tokens=len(gen_ids),
        )

    def generate_many(
        self, prompts: list[str], *, max_new_tokens: int = 64
    ) -> list[Generation]:
        return [self.generate(p, max_new_tokens=max_new_tokens) for p in prompts]


class OpenAIChatBackend:
    """OpenAI **Responses**-API gateway backend, chosen over Chat Completions because it returns
    a natural-language summary of the hidden reasoning.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
        reasoning_summary: str = GATEWAY_REASONING_SUMMARY,
        max_completion_tokens: int = GATEWAY_MAX_COMPLETION_TOKENS,
        concurrency: int = GATEWAY_CONCURRENCY,
        max_retries: int = 5,
        first_line_only: bool = True,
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
        self.reasoning_summary = reasoning_summary
        self.max_completion_tokens = max_completion_tokens
        self.concurrency = max(1, concurrency)
        # Off for a multi-line reply the caller has to read whole.
        self.first_line_only = first_line_only
        # openai is an optional dep, so keep the import local (mirrors the vLLM/torch backends).
        import openai

        # The gateway's WAF 403s the SDK's default UA; only the User-Agent trips the filter.
        default_headers = {"User-Agent": GATEWAY_USER_AGENT, **kwargs.pop("default_headers", {})}
        self._client = openai.OpenAI(
            base_url=base_url,
            api_key=api_key,
            max_retries=max_retries,
            default_headers=default_headers,
            **kwargs
        )

    def generate(self, prompt: str, *, max_new_tokens: int = 64) -> Generation:
        # `max_new_tokens` is ignored because reasoning tokens share the output budget.
        params: dict[str, Any] = {
            "model": self.model,
            "input": prompt,
            "max_output_tokens": self.max_completion_tokens,
        }
        if self.reasoning_effort is not None:
            params["reasoning"] = {
                "effort": self.reasoning_effort,
                "summary": self.reasoning_summary,
            }
        resp = self._client.responses.create(**params)
        return self._parse_response(resp)

    def _parse_response(self, resp: Any) -> Generation:
        """Map a Responses-API object to a `Generation`, getattr-guarded so a test double can supply
        a
        minimal shape.
        """
        answer_parts: list[str] = []
        summary_parts: list[str] = []
        for item in getattr(resp, "output", None) or []:
            itype = getattr(item, "type", None)
            if itype == "message":
                for c in getattr(item, "content", None) or []:
                    if getattr(c, "type", None) == "output_text":
                        answer_parts.append(getattr(c, "text", "") or "")
            elif itype == "reasoning":
                for s in getattr(item, "summary", None) or []:
                    txt = getattr(s, "text", "") or ""
                    if txt:
                        summary_parts.append(txt)
        # Mirror the vLLM stop=["\n"] behaviour: keep only the first line.
        text = "".join(answer_parts).strip()
        if self.first_line_only:
            text = text.split("\n", 1)[0].strip()
        summary = "\n\n".join(summary_parts) or None

        usage = getattr(resp, "usage", None)
        details = getattr(usage, "output_tokens_details", None)
        n_reasoning = getattr(details, "reasoning_tokens", None)
        # The gateway returns no token list, so its usage report is the only account available.
        n_output = getattr(usage, "output_tokens", None)
        # "length" when reasoning/output exhausted max_output_tokens, else "stop".
        incomplete = getattr(resp, "incomplete_details", None)
        reason = getattr(incomplete, "reason", None) if incomplete else None
        status = getattr(resp, "status", None)
        finish: str | None
        if reason == "max_output_tokens":
            finish = "length"
        else:
            finish = "stop" if status == "completed" else status
        return Generation(
            text=text,
            token_logprobs=[],
            tokens=[],
            reasoning_summary=summary,
            n_reasoning_tokens=n_reasoning,
            n_output_tokens=n_output,
            finish_reason=finish,
        )

    def _safe_generate(self, prompt: str, *, max_new_tokens: int = 64) -> Generation:
        """`generate` that never raises, turning a per-request gateway failure into an empty
        Generation.
        """
        try:
            return self.generate(prompt, max_new_tokens=max_new_tokens)
        except Exception as exc:  # noqa: BLE001 — deliberately catch-all for run resilience
            logger.warning("gateway request failed, recording empty completion: %s", exc)
            return Generation(text="", token_logprobs=[], tokens=[])

    def generate_iter(
        self, prompts: list[str], *, max_new_tokens: int = 64
    ) -> Iterator[tuple[int, Generation]]:
        """Yield ``(index, Generation)`` as each request completes, in completion order rather than
        input order.
        """
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            futs = {
                pool.submit(self._safe_generate, p, max_new_tokens=max_new_tokens): i
                for i, p in enumerate(prompts)
            }
            for fut in as_completed(futs):
                yield futs[fut], fut.result()

    def generate_many(
        self, prompts: list[str], *, max_new_tokens: int = 64
    ) -> list[Generation]:
        """Concurrent fan-out with order preserved, reporting throughput via tqdm."""
        from tqdm import tqdm

        gens: list[Generation] = [_EMPTY_GEN] * len(prompts)
        for idx, gen in tqdm(
            self.generate_iter(prompts, max_new_tokens=max_new_tokens),
            total=len(prompts),
            desc="gateway",
            unit="req",
        ):
            gens[idx] = gen
        empty = sum(1 for g in gens if not g.text)
        if empty:
            logger.warning(
                "%d/%d completions were empty (raise COMPTAIL_GATEWAY_MAX_TOKENS "
                "if the reasoning budget is exhausting the completion cap)",
                empty,
                len(gens),
            )
        return gens


class WorkersAIChatBackend(OpenAIChatBackend):
    """WSE Workers AI chat-completions route, sharing gateway fan-out and retry behavior."""

    def generate(self, prompt: str, *, max_new_tokens: int = 64) -> Generation:
        params: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens": self.max_completion_tokens,
        }
        if self.reasoning_effort == "none":
            params["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        elif self.reasoning_effort is not None:
            params["reasoning_effort"] = self.reasoning_effort
        resp = self._client.chat.completions.create(**params)
        choice = resp.choices[0]
        content = choice.message.content or ""
        answer = content.strip().split("\n", 1)[0].strip() if self.first_line_only else content.strip()
        usage = resp.usage
        details = getattr(usage, "completion_tokens_details", None)
        return Generation(
            text=answer,
            n_reasoning_tokens=getattr(details, "reasoning_tokens", None),
            n_output_tokens=getattr(usage, "completion_tokens", None),
            finish_reason=choice.finish_reason,
        )

    def generate_iter(
        self, prompts: list[str], *, max_new_tokens: int = 64
    ) -> Iterator[tuple[int, Generation]]:
        """Keep one project key below its RPM cap and never freeze a 429 as an answer."""
        import openai

        interval = float(os.environ.get("COMPTAIL_WORKERS_MIN_INTERVAL", "2"))
        last_request = 0.0
        for idx, prompt in enumerate(prompts):
            for attempt in range(10):
                time.sleep(max(0.0, interval - (time.monotonic() - last_request)))
                last_request = time.monotonic()
                try:
                    yield idx, self.generate(prompt, max_new_tokens=max_new_tokens)
                    break
                except openai.RateLimitError:
                    if attempt == 9:
                        raise
                    time.sleep(60)


def load_backend(name: str = "vllm", **kwargs) -> ModelBackend:
    """Factory: `load_backend("vllm" | "transformers" | "openai")`."""
    backends = {
        "vllm": VLLMBackend,
        "transformers": TransformersBackend,
        "openai": OpenAIChatBackend,
        "workers-ai": WorkersAIChatBackend,
    }
    if name not in backends:
        raise ValueError(f"unknown backend {name!r}; choose from {sorted(backends)}")
    return backends[name](**kwargs)
