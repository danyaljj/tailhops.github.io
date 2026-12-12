"""Each model family's recommended sampling settings, as its model card gives them."""

from __future__ import annotations

from typing import Any


def sampling_config(model: str, thinking: bool, seed: int = 0) -> dict[str, Any]:
    """The sampling settings for `model`, with thinking on or off."""
    name = model.lower()
    if "gpt-oss" in name:
        settings = {"temperature": 1.0, "top_p": 1.0}
    elif "qwen3.8" in name:
        if thinking:
            settings = {"temperature": 1.0, "top_p": 0.95, "presence_penalty": 0.0}
        else:
            settings = {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5}
        settings |= {"top_k": 20, "min_p": 0.0}
    else:
        raise ValueError(f"no sampling settings for {model}")
    return {**settings, "seed": seed}
