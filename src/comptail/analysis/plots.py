"""Figures for the paper.

  * H1 — accuracy vs. f(bridge) (the fast "preliminary findings" figure).
  * H2 — penalty heatmap / curves across f(bridge) x assoc, per dataset.
  * H3 — CoT/retrieval rescue curve vs. f(bridge).

STATUS: stub. Implement with matplotlib, saving to `config.FIGURES_DIR`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from comptail.config import FIGURES_DIR


def plot_accuracy_vs_bridge_freq(df: Any, out: Path | None = None) -> Path:
    """The H1 preliminary figure: binned 2-hop accuracy vs. log f(bridge)."""
    out = out or (FIGURES_DIR / "h1_accuracy_vs_bridge_freq.png")
    raise NotImplementedError


def plot_penalty_heatmap(df: Any, out: Path | None = None) -> Path:
    """The core H2 figure: compositional penalty over f(bridge) x assoc."""
    out = out or (FIGURES_DIR / "h2_penalty_heatmap.png")
    raise NotImplementedError
