"""The one definition of the ordinal condition ramps, kept free of matplotlib so the webapp can
draw a figure's colours without importing `plots`.
"""

from __future__ import annotations

from collections.abc import Sequence

from comptail.config import CLOSED_BOOK, OPEN_BOOK

# Seaborn's rocket and mako sampled over 0.36-0.78, the band where the two stay hue-separable;
# see "Conventions & gotchas" in CLAUDE.md for the gates these were solved against.
ROCKET_RAMP = ["#901D5B", "#BD1655", "#E03143", "#F16445", "#F5946B"]
MAKO_RAMP = ["#3D5195", "#3671A0", "#348EA7", "#39ACAC", "#55CAAD"]
CONDITION_GEOMEAN_RAMP = {CLOSED_BOOK: ROCKET_RAMP, OPEN_BOOK: MAKO_RAMP}

# Redundant shape encoding, so the condition survives greyscale printing and colour-blind vision;
# matplotlib's codes, with the names plotly wants for the same two shapes beside them.
CONDITION_MARKER = {CLOSED_BOOK: "o", OPEN_BOOK: "s"}
MARKER_SHAPE = {"o": "circle", "s": "square"}


def _rgb(hexcolor: str) -> tuple[int, int, int]:
    h = hexcolor.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def sample_ramp(ramp: Sequence[str], n: int) -> list[str]:
    """`n` hexes evenly along a piecewise-linear RGB ramp, i.e. matplotlib's
    `LinearSegmentedColormap.from_list(ramp)` sampled at `linspace(0, 1, n)`.
    """
    if n <= 0:
        return []
    anchors = [_rgb(c) for c in ramp]
    if n == 1 or len(anchors) == 1:
        return [f"#{anchors[0][0]:02X}{anchors[0][1]:02X}{anchors[0][2]:02X}"] * n
    out = []
    for i in range(n):
        pos = i / (n - 1) * (len(anchors) - 1)
        lo = min(int(pos), len(anchors) - 2)
        t = pos - lo
        c = tuple(round(anchors[lo][k] + t * (anchors[lo + 1][k] - anchors[lo][k]))
                  for k in range(3))
        out.append(f"#{c[0]:02X}{c[1]:02X}{c[2]:02X}")
    return out
