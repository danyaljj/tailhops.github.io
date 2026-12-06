"""Fonts, colours, sizes and layout helpers shared by every paper figure."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cbook, font_manager
from matplotlib.patheffects import withStroke
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from mpl_toolkits.mplot3d import art3d, proj3d

from comptail.config import FIGURES_DIR

# The paper's text block is 6.1in wide and its captions are set at 10pt, so figure text is 10pt.
TEXT_WIDTH_IN = 6.1
BODY_PT = 10.0
# The numbers printed above 3D bars are smaller, since at 10pt they run into each other.
VALUE_PT = 7.0
VALUE_GID = "value"
GOLDEN = 1.6180339887

# Each figure's width in the paper, as a fraction of the text width.
PAPER_WIDTHS = {
    "worked_example": 0.9,
    "geomean_rank_headtail_allhops_grid_prefixes": 1.0,
    "accuracy_effort_popularity_3d_qwen_astra": 1.0,
    "accuracy_effort_step_3d_qwen_astra": 1.0,
    "composed_logit": 0.75,
    "accuracy_vs_tokens_astra": 0.8,
    "ladder_popularity_depth_3d": 1.0,
    "ladder_fact_popularity_by_depth": 1.0,
    "open_minus_closed_effort_popularity_3d": 0.62,
    "open_accuracy_3d": 1.0,
    "prefix250_design_grid_seed0": 1.0,
    "accuracy_vs_popularity": 0.5,
    "accuracy_by_popularity": 1.0,
    "answer_transitions": 0.6,
}

# Matplotlib's inferno sampled at .1, .3, .55, .75 and .88.
RAMP = ["#160b39", "#6a176e", "#cc4248", "#f98e09", "#f8cd37"]
INK = "#1f2937"
GRID = "#e5e7eb"

# TeX Gyre Pagella is the paper's body font; the bundled copies are TrueType so the PDF embeds them.
FONT = "TeX Gyre Pagella"
FONT_DIR = Path(__file__).resolve().parent / "fonts"


def use_paper_fonts() -> None:
    """Set matplotlib to draw every figure in the paper's font."""
    known = {f.fname for f in font_manager.fontManager.ttflist}
    for path in sorted(FONT_DIR.glob("*.ttf")):
        if str(path) not in known:
            font_manager.fontManager.addfont(str(path))
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": [FONT, "Palatino", "DejaVu Serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": f"{FONT}:italic",
        "mathtext.bf": f"{FONT}:bold",
        "mathtext.sf": FONT,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def colormap() -> mpl.colors.ListedColormap:
    """Inferno without its near-white top end, which disappears on a white page."""
    return mpl.colors.ListedColormap(mpl.colormaps["inferno"](np.linspace(0.0, 0.9, 256)))


# Qwen's four effort levels, from light (no thinking) to dark (the most thinking).
EFFORT_SHADE = {"none": 0.75, "low": 0.5, "medium": 0.28, "xhigh": 0.05}
EFFORT_COLOR = {effort: mpl.colors.to_hex(colormap()(v)) for effort, v in EFFORT_SHADE.items()}


def decade_label(bucket: str) -> str:
    """The lower edge of a pageview decade, so "d3" becomes $10^{3}$."""
    return rf"$10^{{{int(bucket[1:])}}}$"


def plain_axes(ax) -> None:
    """Remove the top and right spines and put a light horizontal grid behind the data."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def white_panes(ax) -> None:
    """Give a 3D axes white walls with light edges."""
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor("#ffffff")
        pane.set_edgecolor(GRID)


def grid_bars(ax, z: np.ndarray, top: float, labels: bool = False) -> None:
    """Draw a matrix as 3D bars coloured up to `top`, painted back to front so a tall bar behind
    cannot show through a short one, with zeros as flat grey tiles and missing cells left out.
    """
    cmap = colormap()
    for yi, xi in sorted(np.ndindex(z.shape), key=lambda c: c[1] - c[0]):
        height = z[yi, xi]
        order = 2 * (xi - yi + z.shape[0])
        if np.isnan(height):
            continue
        if height == 0:
            ax.bar3d(xi - 0.4, yi - 0.3, 0, 0.8, 0.6, 0, color="#EDE7E3", shade=False,
                     zorder=order)
            continue
        color = cmap(height / top) if height > 0 else "#c4c8cf"
        ax.bar3d(xi - 0.4, yi - 0.3, 0, 0.8, 0.6, height, color=color, edgecolor="white",
                 linewidth=0.3, shade=True, zorder=order)
        if labels:
            text = f"{height:.0f}" if height >= 10 else f"{height:.1f}"
            label = ax.text(xi, yi, height + 0.6, text, ha="center", va="bottom", fontsize=4,
                            color=INK, zorder=100, gid=VALUE_GID)
            label.set_path_effects([withStroke(linewidth=1.2, foreground="#ffffff")])


def set_text_size(fig, pt: float = BODY_PT) -> None:
    """Set every piece of text in the figure to `pt`, except the small value labels on 3D bars."""
    for ax in fig.axes:
        ax.tick_params(which="both", labelsize=pt)
    for text in fig.findobj(Text):
        text.set_fontsize(VALUE_PT if text.get_gid() == VALUE_GID else pt)


def print_size(fig, frac: float, height: float | None = None) -> None:
    """Resize the figure to its printed width in the paper and set its text to the body size."""
    w, h = fig.get_size_inches()
    new_w = frac * TEXT_WIDTH_IN
    fig.set_size_inches(new_w, height if height is not None else h * new_w / w)
    set_text_size(fig)


def bump_all_text(fig, pt: float = 2.0) -> None:
    """Make every piece of text in the figure `pt` points larger, tick labels included."""
    tick_labels = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for which, ticks in (("major", axis.get_major_ticks()),
                                 ("minor", axis.get_minor_ticks())):
                if ticks:
                    axis.set_tick_params(which=which, labelsize=ticks[0].label1.get_fontsize() + pt)
                    tick_labels.update(t for tick in ticks for t in (tick.label1, tick.label2))
    for text in fig.findobj(Text):
        if text not in tick_labels:
            text.set_fontsize(text.get_fontsize() + pt)


def save(fig, name: str, tight: bool = False, pad: float = 0.03, scale: float = 1.0) -> None:
    """Size the figure for its slot in the paper, report any clashing text, and write the PDF."""
    # A figure too dense for its slot is drawn `scale` times larger, so its text prints smaller.
    target = PAPER_WIDTHS[name] * scale * TEXT_WIDTH_IN
    print_size(fig, PAPER_WIDTHS[name] * scale, height=target / GOLDEN)
    box = {}
    if tight:
        # Cropping changes the size, so resize until the cropped figure has the slot's size.
        box = {"bbox_inches": "tight", "pad_inches": pad}
        for _ in range(12):
            fig.canvas.draw()
            crop = fig.get_tightbbox(fig.canvas.get_renderer())
            w, h = crop.width + 2 * pad, crop.height + 2 * pad
            if abs(w - target) < 0.005 and abs(h - target / GOLDEN) < 0.005:
                break
            fw, fh = fig.get_size_inches()
            fig.set_size_inches(fw * target / w, fh * (target / GOLDEN) / h)
    write(fig, name, box, check_canvas=not tight)


def write(fig, name: str, box: dict | None = None, check_canvas: bool = True) -> None:
    """Report clashing text, then write the figure to figures/{name}.pdf."""
    for problem in text_problems(fig, check_canvas):
        print(f"[{name}] {problem}", flush=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.pdf", **(box or {}))
    plt.close(fig)
    print("wrote", FIGURES_DIR / f"{name}.pdf", flush=True)


# Checking for overlapping text.

def _extent(text, renderer):
    """The drawn box of a text, projecting a 3D text to the screen first."""
    if isinstance(text, art3d.Text3D) and text.axes is not None:
        x, y, _ = proj3d.proj_transform(text._x, text._y, text._z, text.axes.M)
        with cbook._setattr_cm(text, _x=x, _y=y):
            return text.get_window_extent(renderer)
    return text.get_window_extent(renderer)


def _corners(text, renderer):
    """The four corners of a text's (possibly rotated) box in pixels, or None if it is not drawn."""
    box = _extent(text, renderer)
    if box.width <= 0 or box.height <= 0 or not all(map(math.isfinite, box.bounds)):
        return None
    angle = text.get_rotation()
    if angle % 90 == 0:
        return np.array([[box.x0, box.y0], [box.x1, box.y0], [box.x1, box.y1], [box.x0, box.y1]])
    text.set_rotation(0)
    flat = _extent(text, renderer)
    text.set_rotation(angle)
    cx, cy = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
    w, h, t = flat.width / 2, flat.height / 2, math.radians(angle)
    rotation = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    return np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) @ rotation.T + [cx, cy]


def _overlap(a, b, tol: float) -> bool:
    """Whether two convex quadrilaterals overlap by more than `tol` pixels."""
    for quad in (a, b):
        for i in range(4):
            edge = quad[(i + 1) % 4] - quad[i]
            normal = np.array([-edge[1], edge[0]]) / (np.hypot(*edge) or 1)
            pa, pb = a @ normal, b @ normal
            if min(pa.max(), pb.max()) - max(pa.min(), pb.min()) <= tol:
                return False
    return True


def text_problems(fig, check_canvas: bool = True) -> list[str]:
    """Every pair of overlapping texts in the figure, and every text cut off by its edge."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Tick labels outside an axis's limits exist but are never drawn.
    hidden = set()
    for ax in fig.axes:
        for axis in (getattr(ax, n) for n in ("xaxis", "yaxis", "zaxis") if hasattr(ax, n)):
            lo, hi = sorted(axis.get_view_interval())
            slack = (hi - lo) * 1e-6
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - slack <= tick.get_loc() <= hi + slack:
                    hidden.update((tick.label1, tick.label2))
    texts = []
    for text in fig.findobj(Text):
        if text in hidden or not text.get_visible() or not text.get_text().strip():
            continue
        try:
            corners = _corners(text, renderer)
        except (RuntimeError, ValueError):
            continue
        if corners is not None:
            texts.append((text.get_text().replace("\n", " "), corners))
    problems, tol, canvas = [], 0.5, fig.bbox
    for label, q in texts:
        if check_canvas and (q[:, 0].min() < canvas.x0 - tol or q[:, 1].min() < canvas.y0 - tol
                             or q[:, 0].max() > canvas.x1 + tol
                             or q[:, 1].max() > canvas.y1 + tol):
            problems.append(f"clipped: {label!r}")
    for i, (label_a, a) in enumerate(texts):
        for label_b, b in texts[i + 1:]:
            if _overlap(a, b, tol):
                problems.append(f"overlap: {label_a!r} / {label_b!r}")
    return problems


# Fitting 3D panels into their space.

def drawn_text_box(ax, renderer) -> Bbox:
    """The box around every label of a 3D axes, whose own box is always the full rectangle."""
    boxes = []
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        lo, hi = sorted(axis.get_view_interval())
        slack = (hi - lo) * 1e-6
        boxes += [t.label1.get_window_extent(renderer) for t in axis.get_major_ticks()
                  if t.label1.get_text() and lo - slack <= t.get_loc() <= hi + slack]
        if axis.label.get_text():
            boxes.append(axis.label.get_window_extent(renderer))
    boxes += [_extent(t, renderer) for t in ax.findobj(Text)
              if t.axes is ax and t.get_text().strip() and t.get_visible()]
    return Bbox.union([b for b in boxes if b.width > 0])


def fit_3d_panels(fig, axes, slots, top: float = 1.0, start: float = 1.8,
                  step: float = 0.97) -> None:
    """Zoom each 3D panel as large as its labels allow within its slot (left, right) or
    (left, right, bottom, top), in figure fractions, then centre it there.
    """
    renderer = fig.canvas.get_renderer()
    to_figure = fig.transFigure.inverted()
    for ax in axes:
        # A panel moved over its neighbour would otherwise cover it with its white background.
        ax.patch.set_visible(False)
    for ax, slot in zip(axes, slots, strict=True):
        left, right, low, high = slot if len(slot) == 4 else (*slot, None, top)
        aspect, zoom = ax._box_aspect, start
        while zoom > 0.3:
            ax.set_box_aspect(aspect, zoom=zoom)
            fig.canvas.draw()
            box = drawn_text_box(ax, renderer).transformed(to_figure)
            if box.width <= right - left and (low is None or box.height <= high - low):
                break
            zoom *= step
        pos = ax.get_position()
        dx = (left + right) / 2 - (box.x0 + box.x1) / 2
        dy = (min(0.0, high - box.y1) if low is None
              else (low + high) / 2 - (box.y0 + box.y1) / 2)
        ax.set_position((pos.x0 + dx, pos.y0 + dy, pos.width, pos.height))


# The four quarters of a 2x2 figure, as slots for `fit_for_paper`.
QUARTERS = [(x + 0.01, x + 0.49, y + 0.02, y + 0.48) for y in (0.5, 0.0) for x in (0.0, 0.5)]


def fit_for_paper(fig, name: str, axes, slots, scale: float = 1.0) -> None:
    """Size a 3D figure for its slot in the paper, then fit each panel into its own slot."""
    frac = PAPER_WIDTHS[name] * scale
    print_size(fig, frac, height=frac * TEXT_WIDTH_IN / GOLDEN)
    fit_3d_panels(fig, axes, slots)
