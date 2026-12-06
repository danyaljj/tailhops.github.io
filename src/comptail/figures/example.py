"""Draw the paper's worked example of one 6-hop item: its chain, hop questions and prefix ladder."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.textpath import text_to_path

from comptail.figures import style

# The figure is drawn in points, 396 wide, and keeps its own text sizes rather than the paper's.
WIDTH = 396.0
FONT = style.FONT
INK = "#0b0b0b"
MUTED = "#52514e"
RULE = "#c9c8c2"
NODE_FILL = "#f3f2ef"
BASE = 7.6
LADDER = 7.25
# The height of one row of the prefix ladder.
ROW = 16.0

HOP_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
NODES = ["Oghul\nQaimish", "Güyük\nKhan", "Ögedei\nKhan", "Genghis\nKhan", "Delüün\nBoldog",
         "Mongolia", "Mongolian\ntögrög"]
HOPS = [
    ("spouse", "Who is the\nspouse of\nOghul Qaimish?"),
    ("father", "Who is the\nfather of\nGüyük Khan?"),
    ("father", "Who is the\nfather of\nÖgedei Khan?"),
    ("place of birth", "Where was\nGenghis Khan\nborn?"),
    ("country", "What country\nis Delüün\nBoldog in?"),
    ("currency", "What is the\ncurrency of\nMongolia?"),
]
HEAD = "Oghul Qaimish"
INNER = [("the father of", 3), ("the father of", 2), ("the spouse of", 1)]
ROWS = [
    ("Prefix ($d$=2)", [("Who is the father of", 2), ("the spouse of", 1)], None),
    ("Prefix ($d$=3)", [("Who is the father of", 3), ("the father of", 2), ("the spouse of", 1)],
     None),
    ("Prefix ($d$=4)", [("Where was", 4), *INNER], ("born?", 4)),
    ("Prefix ($d$=5)", [("What country is", 5), ("the birthplace of", 4), *INNER], ("in?", 5)),
    ("Composed", [("What is the currency of", 6), ("the country of", 5),
                  ("the birthplace of", 4), *INNER], None),
]


def tint(color, share=0.26):
    """Mix a hop colour with white so black text stays readable on top of it."""
    rgb = matplotlib.colors.to_rgb(color)
    return tuple(share * c + (1 - share) for c in rgb)


def text_width(text, size, weight="normal"):
    """Return a string's unhinted width in points, which is the figure's data unit."""
    prop = FontProperties(family=FONT, size=size, weight=weight)
    return text_to_path.get_text_width_height_descent(text, prop, ismath=False)[0]


def chip(ax, x, y, text, hop, size=LADDER, pad=1.2, height=11.0):
    """Draw one phrase on its hop's tint with a solid rule beneath, returning the width used."""
    width = text_width(text, size) + 2 * pad
    ax.add_patch(Rectangle((x, y - height / 2), width, height, fc=tint(HOP_COLORS[hop - 1]),
                           ec="none", zorder=1))
    ax.add_patch(Rectangle((x, y - height / 2), width, 1.1, fc=HOP_COLORS[hop - 1], ec="none",
                           zorder=2))
    ax.text(x + pad, y + 0.3, text, size=size, color=INK, va="center", ha="left", zorder=3)
    return width


def draw_chain(ax, top):
    """Draw the node row and one card per hop under its arrow, returning the bottom y."""
    step = WIDTH / len(NODES)
    centers = [step * (i + 0.5) for i in range(len(NODES))]
    node_y, node_h = top - 11.5, 21.0
    half_widths = []
    for i, (cx, name) in enumerate(zip(centers, NODES, strict=True)):
        answer = i == len(NODES) - 1
        weight = "bold" if answer else "normal"
        half = max(text_width(line, BASE, weight) for line in name.split("\n")) / 2 + 3.5
        half_widths.append(half)
        ax.add_patch(FancyBboxPatch((cx - half, node_y - node_h / 2), 2 * half, node_h,
                                    boxstyle="round,pad=0,rounding_size=2.5", fc=NODE_FILL,
                                    ec=INK if answer else RULE, lw=0.9 if answer else 0.6,
                                    zorder=2))
        ax.text(cx, node_y, name, size=BASE, weight=weight, color=INK, ha="center", va="center",
                linespacing=1.08, zorder=3)
    card_top, card_h = node_y - node_h / 2 - 9.0, 48.0
    for i, (relation, question) in enumerate(HOPS):
        color = HOP_COLORS[i]
        start = centers[i] + half_widths[i] + 1.0
        end = centers[i + 1] - half_widths[i + 1] - 1.0
        ax.add_patch(FancyArrowPatch((start, node_y), (end, node_y), arrowstyle="-|>",
                                     mutation_scale=6.5, lw=1.4, color=color, shrinkA=0,
                                     shrinkB=0, zorder=2))
        mid = (start + end) / 2
        ax.plot([mid, mid], [node_y - 1.0, card_top], color=color, lw=0.7, zorder=1)
        left, width = step * (i + 1) - step / 2 + 1.2, step - 2.4
        ax.add_patch(Rectangle((left, card_top - card_h), width, card_h, fc=tint(color), ec="none",
                               zorder=1))
        ax.add_patch(Rectangle((left, card_top - 1.4), width, 1.4, fc=color, ec="none", zorder=2))
        ax.text(left + 2.5, card_top - 7.5, f"Hop {i + 1}", size=6.4, color=MUTED, va="center",
                zorder=3)
        ax.text(left + 2.5, card_top - 15.0, relation, size=BASE, weight="bold", color=INK,
                va="center", zorder=3)
        ax.text(left + 2.5, card_top - 20.5, question, size=7.0, color=INK, va="top",
                linespacing=1.08, zorder=3)
    return card_top - card_h


def draw_ladder(ax, top, gap=1.0, row=ROW, title_row=9.0):
    """Draw each prefix aligned on the shared head so every extra hop extends its row leftwards;
    the composed row is too long for a label beside it, so its label sits on a line above it.
    """
    pad = 1.2
    tail_room = text_width("born?", LADDER) + 2 * pad + gap
    head_w = text_width(HEAD, LADDER, "bold")
    head_x = WIDTH - tail_room - head_w - 1.0
    y = top - row / 2
    for label, phrases, tail in ROWS:
        composed = label == "Composed"
        if composed:
            ax.add_patch(Rectangle((0, y - row / 2 - title_row + 0.6), WIDTH,
                                   row + title_row - 1.2, fc="#f3f2ef", ec="none", zorder=0))
            ax.text(2.0, y + row / 2 - title_row / 2 - 0.4, label, size=6.9, color=INK,
                    weight="bold", va="center", ha="left")
            y -= title_row
        else:
            ax.text(2.0, y, label, size=6.9, color=MUTED, va="center", ha="left",
                    math_fontfamily="custom")
        x = head_x - gap
        for text, hop in reversed(phrases):
            x -= text_width(text, LADDER) + 2 * pad
            chip(ax, x, y, text, hop)
            x -= gap
        ax.text(head_x, y + 0.3, HEAD, size=LADDER, weight="bold", color=INK, va="center", zorder=3)
        after = head_x + head_w + gap
        if tail is None:
            ax.text(after - gap + 0.2, y + 0.3, "?", size=LADDER, color=INK, va="center", zorder=3)
        else:
            chip(ax, after, y, tail[0], tail[1])
        y -= row
    return y + row / 2


def layout(ax, height, top_pad, section):
    """Draw both sections from `top_pad` below the top with `section` points between them,
    returning the y where the ladder ends.
    """
    ax.text(1.2, height - top_pad - 5.0, "Chain (6 hops) and its hop questions", size=BASE,
            weight="bold", color=MUTED, va="center")
    bottom = draw_chain(ax, height - top_pad - 11.0)
    ax.text(1.2, bottom - section, "Prefix and composed questions", size=BASE, weight="bold",
            color=MUTED, va="center")
    return draw_ladder(ax, bottom - section - 5.5)


def worked_example() -> None:
    """Draw the example on a golden-ratio canvas, a quarter of the spare height going between the
    two sections and the rest evenly above and below.
    """
    height = WIDTH / style.GOLDEN
    plt.rcParams.update({"font.family": FONT})
    # A first pass at the tightest spacing measures how much height is spare.
    probe = plt.figure(figsize=(WIDTH / 72, height / 72)).add_axes([0, 0, 1, 1])
    spare = layout(probe, height, 0.0, 8.5)
    plt.close("all")
    fig = plt.figure(figsize=(WIDTH / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, height)
    ax.axis("off")
    layout(ax, height, 3 * spare / 8, 8.5 + spare / 4)
    style.write(fig, "worked_example")


FIGURES = {"worked_example": worked_example}
