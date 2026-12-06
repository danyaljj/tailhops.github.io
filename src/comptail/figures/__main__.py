"""Draw the paper's figures into figures/: all of them, or the ones named on the command line."""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from comptail.figures import (  # noqa: E402
    appendix,
    corpus,
    effort,
    example,
    ladder,
    logit,
    open_book,
    style,
)

FIGURES = {**example.FIGURES, **corpus.FIGURES, **effort.FIGURES, **logit.FIGURES,
           **ladder.FIGURES, **open_book.FIGURES, **appendix.FIGURES}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", metavar="name",
                        help=f"figures to draw (default: all): {', '.join(FIGURES)}")
    names = parser.parse_args().names or list(FIGURES)
    unknown = sorted(set(names) - set(FIGURES))
    if unknown:
        parser.error(f"unknown figure: {', '.join(unknown)}")
    for name in names:
        # Each figure starts from the same settings, whatever the one before it changed.
        with plt.rc_context():
            style.use_paper_fonts()
            FIGURES[name]()


if __name__ == "__main__":
    main()
