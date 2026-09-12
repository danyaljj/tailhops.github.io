"""The progress contract every long data job reports against, so a caller drawing a bar reads real
units of work rather than a clock.
"""

from __future__ import annotations

from typing import Protocol


class PhaseReporter(Protocol):
    """A progress sink, called with a phase name to enter it and again with the units done inside
    it.
    """

    def __call__(self, name: str, done: int = 0, total: int = 0, unit: str = "") -> None:
        ...


def noop(name: str, done: int = 0, total: int = 0, unit: str = "") -> None:
    """The reporter every CLI path gets, so a job nobody is watching costs one call per step."""
