"""Dataset loading and the canonical 2-hop item schema."""

from __future__ import annotations

# The selectable templated datasets; the `*_stratified` / `*_sample` subsets are selectable by
# name but excluded from the `all` default.
DATASETS: list[str] = ["wd_birthplace", "wd_birthplace_stratified", "wd_birthplace_sample"]
BASE_DATASETS: list[str] = ["wd_birthplace"]
