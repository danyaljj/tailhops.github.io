"""BrowseComp as a second, single-question benchmark run through the same effort ladder in both
retrieval conditions.
"""

from __future__ import annotations

# The published ciphertext CSV; `problem`/`answer` are encrypted per row (see CLAUDE.md).
BROWSECOMP_URL = "https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv"

# The eval-side dataset gate, kept out of `run_eval.DATASETS` because those slugs load TwoHopItems.
DATASETS: tuple[str, ...] = ("browsecomp", "browsecomp_sample")

SAMPLE_N = 200
SAMPLE_SEED = 0
