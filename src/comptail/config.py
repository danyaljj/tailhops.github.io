"""Central configuration: paths, infini-gram index, model ids.

Kept deliberately small and importable everywhere. Override via environment
variables so scripts stay parameterless in the common case.
"""

from __future__ import annotations

import os
from pathlib import Path

# --- paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("COMPTAIL_DATA_DIR", ROOT / "data"))
CACHE_DIR = Path(os.environ.get("COMPTAIL_CACHE_DIR", DATA_DIR / "cache"))
FIGURES_DIR = Path(os.environ.get("COMPTAIL_FIGURES_DIR", ROOT / "figures"))

for _d in (DATA_DIR, CACHE_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- infini-gram -------------------------------------------------------------
# Hosted API endpoint + the Dolma index that matches the OLMo pretraining corpus.
# The lite dev index `v4_dolmasample_olmo` is a downloadable sample for offline
# work; use it to avoid rate limits, but note it is NOT the full 3T corpus, so
# counts from it are not the literal frequencies the thesis depends on.
INFINIGRAM_API_URL = os.environ.get(
    "COMPTAIL_INFINIGRAM_URL", "https://api.infini-gram.io/"
)
INFINIGRAM_INDEX = os.environ.get("COMPTAIL_INFINIGRAM_INDEX", "v4_dolma-v1_7_llama")
INFINIGRAM_TIMEOUT_S = float(os.environ.get("COMPTAIL_INFINIGRAM_TIMEOUT", "30"))

# --- models ------------------------------------------------------------------
# OLMo *base* (not instruct) — corpus-matched to Dolma so frequency is literal.
DEFAULT_MODEL = os.environ.get("COMPTAIL_MODEL", "allenai/OLMo-2-1124-7B")

# --- co-occurrence window for association ------------------------------------
# Token window used when asking infini-gram how often two entities co-occur.
COOCCURRENCE_WINDOW = int(os.environ.get("COMPTAIL_COOC_WINDOW", "50"))
