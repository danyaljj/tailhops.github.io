"""Central configuration: paths, infini-gram index, model ids.

Kept deliberately small and importable everywhere. Override via environment
variables so scripts stay parameterless in the common case.
"""

from __future__ import annotations

import os
from pathlib import Path

# Load a repo-root `.env` (e.g. the API-gateway key/base-URL) into the process
# environment before the `os.environ.get` reads below. Guarded so the offline
# test suite still imports cleanly when python-dotenv or the file is absent.
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except ImportError:
    pass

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
# The hosted API has no key/account tier; a generic `python-requests` UA can be
# 403-blocked outright (same as Wikimedia below), so send a descriptive contact
# string. Override to identify your own runs.
INFINIGRAM_USER_AGENT = os.environ.get(
    "COMPTAIL_INFINIGRAM_USER_AGENT",
    "comptail/0.1 (research; https://github.com/comptail; mattebrownrigg@gmail.com)",
)
# Client-side pace: minimum seconds between requests. The hosted API has a
# sustained-rate cap — a long build 403s after a few hundred quick calls, and
# reactive backoff can't ride out a *sustained* cap (it just exhausts retries).
# Pacing requests keeps a full build under the cap; reruns are cache-served so it
# only costs on the first pass. Set 0 to disable (e.g. when self-hosting).
INFINIGRAM_MIN_INTERVAL_S = float(
    os.environ.get("COMPTAIL_INFINIGRAM_MIN_INTERVAL", "0.5")
)

# --- models ------------------------------------------------------------------
# OLMo *base* (not instruct) — corpus-matched to Dolma so frequency is literal.
DEFAULT_MODEL = os.environ.get("COMPTAIL_MODEL", "allenai/OLMo-2-1124-7B")

# --- api gateway (OpenAI-compatible) -----------------------------------------
# For the templated datasets the popularity axis is Wikipedia pageviews (model-
# independent), so a non-Dolma model reached over an HTTP gateway is admissible
# here. Base URL is NOT committed (deployment-specific); set it in `.env`. The
# key reuses the `.env` `WSE_API_KEY`. Reasoning models spend the completion
# budget on hidden reasoning tokens, so the cap is generous and independent of
# the runner's `max_new_tokens`; the endpoint has no server-side batching, so
# requests are fanned out client-side up to GATEWAY_CONCURRENCY.
GATEWAY_BASE_URL = os.environ.get("COMPTAIL_GATEWAY_BASE_URL")
GATEWAY_API_KEY = os.environ.get("WSE_API_KEY")
GATEWAY_MAX_COMPLETION_TOKENS = int(os.environ.get("COMPTAIL_GATEWAY_MAX_TOKENS", "2048"))
GATEWAY_CONCURRENCY = int(os.environ.get("COMPTAIL_GATEWAY_CONCURRENCY", "8"))
GATEWAY_MODEL = os.environ.get("GATEWAY_MODEL", "openai/gpt-5.2")

# --- co-occurrence window for association ------------------------------------
# Token window used when asking infini-gram how often two entities co-occur.
COOCCURRENCE_WINDOW = int(os.environ.get("COMPTAIL_COOC_WINDOW", "50"))

# --- alias expansion (English Wikipedia) -------------------------------------
# Aliases feed the surface-form OR-expansion in infini-gram counts, so an
# entity's frequency reflects every way it is written — under-counting the tail
# here would bias the rareness axis. Responses are cached on disk.
#
# Source is English-Wikipedia *redirects* (every way editors write the entity),
# which resolve the canonical page, carry the Wikidata QID via pageprops, and are
# a richer surface-form set than Wikidata's alias field for frequency counting.
WIKIPEDIA_API_URL = os.environ.get(
    "COMPTAIL_WIKIPEDIA_URL", "https://en.wikipedia.org/w/api.php"
)
WIKIPEDIA_TIMEOUT_S = float(os.environ.get("COMPTAIL_WIKIPEDIA_TIMEOUT", "30"))
# Wikimedia APIs 403 a generic UA; a descriptive contact string is required.
WIKIPEDIA_USER_AGENT = os.environ.get(
    "COMPTAIL_USER_AGENT",
    "comptail/0.1 (research; https://github.com/comptail; mattebrownrigg@gmail.com)",
)
# Cap aliases kept per entity so OR-queries don't explode on high-alias entities.
ALIAS_MAX = int(os.environ.get("COMPTAIL_ALIAS_MAX", "25"))

# --- Wikipedia pageviews (the popularity instrument) -------------------------
# For the templated `wd_advisor` dataset the rareness axis is Wikipedia page
# *popularity*, not literal Dolma frequency: PopQA-style, reproducible, and a
# well-established proxy for pretraining exposure. Pageviews come from the
# Wikimedia REST API, summed over a FIXED month window so the axis is stable
# across rebuilds (the REST metric starts 2015-07). Keyed on `Entity.wiki_title`.
# Responses are cached on disk (zero network on rerun).
PAGEVIEWS_API_URL = os.environ.get(
    "COMPTAIL_PAGEVIEWS_URL",
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article",
)
# Inclusive month bounds (YYYYMM) for the summed window.
PAGEVIEWS_START = os.environ.get("COMPTAIL_PAGEVIEWS_START", "202201")
PAGEVIEWS_END = os.environ.get("COMPTAIL_PAGEVIEWS_END", "202412")
PAGEVIEWS_PROJECT = os.environ.get("COMPTAIL_PAGEVIEWS_PROJECT", "en.wikipedia")
PAGEVIEWS_TIMEOUT_S = float(os.environ.get("COMPTAIL_PAGEVIEWS_TIMEOUT", "30"))
# Wikimedia APIs 403 a generic UA; a descriptive contact string is required.
PAGEVIEWS_USER_AGENT = os.environ.get("COMPTAIL_USER_AGENT", WIKIPEDIA_USER_AGENT)
# Client-side pace between live calls (Wikimedia REST asks for courteous rates).
PAGEVIEWS_MIN_INTERVAL_S = float(os.environ.get("COMPTAIL_PAGEVIEWS_MIN_INTERVAL", "0.1"))

# --- Wikidata Query Service (templated-dataset construction) -----------------
WDQS_URL = os.environ.get("COMPTAIL_WDQS_URL", "https://query.wikidata.org/sparql")
WDQS_TIMEOUT_S = float(os.environ.get("COMPTAIL_WDQS_TIMEOUT", "120"))
WDQS_USER_AGENT = os.environ.get("COMPTAIL_USER_AGENT", WIKIPEDIA_USER_AGENT)
