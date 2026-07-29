"""Central configuration — paths, pageview window, and model ids, all overridable via `COMPTAIL_*`
env
vars.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

# Load a repo-root `.env` before the reads below, guarded so the offline suite still imports.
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

# Retrieval conditions, each owning a results subdir under the dataset slug so the two ladders
# never share a directory: results/{model}/{dataset}/{condition}/{effort}/.
CLOSED_BOOK = "closed-book"
OPEN_BOOK = "open-book"


def model_tag(model: str) -> str:
    """Lowercased filesystem-safe slug of a model id for the results/{model}/ subdir and figure
    names (`Qwen/Qwen3-8B` -> `qwen-qwen3-8b`), defined once here because two copies drifted.
    """
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-").lower() or "model"


def out_path_for(
    dataset: str, backend: str, model: str, effort: str | None, *, condition: str = CLOSED_BOOK
) -> Path:
    """Where one run's results are written: a `model/dataset/condition/effort` subdir for sweeps,
    the flat legacy path otherwise, defined once here for the same reason as `model_tag`.
    """
    if backend == "openai" or effort is not None:
        return (
            DATA_DIR / "results" / model_tag(model) / dataset / condition
            / (effort or "default") / f"results_{dataset}.jsonl"
        )
    return DATA_DIR / f"results_{dataset}.jsonl"


# --- models ------------------------------------------------------------------
# OLMo *base* (not instruct) — corpus-matched to Dolma so frequency is literal.
DEFAULT_MODEL = os.environ.get("COMPTAIL_MODEL", "allenai/OLMo-2-1124-7B")

# Default context cap for the in-process vLLM engine, keeping the KV cache off the
# GPU that this study's short prompts never need (an explicit `max_model_len=` wins).
VLLM_MAX_MODEL_LEN = int(os.environ.get("COMPTAIL_VLLM_MAX_MODEL_LEN", "32768"))

# Mirror the `.env` HF_KEY to the HF_TOKEN the HF libraries read, for gated models.
_hf_key = os.environ.get("HF_KEY")
if _hf_key and not os.environ.get("HF_TOKEN"):
    os.environ["HF_TOKEN"] = _hf_key

# --- api gateway (OpenAI-compatible) -----------------------------------------
# Deployment-specific, so the base URL and `WSE_API_KEY` are set in `.env`, not committed.
GATEWAY_BASE_URL = os.environ.get("COMPTAIL_GATEWAY_BASE_URL")
GATEWAY_API_KEY = os.environ.get("WSE_API_KEY")
GATEWAY_MAX_COMPLETION_TOKENS = int(os.environ.get("COMPTAIL_GATEWAY_MAX_TOKENS", "2048"))
GATEWAY_CONCURRENCY = int(os.environ.get("COMPTAIL_GATEWAY_CONCURRENCY", "8"))
# The gateway WAF 403s the openai SDK's default UA, so send a benign one.
GATEWAY_USER_AGENT = os.environ.get("COMPTAIL_GATEWAY_USER_AGENT", "comptail/0.1")
# Responses-API reasoning-summary verbosity: "detailed" | "concise" | "auto".
GATEWAY_REASONING_SUMMARY = os.environ.get("COMPTAIL_GATEWAY_REASONING_SUMMARY", "detailed")
GATEWAY_MODEL = os.environ.get("GATEWAY_MODEL", "openai/gpt-5.2")

# --- alias expansion (English Wikipedia) -------------------------------------
# Aliases come from English-Wikipedia redirects, so the rareness axis is not skewed
# by the one surface form the dataset happens to use.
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
# Pageviews are summed over a FIXED month window so the axis is stable across rebuilds.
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
# Enumeration-only endpoint: WDQS silently cuts a scan this size at 48KB, QLever does not.
WDQS_ENUM_URL = os.environ.get(
    "COMPTAIL_WDQS_ENUM_URL", "https://qlever.cs.uni-freiburg.de/api/wikidata"
)
WDQS_ENUM_TIMEOUT_S = float(os.environ.get("COMPTAIL_WDQS_ENUM_TIMEOUT", "300"))
