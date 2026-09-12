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

# Retrieval conditions, each owning a results subdir under the split slug so the two ladders
# never share a directory: results/{model}/{split}/{condition}/{effort}/.
CLOSED_BOOK = "closed-book"
OPEN_BOOK = "open-book"


def model_tag(model: str) -> str:
    """Lowercased filesystem-safe slug of a model id for the results/{model}/ subdir and figure
    names (`Qwen/Qwen3-8B` -> `qwen-qwen3-8b`), defined once here because two copies drifted.
    """
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-").lower() or "model"


# `out_path_for` lives in `data/paths.py`, which needs the hop registry this module must not
# import.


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

# --- web search tool (the agentic retrieval condition) -----------------------
# Search runs through the `ddgs` library, so there is no key, endpoint, or server to configure.
SEARCH_TOP_K = int(os.environ.get("COMPTAIL_SEARCH_TOP_K", "5"))
SEARCH_TIMEOUT_S = float(os.environ.get("COMPTAIL_SEARCH_TIMEOUT", "30"))
# Held under a shared lock, so this is the aggregate pace across the loop's threads.
SEARCH_MIN_INTERVAL_S = float(os.environ.get("COMPTAIL_SEARCH_MIN_INTERVAL", "0.2"))
# Hard turn cap per episode, bounding the loop independently of the thinking budget.
SEARCH_MAX_TURNS = int(os.environ.get("COMPTAIL_SEARCH_MAX_TURNS", "4"))
# Live-call ceiling per process, a runaway-loop backstop rather than a paid quota.
SEARCH_DAILY_CAP = int(os.environ.get("COMPTAIL_SEARCH_DAILY_CAP", "2000000"))
DDGS_REGION = os.environ.get("COMPTAIL_DDGS_REGION", "wt-wt")
# An explicit pool, still never "auto": an explicit list is tried IN ORDER, where "auto" would put
# wikipedia and grokipedia ahead of every general engine on every query (see CLAUDE.md).
DDGS_BACKEND = os.environ.get(
    "COMPTAIL_DDGS_BACKEND",
    "yandex,yahoo,startpage,mojeek,duckduckgo,brave,google,wikipedia,grokipedia",
)

# --- alias expansion (English Wikipedia) -------------------------------------
# Aliases come from English-Wikipedia redirects, so the rareness axis is not skewed
# by the one surface form the split happens to use.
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
# Agent class summed into the axis; a `+`-joined set is a dump rebuild, since spider ended 2023-02.
PAGEVIEWS_AGENT = os.environ.get("COMPTAIL_PAGEVIEWS_AGENT", "automated+user")
# Slots read after the primary misses, in order, since a bot-inflated count beats no count at all.
PAGEVIEWS_FALLBACK_AGENTS = tuple(
    a.strip()
    for a in os.environ.get("COMPTAIL_PAGEVIEWS_FALLBACK_AGENTS", "all-agents").split(",")
    if a.strip() and a.strip() != PAGEVIEWS_AGENT
)
PAGEVIEWS_TIMEOUT_S = float(os.environ.get("COMPTAIL_PAGEVIEWS_TIMEOUT", "30"))
# Wikimedia APIs 403 a generic UA; a descriptive contact string is required.
PAGEVIEWS_USER_AGENT = os.environ.get("COMPTAIL_USER_AGENT", WIKIPEDIA_USER_AGENT)
# Client-side pace between live calls (Wikimedia REST asks for courteous rates).
PAGEVIEWS_MIN_INTERVAL_S = float(os.environ.get("COMPTAIL_PAGEVIEWS_MIN_INTERVAL", "0.1"))
# No local server answers the REST pageviews API, so a title the pvdump-built cache has never seen
# raises rather than silently reaching Wikimedia; set to "0" to allow the live fallback.
PAGEVIEWS_OFFLINE = os.environ.get("COMPTAIL_PAGEVIEWS_OFFLINE", "1") != "0"

# --- Wikidata Query Service (templated-split construction) -----------------
WDQS_URL = os.environ.get("COMPTAIL_WDQS_URL", "http://localhost:7001")
WDQS_TIMEOUT_S = float(os.environ.get("COMPTAIL_WDQS_TIMEOUT", "120"))
WDQS_USER_AGENT = os.environ.get("COMPTAIL_USER_AGENT", WIKIPEDIA_USER_AGENT)
# Enumeration-only endpoint: WDQS silently cuts a scan this size at 48KB, QLever does not.
WDQS_ENUM_URL = os.environ.get(
    "COMPTAIL_WDQS_ENUM_URL", "http://localhost:7001"
)
WDQS_ENUM_TIMEOUT_S = float(os.environ.get("COMPTAIL_WDQS_ENUM_TIMEOUT", "300"))
