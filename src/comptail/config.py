"""Paths, endpoints and the pageview window, each overridable by a `COMPTAIL_*` variable."""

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
# Pageview tables and the question census over the paper's 2022-01..2026-10 window.
CENSUS_DIR = Path(os.environ.get("COMPTAIL_CENSUS_DIR",
                                  "/archive/mbrownr1/comptail/pv202201-202610"))

for _d in (DATA_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def model_tag(model: str) -> str:
    """A model id as a lowercase directory name, e.g. `Qwen/Qwen3-8B` -> `qwen-qwen3-8b`."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-").lower() or "model"


# Mirror the `.env` HF_KEY to the HF_TOKEN the HF libraries read, for gated models.
_hf_key = os.environ.get("HF_KEY")
if _hf_key and not os.environ.get("HF_TOKEN"):
    os.environ["HF_TOKEN"] = _hf_key

# --- the WSE gateway, through which GPT-6-Astra was run -------------------------
# Deployment-specific, so the base URL and `WSE_API_KEY` are set in `.env`, not committed.
GATEWAY_BASE_URL = os.environ.get("COMPTAIL_GATEWAY_BASE_URL")
GATEWAY_API_KEY = os.environ.get("WSE_API_KEY")
# The gateway WAF 403s the openai SDK's default UA, so send a benign one.
GATEWAY_USER_AGENT = os.environ.get("COMPTAIL_GATEWAY_USER_AGENT", "comptail/0.1")
# Responses-API reasoning-summary verbosity: "detailed" | "concise" | "auto".
GATEWAY_REASONING_SUMMARY = os.environ.get("COMPTAIL_GATEWAY_REASONING_SUMMARY", "detailed")

# --- web search, for the open-book condition ----------------------------------
SEARCH_TOP_K = int(os.environ.get("COMPTAIL_SEARCH_TOP_K", "5"))
SEARCH_TIMEOUT_S = float(os.environ.get("COMPTAIL_SEARCH_TIMEOUT", "30"))
# Held under a shared lock, so this is the aggregate pace across the loop's threads.
SEARCH_MIN_INTERVAL_S = float(os.environ.get("COMPTAIL_SEARCH_MIN_INTERVAL", "0.2"))
# Live-call ceiling per process, a backstop against a runaway loop rather than a paid quota.
SEARCH_DAILY_CAP = int(os.environ.get("COMPTAIL_SEARCH_DAILY_CAP", "2000000"))
DDGS_REGION = os.environ.get("COMPTAIL_DDGS_REGION", "wt-wt")
# An explicit pool, still never "auto": an explicit list is tried IN ORDER, where "auto" would put
# wikipedia and grokipedia ahead of every general engine on every query (see CLAUDE.md).
DDGS_BACKEND = os.environ.get(
    "COMPTAIL_DDGS_BACKEND",
    "yandex,yahoo,startpage,mojeek,duckduckgo,brave,google,wikipedia,grokipedia",
)

# --- the Wikidata graph and Wikipedia pageviews -------------------------------
# Wikimedia's APIs refuse a generic user agent.
USER_AGENT = os.environ.get("COMPTAIL_USER_AGENT", "comptail/0.1 (research)")
# Cap aliases kept per entity so OR-queries don't explode on high-alias entities.
ALIAS_MAX = int(os.environ.get("COMPTAIL_ALIAS_MAX", "25"))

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
PAGEVIEWS_USER_AGENT = USER_AGENT
# Client-side pace between live calls (Wikimedia REST asks for courteous rates).
PAGEVIEWS_MIN_INTERVAL_S = float(os.environ.get("COMPTAIL_PAGEVIEWS_MIN_INTERVAL", "0.1"))
# No local server answers the REST pageviews API, so a title the pvdump-built cache has never seen
# raises rather than silently reaching Wikimedia; set to "0" to allow the live fallback.
PAGEVIEWS_OFFLINE = os.environ.get("COMPTAIL_PAGEVIEWS_OFFLINE", "1") != "0"

# The graph: a local QLever index of the Wikidata truthy dump (see scripts/qlever_build.sh).
WDQS_URL = os.environ.get("COMPTAIL_WDQS_URL", "http://localhost:7001")
WDQS_TIMEOUT_S = float(os.environ.get("COMPTAIL_WDQS_TIMEOUT", "120"))
WDQS_USER_AGENT = USER_AGENT
# The endpoint for whole-pool scans, which the public endpoint silently truncates at ~48 KB.
WDQS_ENUM_URL = os.environ.get(
    "COMPTAIL_WDQS_ENUM_URL", "http://localhost:7001"
)
WDQS_ENUM_TIMEOUT_S = float(os.environ.get("COMPTAIL_WDQS_ENUM_TIMEOUT", "300"))
