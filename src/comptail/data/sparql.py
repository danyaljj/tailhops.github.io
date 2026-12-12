"""Querying the Wikidata graph, which in practice means the local QLever index."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import cast

import requests

from comptail.config import (
    ALIAS_MAX,
    WDQS_TIMEOUT_S,
    WDQS_URL,
    WDQS_USER_AGENT,
)

# QLever, unlike the public endpoint, predefines no prefixes.
PREFIXES = """PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX wikibase: <http://wikiba.se/ontology#>
PREFIX schema: <http://schema.org/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
"""
ENWIKI = "https://en.wikipedia.org/"
RETRY_STATUSES = {429, 500, 502, 503, 504}
# Past this length a query goes as a POST, to stay under the endpoint's URI limit.
POST_THRESHOLD_CHARS = 2000
# The public query service serves English labels and aliases, which the truthy dump omits.
WDQS_PUBLIC = "https://query.wikidata.org/sparql"
# Items per name query, which keeps a response well under the size WDQS truncates.
NAME_CHUNK = 200


def qid_from_uri(uri: str) -> str | None:
    """`http://www.wikidata.org/entity/Q42` -> `Q42`, or None for anything but an item."""
    tail = uri.rsplit("/", 1)[-1]
    return tail if tail.startswith("Q") and tail[1:].isdigit() else None


def is_bare_qid(text: str) -> bool:
    """Whether a label is just an item's id, as Wikidata shows an item that has no English label."""
    return bool(text) and text.startswith("Q") and text[1:].isdigit()


def value_of(binding: dict, key: str) -> str | None:
    """One variable's value in a result row, or None where the row leaves it unbound."""
    cell = binding.get(key)
    return cell.get("value") if cell else None


def run_sparql(query: str, url: str = WDQS_URL, user_agent: str = WDQS_USER_AGENT,
               timeout_s: float = WDQS_TIMEOUT_S, session: requests.Session | None = None,
               retries: int = 5) -> list[dict]:
    """Run a SELECT and return its rows, retrying with backoff on overload and dropped sockets."""
    session = session or requests.Session()
    headers = {"User-Agent": user_agent, "Accept": "application/sparql-results+json"}
    backoff, status = 1.0, 0
    for attempt in range(retries + 1):
        last = attempt >= retries
        try:
            if len(query) > POST_THRESHOLD_CHARS:
                resp = session.post(url, data={"query": query}, headers=headers,
                                    timeout=timeout_s)
            else:
                resp = session.get(url, params={"query": query, "format": "json"},
                                   headers=headers, timeout=timeout_s)
        except requests.exceptions.RequestException:
            if last:
                raise
        else:
            if resp.status_code not in RETRY_STATUSES:
                resp.raise_for_status()
                # A slow query can come back as a 200 with a truncated body, which is retried.
                try:
                    return cast(list[dict], resp.json()["results"]["bindings"])
                except (ValueError, KeyError):
                    if last:
                        raise
            else:
                status = resp.status_code
                if not last and resp.headers.get("Retry-After"):
                    backoff = float(resp.headers["Retry-After"])
        if not last:
            time.sleep(min(backoff, 30.0))
            backoff = min(backoff * 2, 30.0)
    raise RuntimeError(f"The SPARQL endpoint returned {status} after {retries} retries")


def split_aliases(joined: str | None, canonical: str) -> tuple[str, ...]:
    """The distinct aliases in a comma-joined list, less the canonical name, at most ALIAS_MAX."""
    if not joined:
        return ()
    seen: dict[str, None] = {}
    for form in joined.split(", "):
        form = form.strip()
        if form and form != canonical:
            seen.setdefault(form, None)
    return tuple(seen)[:ALIAS_MAX]


def wikidata_names(qids, session: requests.Session | None = None,
                   cache: Path | None = None) -> dict[str, dict]:
    """Each item's English label and aliases from public WDQS, saved to `cache` after each query."""
    out: dict[str, dict] = json.loads(cache.read_text()) if cache and cache.exists() else {}
    todo = sorted(set(qids) - set(out))
    for i in range(0, len(todo), NAME_CHUNK):
        chunk = todo[i:i + NAME_CHUNK]
        values = " ".join(f"wd:{q}" for q in chunk)
        query = PREFIXES + f"""
SELECT ?e ?label ?alias WHERE {{
  VALUES ?e {{ {values} }}
  OPTIONAL {{ ?e rdfs:label ?label . FILTER(LANG(?label) = "en") }}
  OPTIONAL {{ ?e skos:altLabel ?alias . FILTER(LANG(?alias) = "en") }}
}}
"""
        # An item with no English names still counts as fetched, so it is not asked again.
        found: dict[str, dict] = {q: {"label": None, "aliases": []} for q in chunk}
        for row in run_sparql(query, url=WDQS_PUBLIC, session=session):
            entry = found.get(qid_from_uri(value_of(row, "e") or "") or "")
            if entry is None:
                continue
            entry["label"] = entry["label"] or value_of(row, "label")
            alias = value_of(row, "alias")
            if alias and alias not in entry["aliases"]:
                entry["aliases"].append(alias)
        out |= found
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(out, ensure_ascii=False))
    return out


def fetch_aliases(qids, session: requests.Session | None) -> dict[str, str]:
    """Each item's English aliases, comma-joined, from public WDQS."""
    names = wikidata_names(qids, session)
    return {q: ", ".join(n["aliases"]) for q, n in names.items() if n["aliases"]}