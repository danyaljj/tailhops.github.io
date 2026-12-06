"""Querying the Wikidata graph, which in practice means the local QLever index."""

from __future__ import annotations

import time
from typing import cast

import requests

from comptail.config import (
    ALIAS_MAX,
    WDQS_ENUM_TIMEOUT_S,
    WDQS_ENUM_URL,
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
# Items per alias query, which bounds the VALUES block whatever the batch size of the caller.
ALIAS_CHUNK = 1500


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


def fetch_aliases(qids: list[str], session: requests.Session | None) -> dict[str, str]:
    """Each item's English aliases, comma-joined, asked one block of items at a time."""
    out: dict[str, str] = {}
    for i in range(0, len(qids), ALIAS_CHUNK):
        values = " ".join(f"wd:{q}" for q in qids[i:i + ALIAS_CHUNK])
        query = PREFIXES + f"""
SELECT ?e (GROUP_CONCAT(DISTINCT ?a; separator=", ") AS ?alt) WHERE {{
  VALUES ?e {{ {values} }}
  ?e skos:altLabel ?a . FILTER(LANG(?a) = "en")
}} GROUP BY ?e
"""
        for row in run_sparql(query, url=WDQS_ENUM_URL, timeout_s=WDQS_ENUM_TIMEOUT_S,
                              session=session):
            qid, alt = qid_from_uri(value_of(row, "e") or ""), value_of(row, "alt")
            if qid and alt:
                out[qid] = alt
    return out
