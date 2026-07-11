"""Templated 2-hop dataset construction from the Wikidata Query Service.

Unlike the natural-language loaders (2Wiki / MuSiQue), this stage *manufactures*
items: it holds a single question **template** fixed and perturbs only the
entities, so any downstream accuracy difference is attributable to entity
popularity rather than phrasing (the PopQA / GSM-Symbolic recipe, lifted to two
hops). A ``ChainSchema`` pins the two Wikidata relations and the surface
templates; a SPARQL query enumerates every clean ``head -> bridge -> answer``
chain; each row becomes a fully-populated :class:`TwoHopItem`.

Flagship schema ``wd_advisor``:

    Q: "Who was the doctoral advisor of the author of [WORK]?"
    head   = [WORK]          --author (P50)-->   bridge = author  (unstated)
    bridge = author          --advisor (P184)--> answer = advisor (the tail axis)

The SPARQL enforces clean single-valued gold server-side (the work has exactly
one author; the author exactly one advisor) and requires an English-Wikipedia
sitelink on all three entities — needed both so the entities are recognizable and
so the pageviews instrument has a title to count. Labels + altLabels + the enwiki
title come straight from Wikidata, so items are emitted already alias-expanded
(``aliases_expanded=True``); the Wikipedia-redirect alias stage is skipped.

This module is import-safe and testable: the row->item mapping is pure
(:func:`binding_to_item`), and only :func:`run_sparql` / :func:`build_items` touch
the network.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import requests

from comptail.config import ALIAS_MAX, WDQS_TIMEOUT_S, WDQS_URL, WDQS_USER_AGENT
from comptail.data.schema import Entity, TwoHopItem

_RETRY_STATUSES = {429, 500, 502, 503, 504}
_MAX_RETRIES = 5
_ENWIKI = "https://en.wikipedia.org/"


@dataclass(frozen=True)
class ChainSchema:
    """A fixed 2-hop template: two Wikidata relations + the surface strings.

    ``head --r1_pid--> bridge --r2_pid--> answer``. The templates take entity
    *names* (clean rdfs labels) and produce the 2-hop question and its two
    single-hop controls. New schemas (founder/place-of-death, etc.) are just new
    instances — the builder and SPARQL are schema-driven.
    """

    key: str
    r1_pid: str
    r2_pid: str
    question_tmpl: str
    sub_q_a_tmpl: str
    sub_q_b_tmpl: str
    reasoning_type: str = "2hop_template"
    # Which hop to anchor the SPARQL on — WDQS is order-sensitive, so we must lead
    # with the *selective* triple. "r2" is right when the 2nd relation is rare
    # (advisor P184, ~14k edges); "r1" leads with the work + its author, right when
    # the 2nd relation is ubiquitous (place of birth P19, ~10M edges) and anchoring
    # on it would scan the whole graph and time out.
    lead: str = "r2"
    # Enforce single-valued gold (one bridge per head, one answer per bridge) with
    # a SPARQL ``FILTER NOT EXISTS``. Cheap when anchored on a rare relation, but a
    # per-row correlated subquery that times WDQS out when streaming millions of
    # P50 edges — so the P19 schema sets this False and single-valuedness is
    # enforced in Python instead (:func:`items_from_bindings`), which is safe
    # either way (a no-op when the query already guarantees it).
    enforce_single: bool = True
    # Which entity the diverse builder de-clusters on so its pageviews aren't
    # dominated by a few hubs. "bridge": one item per author (birthplace — a
    # prolific author's whole catalogue would otherwise collapse onto one place).
    # "answer": one item per answer entity (advisor — a famous advisor with many
    # students would otherwise swamp the tail); reproduces the true distinct-answer
    # popularity distribution.
    diversify_by: str = "bridge"

    def question(self, work_name: str) -> str:
        return self.question_tmpl.format(work=work_name)

    def sub_q_a(self, work_name: str) -> str:
        return self.sub_q_a_tmpl.format(work=work_name)

    def sub_q_b(self, author_name: str) -> str:
        return self.sub_q_b_tmpl.format(author=author_name)

    def sparql(self, limit: int | None = None, offset: int = 0) -> str:
        """SPARQL enumerating clean chains with enwiki sitelinks on all 3 nodes.

        The WHERE-clause ordering is chosen by ``lead`` so WDQS starts from the
        selective triple (see the field docstring); the single-valued
        ``FILTER NOT EXISTS`` guards and the enwiki-sitelink requirements are
        identical either way.
        """
        r1_guard = (
            f"\n  FILTER NOT EXISTS {{ ?head wdt:{self.r1_pid} ?bridge2 . "
            f"FILTER(?bridge2 != ?bridge) }}"
            if self.enforce_single else ""
        )
        r2_guard = (
            f"\n  FILTER NOT EXISTS {{ ?bridge wdt:{self.r2_pid} ?answer2 . "
            f"FILTER(?answer2 != ?answer) }}"
            if self.enforce_single else ""
        )
        r1 = f"  ?head wdt:{self.r1_pid} ?bridge .{r1_guard}"
        r2 = f"  ?bridge wdt:{self.r2_pid} ?answer .{r2_guard}"
        head_art = (
            f"  ?headArticle   schema:about ?head   ; schema:isPartOf <{_ENWIKI}> ; "
            f"schema:name ?headTitle ."
        )
        bridge_art = (
            f"  ?bridgeArticle schema:about ?bridge ; schema:isPartOf <{_ENWIKI}> ; "
            f"schema:name ?bridgeTitle ."
        )
        answer_art = (
            f"  ?answerArticle schema:about ?answer ; schema:isPartOf <{_ENWIKI}> ; "
            f"schema:name ?answerTitle ."
        )
        if self.lead == "r1":
            # Lead with the r1 relation (works-with-an-author, indexed), walk out to
            # the 2nd relation, THEN filter by enwiki. The sitelink triples stay
            # last so they test already-bound entities instead of scanning all ~6M
            # enwiki articles up front.
            blocks = [r1, r2, head_art, bridge_art, answer_art]
        else:
            # Anchor on the rare 2nd relation (the advisor default, P184 ~14k).
            blocks = [r2, r1, head_art, bridge_art, answer_art]
        body = "\n".join(blocks)
        tail = ""
        if limit is not None:
            tail = f"\nLIMIT {int(limit)}"
            if offset:
                tail += f"\nOFFSET {int(offset)}"
        return f"""
SELECT ?head ?headLabel ?headAltLabel ?headTitle
       ?bridge ?bridgeLabel ?bridgeAltLabel ?bridgeTitle
       ?answer ?answerLabel ?answerAltLabel ?answerTitle
WHERE {{
{body}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}{tail}
"""


ADVISOR_SCHEMA = ChainSchema(
    key="wd_advisor",
    r1_pid="P50",   # author
    r2_pid="P184",  # doctoral advisor
    question_tmpl="Who was the doctoral advisor of the author of {work}?",
    sub_q_a_tmpl="Who was the author of {work}?",
    sub_q_b_tmpl="Who was the doctoral advisor of {author}?",
    diversify_by="answer",  # de-cluster on the advisor so famous hubs don't swamp
)

# Companion schema: same head->author hop, but the second hop is *place of birth*
# (P19). Unlike a doctoral advisor (a prominent hub), a birthplace is a structural
# leaf — settlements run from megacities to hamlets and every one carries an enwiki
# stub, so the answer axis reaches the deep tail the advisor answers cannot. The
# head is deliberately *not* filtered to obscure: head, bridge and answer each need
# to span tail->dense so the analysis can attribute an accuracy discount to the
# right entity (see analysis/stratification.py).
BIRTHPLACE_SCHEMA = ChainSchema(
    key="wd_birthplace",
    r1_pid="P50",  # author
    r2_pid="P19",  # place of birth
    question_tmpl="Where was the author of {work} born?",
    sub_q_a_tmpl="Who was the author of {work}?",
    sub_q_b_tmpl="Where was {author} born?",
    lead="r1",  # P19 is ubiquitous; anchor on the work + author instead
    enforce_single=False,  # NOT EXISTS over millions of P50 edges times WDQS out
)

SCHEMAS = {s.key: s for s in (ADVISOR_SCHEMA, BIRTHPLACE_SCHEMA)}


# --- pure row -> item mapping (no network) -----------------------------------
def _qid_from_uri(uri: str) -> str | None:
    """`http://www.wikidata.org/entity/Q42` -> `Q42` (None if not an entity IRI)."""
    tail = uri.rsplit("/", 1)[-1]
    return tail if tail.startswith("Q") and tail[1:].isdigit() else None


def _is_bare_qid(s: str) -> bool:
    """True for a bare Wikidata id like ``Q42`` (no label, just the id string)."""
    return bool(s) and s.startswith("Q") and s[1:].isdigit()


def _aliases_from_altlabel(alt: str | None, canonical: str) -> tuple[str, ...]:
    """Split the label service's comma-joined altLabel string into unique forms.

    Drops the canonical name (already `Entity.name`) and caps at ``ALIAS_MAX`` so
    downstream OR-queries stay bounded, mirroring the infini-gram alias path.
    """
    if not alt:
        return ()
    seen: dict[str, None] = {}
    for form in alt.split(", "):
        form = form.strip()
        if form and form != canonical:
            seen.setdefault(form, None)
    return tuple(seen)[:ALIAS_MAX]


def _val(binding: dict, key: str) -> str | None:
    cell = binding.get(key)
    return cell.get("value") if cell else None


def _entity_from_binding(binding: dict, prefix: str) -> Entity:
    name = _val(binding, f"{prefix}Label") or ""
    uri = _val(binding, prefix) or ""
    title = _val(binding, f"{prefix}Title")
    # The WDQS label service intermittently fails to attach a label (notably for
    # VALUES-bound variables) and returns the bare QID as the "label" — which then
    # leaks into the templated question ("Where was Q42 born?"). The enwiki title
    # comes from a different binding (schema:name, not the label service) and is
    # reliable, so fall back to it; only if that's missing too keep the raw QID.
    if _is_bare_qid(name):
        name = title or name
    return Entity(
        name=name,
        qid=_qid_from_uri(uri),
        aliases=_aliases_from_altlabel(_val(binding, f"{prefix}AltLabel"), name),
        wiki_title=title,
    )


def binding_to_item(binding: dict, schema: ChainSchema) -> TwoHopItem | None:
    """Map one SPARQL result row to a fully-populated ``TwoHopItem``.

    Returns None if the head entity has no QID (can't form a stable item_id) or
    any of the three names is empty (an unlabelled node we can't template on).
    """
    head = _entity_from_binding(binding, "head")
    bridge = _entity_from_binding(binding, "bridge")
    answer = _entity_from_binding(binding, "answer")
    if not head.qid or not (head.name and bridge.name and answer.name):
        return None
    return TwoHopItem(
        item_id=f"{schema.key}-{head.qid}",
        dataset=schema.key,
        question=schema.question(head.name),
        head=head,
        bridge=bridge,
        answer=answer,
        sub_q_a=schema.sub_q_a(head.name),
        sub_q_b=schema.sub_q_b(bridge.name),
        reasoning_type=schema.reasoning_type,
        aliases_expanded=True,
    )


def items_from_bindings(bindings: Iterable[dict], schema: ChainSchema) -> list[TwoHopItem]:
    """Map rows to items, enforcing single-valued gold, de-duped on item_id.

    Single-valuedness (one bridge per head, one answer per bridge) is enforced
    here rather than always in SPARQL: schemas whose 2nd relation is ubiquitous
    (P19) drop the expensive ``FILTER NOT EXISTS`` and rely on this pass instead.
    A head with more than one distinct bridge — or a bridge with more than one
    distinct answer — anywhere in the result set is ambiguous gold and dropped
    entirely. For a schema that already guarantees uniqueness server-side every
    group is a singleton, so this is a no-op.
    """
    from collections import defaultdict

    mapped: list[TwoHopItem] = []
    head_bridges: dict[str, set[str | None]] = defaultdict(set)
    bridge_answers: dict[str, set[str | None]] = defaultdict(set)
    for b in bindings:
        item = binding_to_item(b, schema)
        if item is None:
            continue
        mapped.append(item)
        head_bridges[item.head.qid or ""].add(item.bridge.qid)
        bridge_answers[item.bridge.qid or ""].add(item.answer.qid)

    out: dict[str, TwoHopItem] = {}
    for item in mapped:
        if len(head_bridges[item.head.qid or ""]) != 1:
            continue  # head maps to multiple bridges -> ambiguous first hop
        if len(bridge_answers[item.bridge.qid or ""]) != 1:
            continue  # bridge maps to multiple answers -> ambiguous second hop
        out.setdefault(item.item_id, item)
    return list(out.values())


# --- network -----------------------------------------------------------------
def run_sparql(
    query: str,
    url: str = WDQS_URL,
    user_agent: str = WDQS_USER_AGENT,
    timeout_s: float = WDQS_TIMEOUT_S,
    session: requests.Session | None = None,
) -> list[dict]:
    """Run a SPARQL SELECT against WDQS, returning the raw result bindings."""
    import time

    sess = session or requests.Session()
    headers = {"User-Agent": user_agent, "Accept": "application/sparql-results+json"}
    backoff = 1.0
    last_status = 0
    for attempt in range(_MAX_RETRIES + 1):
        # A heavy query can make WDQS drop the socket ("Remote end closed
        # connection") — a transport error, not an HTTP status. Treat it like a
        # retryable status and back off, so a single blip doesn't kill the build.
        try:
            resp = sess.get(
                url, params={"query": query, "format": "json"}, headers=headers, timeout=timeout_s
            )
        except requests.exceptions.RequestException:
            if attempt >= _MAX_RETRIES:
                raise
            time.sleep(min(backoff, 30.0))
            backoff = min(backoff * 2, 30.0)
            continue
        if resp.status_code not in _RETRY_STATUSES:
            resp.raise_for_status()
            # A slow query can be answered with a 200 whose body is truncated
            # mid-stream, so json() raises on a stray control char / cut object.
            # That's transient — retry it like a dropped socket rather than dying.
            try:
                return resp.json()["results"]["bindings"]
            except (ValueError, KeyError):
                if attempt >= _MAX_RETRIES:
                    raise
                time.sleep(min(backoff, 30.0))
                backoff = min(backoff * 2, 30.0)
                continue
        last_status = resp.status_code
        if attempt < _MAX_RETRIES:
            retry_after = resp.headers.get("Retry-After")
            delay = float(retry_after) if retry_after else backoff
            time.sleep(min(delay, 30.0))
            backoff = min(backoff * 2, 30.0)
    raise RuntimeError(f"WDQS returned {last_status} after {_MAX_RETRIES} retries")


def build_items(
    schema: ChainSchema = ADVISOR_SCHEMA,
    limit: int | None = None,
    session: requests.Session | None = None,
) -> list[TwoHopItem]:
    """Enumerate clean chains for a schema and return normalized items.

    ``limit`` bounds the candidate pool (a SPARQL ``LIMIT``); the popularity-
    balanced evaluation subset is selected later by
    ``scripts/stratify_by_popularity.py``, so this pool can be larger than the
    final target.
    """
    bindings = run_sparql(schema.sparql(limit=limit), session=session)
    return items_from_bindings(bindings, schema)


# Occupation QID used to bound the author (bridge) pool in the diverse builder.
WRITER_QID = "Q36180"  # "writer"


def _distinct_bridge_qids(
    schema: ChainSchema, author_type_qid: str, limit: int, session: requests.Session
) -> list[str]:
    """Enumerate distinct qualifying bridges (authors), popularity-agnostic.

    Anchored on ``P106 = author_type_qid`` (a bounded, indexed human set) so WDQS
    never scans the ~10M-edge P19 graph. Requires the bridge to have an enwiki page
    and at least one enwiki-backed r2 target (so a full chain can be formed).

    Deliberately NOT ``SELECT DISTINCT``: DISTINCT forces WDQS to materialize the
    whole distinct set *before* the LIMIT (no early-stop), which streams tens of
    thousands of rows and gets truncated. Instead ``LIMIT`` caps the streamed rows
    and Python de-dupes (order-preserving). The slice is index-ordered, not
    popularity-ordered — the point is *breadth of distinct authors*; the popularity
    sweep itself comes later from stratification over the pageviews.
    """
    query = f"""
SELECT ?bridge WHERE {{
  ?bridge wdt:P106 wd:{author_type_qid} .
  ?bridgeArticle schema:about ?bridge ; schema:isPartOf <{_ENWIKI}> .
  ?bridge wdt:{schema.r2_pid} ?answer .
  ?answerArticle schema:about ?answer ; schema:isPartOf <{_ENWIKI}> .
}}
LIMIT {int(limit)}
"""
    seen: dict[str, None] = {}
    for r in run_sparql(query, session=session):
        qid = _qid_from_uri(_val(r, "bridge") or "")
        if qid:
            seen.setdefault(qid, None)
    return list(seen)


def _chain_sparql_for(schema: ChainSchema, anchor_var: str, qids: list[str]) -> str:
    """Full head/bridge/answer chain rows for a fixed VALUES set of ``anchor_var``.

    Same SELECT shape as :meth:`ChainSchema.sparql`, so :func:`items_from_bindings`
    maps it unchanged. Bounding ``?bridge`` or ``?answer`` by VALUES keeps each
    query cheap regardless of how ubiquitous r2 is. When ``enforce_single`` the
    single-valued ``FILTER NOT EXISTS`` guards are included here too — needed for an
    answer anchor, since a bridge's *other* target may fall outside the VALUES set
    and so escape the Python single-valued check.
    """
    values = " ".join(f"wd:{q}" for q in qids)
    r1_guard = (
        f"\n  FILTER NOT EXISTS {{ ?head wdt:{schema.r1_pid} ?bridge2 . "
        f"FILTER(?bridge2 != ?bridge) }}"
        if schema.enforce_single else ""
    )
    r2_guard = (
        f"\n  FILTER NOT EXISTS {{ ?bridge wdt:{schema.r2_pid} ?answer2 . "
        f"FILTER(?answer2 != ?answer) }}"
        if schema.enforce_single else ""
    )
    return f"""
SELECT ?head ?headLabel ?headAltLabel ?headTitle
       ?bridge ?bridgeLabel ?bridgeAltLabel ?bridgeTitle
       ?answer ?answerLabel ?answerAltLabel ?answerTitle
WHERE {{
  VALUES ?{anchor_var} {{ {values} }}
  ?head wdt:{schema.r1_pid} ?bridge .{r1_guard}
  ?headArticle   schema:about ?head   ; schema:isPartOf <{_ENWIKI}> ; schema:name ?headTitle .
  ?bridge wdt:{schema.r2_pid} ?answer .{r2_guard}
  ?bridgeArticle schema:about ?bridge ; schema:isPartOf <{_ENWIKI}> ; schema:name ?bridgeTitle .
  ?answerArticle schema:about ?answer ; schema:isPartOf <{_ENWIKI}> ; schema:name ?answerTitle .
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}
"""


def _distinct_answer_qids(schema: ChainSchema, limit: int, session: requests.Session) -> list[str]:
    """Enumerate distinct enwiki-linkable answer entities (e.g. advisors).

    Used when the schema de-clusters on the answer. Anchored on r2, which for such
    schemas is rare (advisor P184 ~14k edges), so the distinct set is small and
    ``SELECT DISTINCT`` is safe (unlike the ubiquitous-r2 bridge path).
    """
    query = f"""
SELECT DISTINCT ?answer WHERE {{
  ?bridge wdt:{schema.r2_pid} ?answer .
  ?answerArticle schema:about ?answer ; schema:isPartOf <{_ENWIKI}> .
}}
LIMIT {int(limit)}
"""
    seen: dict[str, None] = {}
    for r in run_sparql(query, session=session):
        qid = _qid_from_uri(_val(r, "answer") or "")
        if qid:
            seen.setdefault(qid, None)
    return list(seen)


def build_items_diverse(
    schema: ChainSchema = BIRTHPLACE_SCHEMA,
    author_type_qid: str = WRITER_QID,
    author_limit: int = 6000,
    batch: int = 40,
    per_bridge: int = 1,
    session: requests.Session | None = None,
) -> list[TwoHopItem]:
    """Build a *bridge-diverse* pool: ~``per_bridge`` items per distinct author.

    A plain ``LIMIT`` over a ubiquitous r2 (P19) clusters hard on a few prolific
    famous authors (Shakespeare's whole catalogue -> Stratford), collapsing the
    three popularity axes. This instead enumerates distinct authors (phase 1) and
    fetches their chains in ``VALUES`` batches (phase 2), keeping only ``per_bridge``
    item(s) per author so the head/bridge/answer axes actually vary. Single-valued
    gold is still enforced by :func:`items_from_bindings` per batch.
    """
    from collections import defaultdict

    sess = session or requests.Session()
    bridges = _distinct_bridge_qids(schema, author_type_qid, author_limit, sess)
    kept_per_bridge: dict[str | None, int] = defaultdict(int)
    seen_ids: set[str] = set()
    out: list[TwoHopItem] = []
    for start in range(0, len(bridges), batch):
        chunk = bridges[start : start + batch]
        try:
            bindings = run_sparql(_chain_sparql_for(schema, "bridge", chunk), session=sess)
        except (requests.exceptions.RequestException, ValueError, RuntimeError) as exc:
            # One oversized/slow batch (e.g. a hyper-prolific author) shouldn't sink
            # the whole build; skip it and keep the authors we can.
            print(f"  [warn] batch {start}-{start + len(chunk)} failed ({exc}); skipping")
            continue
        for item in items_from_bindings(bindings, schema):
            if kept_per_bridge[item.bridge.qid] >= per_bridge or item.item_id in seen_ids:
                continue
            kept_per_bridge[item.bridge.qid] += 1
            seen_ids.add(item.item_id)
            out.append(item)
    return out


def build_items_answer_diverse(
    schema: ChainSchema = ADVISOR_SCHEMA,
    answer_limit: int = 20000,
    batch: int = 100,
    per_answer: int = 1,
    session: requests.Session | None = None,
) -> list[TwoHopItem]:
    """Build an *answer-diverse* pool: ~``per_answer`` items per distinct answer.

    For advisor, a plain ``LIMIT`` over-samples famous advisors (a hub advises many
    students, so their chains dominate) — the built pool then looks far more popular
    than the true distinct-advisor distribution (median ~9.6k, 52% under 10k). This
    enumerates distinct answers (phase 1) and fetches one author->work chain each in
    ``VALUES`` batches (phase 2), reproducing that tail-heavy distribution.
    """
    from collections import defaultdict

    sess = session or requests.Session()
    answers = _distinct_answer_qids(schema, answer_limit, sess)
    kept_per_answer: dict[str | None, int] = defaultdict(int)
    seen_ids: set[str] = set()
    out: list[TwoHopItem] = []
    for start in range(0, len(answers), batch):
        chunk = answers[start : start + batch]
        try:
            bindings = run_sparql(_chain_sparql_for(schema, "answer", chunk), session=sess)
        except (requests.exceptions.RequestException, ValueError, RuntimeError) as exc:
            print(f"  [warn] batch {start}-{start + len(chunk)} failed ({exc}); skipping")
            continue
        for item in items_from_bindings(bindings, schema):
            if kept_per_answer[item.answer.qid] >= per_answer or item.item_id in seen_ids:
                continue
            kept_per_answer[item.answer.qid] += 1
            seen_ids.add(item.item_id)
            out.append(item)
    return out
