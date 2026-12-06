"""Templated 2-hop split construction: a fixed question template over SPARQL-enumerated Wikidata
chains, so accuracy differences track entity popularity rather than phrasing.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import requests

from comptail.config import (
    WDQS_ENUM_TIMEOUT_S,
    WDQS_ENUM_URL,
)
from comptail.data.naming import DEFAULT_SPLIT, check_node_names, slug_from_nodes
from comptail.data.paths import items_path
from comptail.data.schema import Entity, TwoHopItem
from comptail.data.sparql import (
    ENWIKI,
    PREFIXES,
    fetch_aliases,
    is_bare_qid,
    qid_from_uri,
    run_sparql,
    split_aliases,
    value_of,
)
from comptail.data.split import dump_items


@dataclass(frozen=True)
class ChainSchema:
    """A fixed 2-hop template — ``head --r1_pid--> bridge --r2_pid--> answer`` plus the surface
    strings.
    """

    # Template parameter names, one per node, running head -> bridge -> answer.
    node_names: tuple[str, ...]
    r1_pid: str
    r2_pid: str
    question_tmpl: str
    sub_q_a_tmpl: str
    sub_q_b_tmpl: str
    reasoning_type: str = "2hop_template"
    # Which hop to anchor the SPARQL on: WDQS is order-sensitive, so lead with the
    # selective triple ("r2" when the 2nd relation is rare, "r1" when it is ubiquitous).
    lead: str = "r2"
    # Enforce single-valued gold in SPARQL; set False when the guard is too expensive
    # and let :func:`items_from_bindings` enforce it in Python instead.
    enforce_single: bool = True

    def __post_init__(self) -> None:
        check_node_names(slug_from_nodes(self.node_names), self.node_names)
        if len(self.node_names) != 3:
            raise ValueError(f"{self.key}: a 2-hop schema needs 3 node names")

    @property
    def key(self) -> str:
        """The split slug, which is the chain itself — see "Conventions & gotchas"."""
        return slug_from_nodes(self.node_names)

    @property
    def n_hops(self) -> int:
        return 2

    @property
    def n_entity_nodes(self) -> int:
        """How many nodes carry an enwiki sitelink, which on a 2-hop schema is all of them."""
        return 3

    @property
    def terminal_literal(self) -> bool:
        """A 2-hop schema always ends on an entity, so its answer carries a popularity axis."""
        return False

    def question(self, work_name: str) -> str:
        return self.question_tmpl.format(work=work_name)

    def sub_q_a(self, work_name: str) -> str:
        return self.sub_q_a_tmpl.format(work=work_name)

    def sub_q_b(self, author_name: str) -> str:
        return self.sub_q_b_tmpl.format(author=author_name)

    def sparql(self, limit: int | None = None, offset: int = 0) -> str:
        """SPARQL enumerating clean chains with enwiki sitelinks on all 3 nodes, ordered by
        ``lead``.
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
            f"  ?headArticle   schema:about ?head   ; schema:isPartOf <{ENWIKI}> ; "
            f"schema:name ?headTitle ."
        )
        bridge_art = (
            f"  ?bridgeArticle schema:about ?bridge ; schema:isPartOf <{ENWIKI}> ; "
            f"schema:name ?bridgeTitle ."
        )
        answer_art = (
            f"  ?answerArticle schema:about ?answer ; schema:isPartOf <{ENWIKI}> ; "
            f"schema:name ?answerTitle ."
        )
        if self.lead == "r1":
            # Sitelink triples stay last so they test bound entities rather than scanning enwiki.
            blocks = [r1, r2, head_art, bridge_art, answer_art]
        else:
            # Anchor on the 2nd relation — right when it is the rare, selective one.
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


# Place of birth (P19) is a structural leaf spanning megacities to hamlets, so the
# answer axis reaches the deep tail while head and bridge stay unfiltered.
BIRTHPLACE_SCHEMA = ChainSchema(
    node_names=("work", "author", "birthplace"),
    r1_pid="P50",  # author
    r2_pid="P19",  # place of birth
    question_tmpl="Where was the author of {work} born?",
    sub_q_a_tmpl="Who was the author of {work}?",
    sub_q_b_tmpl="Where was {author} born?",
    lead="r1",  # P19 is ubiquitous; anchor on the work + author instead
    enforce_single=False,  # NOT EXISTS over millions of P50 edges times WDQS out
)

SCHEMAS = {s.key: s for s in (BIRTHPLACE_SCHEMA,)}


# --- pure row -> item mapping (no network) -----------------------------------
def _entity_from_binding(binding: dict, prefix: str) -> Entity:
    name = value_of(binding, f"{prefix}Label") or ""
    uri = value_of(binding, prefix) or ""
    title = value_of(binding, f"{prefix}Title")
    # Both endpoints can return a missing or bare-QID label, so fall back to the
    # reliably-bound enwiki title rather than leak "Where was Q42 born?" into a question.
    if not name or is_bare_qid(name):
        name = title or name
    return Entity(
        name=name,
        qid=qid_from_uri(uri),
        aliases=split_aliases(value_of(binding, f"{prefix}AltLabel"), name),
        wiki_title=title,
    )


def binding_to_item(binding: dict, schema: ChainSchema) -> TwoHopItem | None:
    """Map one SPARQL result row to a ``TwoHopItem``, or None if the head has no QID or any name is
    empty.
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
    """Map rows to items de-duplicated on item_id, dropping any head or bridge with two golds."""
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
def build_items(
    schema: ChainSchema = BIRTHPLACE_SCHEMA,
    limit: int | None = None,
    session: requests.Session | None = None,
) -> list[TwoHopItem]:
    """Enumerate clean chains for a schema and return normalized items, with ``limit`` bounding the
    pool.
    """
    bindings = run_sparql(schema.sparql(limit=limit), session=session)
    return items_from_bindings(bindings, schema)


def _distinct_bridge_qids(
    schema: ChainSchema,
    limit: int | None = None,
    session: requests.Session | None = None,
) -> list[str]:
    """Enumerate **every** distinct bridge whose full chain can be formed, via QLever and
    without a ``LIMIT`` — QID order is fame order, so a bounded pool silently samples the
    head of the Zipf curve and ``limit`` is for smoke tests only.
    """
    tail = f"\nLIMIT {int(limit)}" if limit is not None else ""
    query = PREFIXES + f"""
SELECT DISTINCT ?bridge WHERE {{
  ?head wdt:{schema.r1_pid} ?bridge .
  ?headArticle   schema:about ?head   ; schema:isPartOf <{ENWIKI}> .
  ?bridge wdt:{schema.r2_pid} ?answer .
  ?bridgeArticle schema:about ?bridge ; schema:isPartOf <{ENWIKI}> .
  ?answerArticle schema:about ?answer ; schema:isPartOf <{ENWIKI}> .
}}{tail}
"""
    seen: dict[str, None] = {}
    for r in run_sparql(
        query, url=WDQS_ENUM_URL, timeout_s=WDQS_ENUM_TIMEOUT_S, session=session
    ):
        qid = qid_from_uri(value_of(r, "bridge") or "")
        if qid:
            seen.setdefault(qid, None)
    return list(seen)


def _chain_sparql_for(schema: ChainSchema, anchor_var: str, qids: list[str]) -> str:
    """Full chain rows for a fixed VALUES set of ``anchor_var``, in the same SELECT shape as
    :meth:`ChainSchema.sparql`.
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
  ?headArticle   schema:about ?head   ; schema:isPartOf <{ENWIKI}> ; schema:name ?headTitle .
  ?bridge wdt:{schema.r2_pid} ?answer .{r2_guard}
  ?bridgeArticle schema:about ?bridge ; schema:isPartOf <{ENWIKI}> ; schema:name ?bridgeTitle .
  ?answerArticle schema:about ?answer ; schema:isPartOf <{ENWIKI}> ; schema:name ?answerTitle .
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}
"""


def _chain_bindings_qlever(
    schema: ChainSchema, qids: list[str], session: requests.Session | None = None
) -> list[dict]:
    """Chain rows for a VALUES set of bridges, from QLever, restitched into WDQS's row shape."""
    values = " ".join(f"wd:{q}" for q in qids)
    query = PREFIXES + f"""
SELECT ?head ?headLabel ?headTitle
       ?bridge ?bridgeLabel ?bridgeTitle
       ?answer ?answerLabel ?answerTitle
WHERE {{
  VALUES ?bridge {{ {values} }}
  ?head wdt:{schema.r1_pid} ?bridge .
  ?headArticle   schema:about ?head   ; schema:isPartOf <{ENWIKI}> ; schema:name ?headTitle .
  ?bridge wdt:{schema.r2_pid} ?answer .
  ?bridgeArticle schema:about ?bridge ; schema:isPartOf <{ENWIKI}> ; schema:name ?bridgeTitle .
  ?answerArticle schema:about ?answer ; schema:isPartOf <{ENWIKI}> ; schema:name ?answerTitle .
  OPTIONAL {{ ?head   rdfs:label ?headLabel   . FILTER(LANG(?headLabel)   = "en") }}
  OPTIONAL {{ ?bridge rdfs:label ?bridgeLabel . FILTER(LANG(?bridgeLabel) = "en") }}
  OPTIONAL {{ ?answer rdfs:label ?answerLabel . FILTER(LANG(?answerLabel) = "en") }}
}}
"""
    rows = run_sparql(query, url=WDQS_ENUM_URL, timeout_s=WDQS_ENUM_TIMEOUT_S, session=session)

    ents = {
        qid
        for r in rows
        for p in ("head", "bridge", "answer")
        if (qid := qid_from_uri(value_of(r, p) or ""))
    }
    aliases = fetch_aliases(ents, session)
    for r in rows:
        for p in ("head", "bridge", "answer"):
            qid = qid_from_uri(value_of(r, p) or "")
            if qid and qid in aliases:
                r[f"{p}AltLabel"] = {"type": "literal", "value": aliases[qid]}
    return rows


def attempted_bridge_qids(done_path: Path) -> set[str]:
    """Bridge QIDs already tried by a previous pass, tracked separately from the items jsonl since
    "attempted" != "produced an item".
    """
    if not done_path.exists():
        return set()
    with done_path.open(encoding="utf-8") as fh:
        return {line.strip() for line in fh if line.strip()}


def build_items_diverse(
    schema: ChainSchema = BIRTHPLACE_SCHEMA,
    out_path: Path | str | None = None,
    *,
    fresh: bool = False,
    pool_limit: int | None = None,
    batch: int = 500,
    per_bridge: int | None = 1,
    session: requests.Session | None = None,
    progress_every: int = 5,
) -> list[TwoHopItem]:
    """Build a *bridge-diverse* pool of ~``per_bridge`` items per distinct author (``None`` keeps
    every chain, weighting authors by work count), resumable via ``out_path``'s jsonl +
    ``.bridges_done`` checkpoints.
    """
    from collections import defaultdict

    from comptail.data.split import item_to_dict, load_items

    sess = session or requests.Session()
    out_path = Path(out_path) if out_path is not None else None
    done_path = out_path.with_suffix(".bridges_done") if out_path else None

    if fresh and out_path and done_path:
        out_path.unlink(missing_ok=True)
        done_path.unlink(missing_ok=True)

    # Prior progress: which authors were tried, and which item_ids already exist.
    attempted: set[str] = attempted_bridge_qids(done_path) if done_path else set()
    out: list[TwoHopItem] = (
        load_items(out_path) if out_path and out_path.exists() else []
    )
    seen_ids: set[str] = {it.item_id for it in out}
    kept_per_bridge: dict[str | None, int] = defaultdict(int)
    for it in out:
        kept_per_bridge[it.bridge.qid] += 1

    bridges = _distinct_bridge_qids(schema, limit=pool_limit, session=sess)
    todo = [q for q in bridges if q not in attempted]
    n_batches = (len(todo) + batch - 1) // batch
    print(f"  phase 1: {len(bridges):,} distinct authors")
    if attempted:
        print(
            f"  resuming: {len(attempted):,} already attempted ({len(out):,} items on "
            f"disk) — {len(todo):,} to go"
        )
    print(f"  phase 2: {len(todo):,} authors -> {n_batches:,} chain batches")

    fh = out_path.open("a", encoding="utf-8") if out_path else None
    dfh = done_path.open("a", encoding="utf-8") if done_path else None
    failed: list[str] = []
    try:
        for i, start in enumerate(range(0, len(todo), batch)):
            chunk = todo[start : start + batch]
            try:
                bindings = _chain_bindings_qlever(schema, chunk, session=sess)
            except (requests.exceptions.RequestException, ValueError, RuntimeError) as exc:
                # Deliberately NOT checkpointed: leaving these authors out of
                # .bridges_done is what lets a rerun pick them up.
                failed.extend(chunk)
                print(
                    f"  [warn] batch {i + 1}/{n_batches} failed ({str(exc)[:70]}); "
                    f"will retry on rerun"
                )
                continue
            for item in items_from_bindings(bindings, schema):
                capped = per_bridge is not None and kept_per_bridge[item.bridge.qid] >= per_bridge
                if capped or item.item_id in seen_ids:
                    continue
                kept_per_bridge[item.bridge.qid] += 1
                seen_ids.add(item.item_id)
                out.append(item)
                if fh:
                    fh.write(json.dumps(item_to_dict(item), ensure_ascii=False) + "\n")
            if fh:
                fh.flush()  # durable per batch: a kill loses at most one batch
            if dfh:
                dfh.write("".join(f"{q}\n" for q in chunk))
                dfh.flush()
            if progress_every and (i + 1) % progress_every == 0:
                print(f"  phase 2: batch {i + 1:,}/{n_batches:,} — {len(out):,} items", flush=True)
    finally:
        if fh:
            fh.close()
        if dfh:
            dfh.close()

    if failed:
        pct = 100 * len(failed) / max(len(bridges), 1)
        print(
            f"  [warn] {len(failed):,}/{len(bridges):,} authors ({pct:.1f}%) lost to failed "
            f"batches — RERUN to recover them; the pool is incomplete until this is 0"
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--schema", choices=list(SCHEMAS), default=DEFAULT_SPLIT)
    ap.add_argument(
        "--limit", type=int, default=None, help="cap the SPARQL candidate pool (default: all)"
    )
    ap.add_argument(
        "--diverse", dest="diverse", action="store_true", default=None,
        help="two-phase bridge-diverse builder (default: on when the schema's r2 is "
             "ubiquitous, i.e. lead='r1')",
    )
    ap.add_argument("--no-diverse", dest="diverse", action="store_false")
    ap.add_argument("--pool-limit", type=int, default=None,
                    help="SMOKE TESTS ONLY: cap phase-1 authors. A capped pool is "
                         "popularity-biased (the endpoint returns entities in QID order, "
                         "i.e. famous-first) — never use it to build a real split")
    ap.add_argument("--per-unit", type=int, default=1,
                    help="items kept per author (bridge); 0 = keep ALL works. 1 makes "
                         "items 1:1 with authors so the bridge axis is the true author "
                         "density; 0 weights authors by notable-work count, which "
                         "correlates with popularity (rho=+0.31) and so thins the tail")
    ap.add_argument("--fresh", action="store_true",
                    help="discard the existing items jsonl + resume checkpoint and rebuild")
    args = ap.parse_args()

    schema = SCHEMAS[args.schema]
    # Default the diverse path on when a plain LIMIT would clump on a few prolific authors.
    diverse = (schema.lead == "r1") if args.diverse is None else args.diverse
    out = items_path(schema.key, create=True)
    print(f"[{schema.key}] querying WDQS ({schema.r1_pid} -> {schema.r2_pid})"
          f"{' [diverse by bridge]' if diverse else ''}…")
    if diverse:
        # Checkpoints per batch, so rerunning the same command resumes where it left off.
        items = build_items_diverse(
            schema, out_path=out, fresh=args.fresh,
            pool_limit=args.pool_limit, per_bridge=args.per_unit or None,
        )
    else:
        items = build_items(schema, limit=args.limit)
        dump_items(items, out)

    n_ent = len(items) * 3
    with_alias = sum(bool(e.aliases) for it in items for e in it.entities())
    print(
        f"[{schema.key}] wrote {len(items)} items -> {out}\n"
        f"[{schema.key}] alias coverage: {with_alias}/{n_ent} entities "
        f"({100 * with_alias / n_ent:.1f}% have >=1 Wikidata alias)"
    )
    for it in items[:5]:
        print(f"  {it.item_id}: {it.question}  -> {it.answer.name}")


if __name__ == "__main__":
    main()
