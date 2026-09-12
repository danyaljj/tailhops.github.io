"""The Wikidata property graph as chain skeletons: every ordered relation combination, scored by
the pool it would project, so the screener has candidates nobody had to think of.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import re
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import IO, TypeVar

import requests

from comptail.config import DATA_DIR, WDQS_ENUM_TIMEOUT_S, WDQS_ENUM_URL
from comptail.data.chains import ChainSpec
from comptail.data.templated import _val, run_sparql

# The enumeration endpoint needs the wikibase vocabulary, which `templated._PREFIXES` omits.
PREFIXES = """PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX wikibase: <http://wikiba.se/ontology#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX schema: <http://schema.org/>
"""

RELGRAPH_DIR = DATA_DIR / "relgraph"
PROPERTIES_CSV = RELGRAPH_DIR / "properties.csv"
SIGNATURES_CSV = RELGRAPH_DIR / "signatures.csv"
CLASSES_CSV = RELGRAPH_DIR / "classes.csv"
INVERSE_CSV = RELGRAPH_DIR / "inverse.csv"
SKELETONS_CSV = RELGRAPH_DIR / "skeletons.csv"

_ENWIKI = "https://en.wikipedia.org/"

# A hop traverses an entity; only the terminal may land on a literal, per `ChainSpec`.
ENTITY_DT = "WikibaseItem"
LITERAL_DTS: tuple[str, ...] = ("Time",)

# A property below this many truthy triples cannot carry a pool whatever it composes with.
MIN_PROPERTY_ROWS = 1_000
# Classes kept per side, which sets the resolution of every composability estimate downstream.
SIGNATURE_TOP_K = 60
# A hop multi-valued for most subjects loses those chains to the unambiguous-gold rule.
MIN_SINGLE_FRAC = 0.5
# A relation taking fewer distinct values than this has no popularity axis to stratify; the floor
# is set by the weakest shipped pool (P61, 10,822) so the prior passes every built pool through.
MIN_DISTINCT_OBJECTS = 10_000
# What a pair must project before it is worth spending 3-hop enumeration on, set well below any
# usable pool because the estimate runs 3.6x-75x low against the pools whose real size is known.
MIN_EST_POOL_FOR_EXTENSION = 100
# Entities per QLever round trip when labelling classes, matching `chains.py`'s batching.
_LABEL_BATCH = 400
# A property the endpoint times out on is a gap worth seconds, not the ~5 minutes the default
# retry ladder spends before giving up on it; a whole-graph scan is worth waiting for.
PROPERTY_RETRIES = 1
SCAN_RETRIES = 5
# How often the property csv is rewritten, which bounds what a walltime kill costs.
_SAVE_EVERY = 10


@dataclass(frozen=True)
class Property:
    """One Wikidata property with the graph statistics every skeleton estimate is built from."""

    pid: str
    label: str
    datatype: str
    n_rows: int = 0
    n_subjects: int = 0
    n_objects: int = 0
    n_single: int = 0
    n_sitelinked_subj: int = 0
    n_sitelinked_obj: int = 0

    @property
    def entity_valued(self) -> bool:
        return self.datatype == ENTITY_DT

    @property
    def counted(self) -> bool:
        """Whether the per-property pass has already measured this one, so a resume can skip it."""
        return self.n_subjects > 0 and self.n_objects > 0

    @property
    def single_frac(self) -> float:
        """Share of subjects with exactly one value, i.e. surviving the unambiguous-gold rule."""
        return self.n_single / self.n_subjects if self.n_subjects else 0.0

    @property
    def fanout(self) -> float:
        return self.n_rows / self.n_subjects if self.n_subjects else 0.0

    @property
    def subj_sitelink_frac(self) -> float:
        """Share of rows whose subject has an enwiki article, which every entity node needs."""
        return self.n_sitelinked_subj / self.n_rows if self.n_rows else 0.0

    @property
    def obj_sitelink_frac(self) -> float:
        return self.n_sitelinked_obj / self.n_rows if self.n_rows else 0.0


# `pid -> qid -> count`, the class distribution of one side of a property.
Signature = dict[str, dict[str, int]]

_FIELDS = tuple(f.name for f in fields(Property))


def _ask(
    query: str, session: requests.Session | None = None, timeout: float | None = None,
    retries: int = SCAN_RETRIES,
) -> list[dict]:
    """Run one graph query against the enumeration endpoint."""
    return run_sparql(PREFIXES + query, url=WDQS_ENUM_URL,
                      timeout_s=timeout or WDQS_ENUM_TIMEOUT_S, session=session, retries=retries)


def _qid(uri: str) -> str:
    return uri.rsplit("/", 1)[-1]


def _with(prop: Property, **kw: object) -> Property:
    return Property(**{**asdict(prop), **kw})  # type: ignore[arg-type]


# --- the graph, fetched -------------------------------------------------------
def fetch_properties(session: requests.Session | None = None) -> dict[str, Property]:
    """Every Wikidata property with its datatype, label and whole-graph usage count."""
    props: dict[str, Property] = {}
    for r in _ask(
        "SELECT ?p ?dt (SAMPLE(?l) AS ?lab) WHERE {\n"
        "  ?p wikibase:propertyType ?dt .\n"
        '  OPTIONAL { ?p rdfs:label ?l . FILTER(LANG(?l) = "en") }\n'
        "} GROUP BY ?p ?dt", session
    ):
        pid = _qid(_val(r, "p") or "")
        props[pid] = Property(pid=pid, label=_val(r, "lab") or pid,
                              datatype=(_val(r, "dt") or "").rsplit("#", 1)[-1])
    # One grouped scan over every truthy triple, which QLever answers in seconds where 13,800
    # per-property counts would take an hour.
    for r in _ask("SELECT ?p (COUNT(*) AS ?n) WHERE {\n"
                  "  ?p ^wikibase:directClaim ?prop . ?s ?p ?o .\n"
                  "} GROUP BY ?p", session):
        pid = _qid(_val(r, "p") or "")
        if pid in props:
            props[pid] = _with(props[pid], n_rows=int(_val(r, "n") or 0))
    return props


def fetch_single_valued(
    pid: str, session: requests.Session | None = None, timeout: float | None = None
) -> tuple[int, int]:
    """`(subjects, subjects with one value)`, the dominant cut on every pool built so far."""
    rows = _ask(
        "SELECT (COUNT(*) AS ?subj) (SUM(IF(?k = 1, 1, 0)) AS ?single) WHERE {\n"
        f"  {{ SELECT ?s (COUNT(DISTINCT ?o) AS ?k) WHERE {{ ?s wdt:{pid} ?o }} GROUP BY ?s }}\n"
        "}", session, timeout, PROPERTY_RETRIES)
    row = rows[0] if rows else {}
    return int(_val(row, "subj") or 0), int(_val(row, "single") or 0)


def fetch_distinct_objects(
    pid: str, session: requests.Session | None = None, timeout: float | None = None
) -> int:
    """How many distinct values a relation takes, which is the axis a hop can be stratified on."""
    rows = _ask(f"SELECT (COUNT(DISTINCT ?o) AS ?n) WHERE {{ ?s wdt:{pid} ?o }}",
                session, timeout, PROPERTY_RETRIES)
    return int(_val(rows[0], "n") or 0) if rows else 0


def fetch_sitelinked(
    pid: str, session: requests.Session | None = None, timeout: float | None = None
) -> tuple[int, int]:
    """`(rows whose subject has an enwiki article, rows whose object has one)` for one property."""
    counts = []
    for var in ("?s", "?o"):
        rows = _ask(
            f"SELECT (COUNT(*) AS ?n) WHERE {{\n  ?s wdt:{pid} ?o .\n"
            f"  ?art schema:about {var} ; schema:isPartOf <{_ENWIKI}> .\n}}", session, timeout,
            PROPERTY_RETRIES)
        counts.append(int(_val(rows[0], "n") or 0) if rows else 0)
    return counts[0], counts[1]


def fetch_signature(
    pid: str, side: str, session: requests.Session | None = None, timeout: float | None = None
) -> dict[str, int]:
    """The `P31` class distribution of one side of one property, capped at `SIGNATURE_TOP_K`."""
    var = "?s" if side == "subj" else "?o"
    rows = _ask(
        f"SELECT ?c (COUNT(*) AS ?n) WHERE {{\n  ?s wdt:{pid} ?o . {var} wdt:P31 ?c .\n"
        f"}} GROUP BY ?c ORDER BY DESC(?n) LIMIT {SIGNATURE_TOP_K}", session, timeout,
        PROPERTY_RETRIES)
    return {_qid(_val(r, "c") or ""): int(_val(r, "n") or 0) for r in rows}


def fetch_class_sizes(session: requests.Session | None = None) -> dict[str, int]:
    """How many entities instantiate each class, the denominator of every composability estimate."""
    rows = _ask("SELECT ?c (COUNT(*) AS ?n) WHERE { ?s wdt:P31 ?c } GROUP BY ?c", session)
    return {_qid(_val(r, "c") or ""): int(_val(r, "n") or 0) for r in rows}


def fetch_class_labels(
    qids: Sequence[str], session: requests.Session | None = None
) -> dict[str, str]:
    """English labels for the classes a skeleton names its head after, batched per round trip."""
    out: dict[str, str] = {}
    for i in range(0, len(qids), _LABEL_BATCH):
        values = " ".join(f"wd:{q}" for q in qids[i:i + _LABEL_BATCH] if q)
        if not values:
            continue
        for r in _ask(f"SELECT ?c ?l WHERE {{ VALUES ?c {{ {values} }}\n"
                      '  ?c rdfs:label ?l . FILTER(LANG(?l) = "en") }', session):
            out[_qid(_val(r, "c") or "")] = _val(r, "l") or ""
    return out


def fetch_inverse_pairs(session: requests.Session | None = None) -> set[tuple[str, str]]:
    """Property pairs Wikidata declares inverse, which compose back to the head rather than on."""
    out: set[tuple[str, str]] = set()
    for r in _ask("SELECT ?a ?b WHERE { ?a wdt:P1696 ?b }", session):
        a, b = _qid(_val(r, "a") or ""), _qid(_val(r, "b") or "")
        out |= {(a, b), (b, a)}
    return out


# --- the estimate, computed offline -------------------------------------------
def _fracs(counts: dict[str, int]) -> dict[str, float]:
    total = sum(counts.values())
    return {c: n / total for c, n in counts.items()} if total else {}


def hit_rates(
    subj_sig: dict[str, int], subjects: int, class_sizes: dict[str, int]
) -> dict[str, float]:
    """Per class, the share of its members carrying this property, precomputed once per property."""
    out = {}
    for qid, frac in _fracs(subj_sig).items():
        size = class_sizes.get(qid, 0)
        if size:
            out[qid] = min(1.0, subjects * frac / size)
    return out


def reach(obj_fracs: dict[str, float], hits: dict[str, float]) -> float:
    """Probability a random object of one property is also a subject of the next, estimated by
    where the two sides land in the class hierarchy.
    """
    return sum(frac * hits[qid] for qid, frac in obj_fracs.items() if qid in hits)


@dataclass(frozen=True)
class Skeleton:
    """One ordered relation combination, the pool it projects, and why it cannot be used."""

    relations: str
    labels: str
    n_hops: int
    est_rows: float
    est_pool: float
    reach_min: float
    single_min: float
    sitelink_min: float
    head_rows: int
    head_class: str
    min_objects: int
    terminal_literal: bool
    reject: str

    @property
    def viable(self) -> bool:
        return not self.reject

    @property
    def pids(self) -> tuple[str, ...]:
        return tuple(self.relations.split(">"))


# The properties whose repetition is a LADDER rather than a loop, i.e. a containment, a sequence
# or a part-of that composes with itself into a natural question — see "Conventions & gotchas".
LADDER_PIDS: frozenset[str] = frozenset({"P131", "P155", "P156", "P361"})
# How deep one ladder may run before the surface has no ordinal left to name its rungs.
MAX_LADDER_REPEATS = 3
# Relations no English question can be asked about, each with the reason, so a chain crossing one
# is rejected by name rather than by a silent filter — see "Conventions & gotchas".
UNASKABLE: dict[str, str] = {
    # Wikimedia's own content plumbing — categories, lists, templates, portals, and the
    # reference-work links that read the same way.
    "P971": "wikipedia_internal",  # category combines topics
    "P1343": "wikipedia_internal",  # described by source
    "P5008": "wikipedia_internal",  # on focus list of Wikimedia project
    "P4224": "wikipedia_internal",  # category contains
    "P301": "wikipedia_internal",  # category's main topic
    "P910": "wikipedia_internal",  # topic's main category
    "P360": "wikipedia_internal",  # is a list of
    "P1753": "wikipedia_internal",  # list related to category
    "P1754": "wikipedia_internal",  # category related to list
    "P1423": "wikipedia_internal",  # template has topic
    "P1424": "wikipedia_internal",  # topic has template
    "P7867": "wikipedia_internal",  # category for maps or plans
    "P1464": "wikipedia_internal",  # category for people born here
    "P2354": "wikipedia_internal",  # has list
    "P7782": "wikipedia_internal",  # category for ship name
    "P1792": "wikipedia_internal",  # category of associated people
    "P1456": "wikipedia_internal",  # list of monuments
    "P6112": "wikipedia_internal",  # category for members of a team
    "P7561": "wikipedia_internal",  # category for the interior of the item
    "P1465": "wikipedia_internal",  # category for people who died here
    "P7084": "wikipedia_internal",  # related category
    "P3876": "wikipedia_internal",  # category for alumni of educational institution
    "P3096": "wikipedia_internal",  # KML file
    "P2517": "wikipedia_internal",  # category for recipients of this award
    "P8989": "wikipedia_internal",  # category for the view of the item
    "P2033": "wikipedia_internal",  # category for pictures taken with this camera
    "P8933": "wikipedia_internal",  # category for the view from the item
    "P1791": "wikipedia_internal",  # category for people buried here
    "P12686": "wikipedia_internal",  # category for births in this time period
    "P12687": "wikipedia_internal",  # category for deaths in this time period
    "P4329": "wikipedia_internal",  # category populated by
    "P1811": "wikipedia_internal",  # list of episodes
    "P6365": "wikipedia_internal",  # member category
    "P2875": "wikipedia_internal",  # property usage tracking category
    "P8596": "wikipedia_internal",  # category for the exterior of the item
    "P9926": "wikipedia_internal",  # populates category
    "P3858": "wikipedia_internal",  # route diagram template
    "P4195": "wikipedia_internal",  # category for employees of the organization
    "P2184": "wikipedia_internal",  # history of topic
    "P1200": "wikipedia_internal",  # category for the water basin
    "P14387": "wikipedia_internal",  # meta category for
    "P1204": "wikipedia_internal",  # Wikimedia portal's main topic
    "P1151": "wikipedia_internal",  # topic's main Wikimedia portal
    "P1455": "wikipedia_internal",  # list of works
    "P8744": "wikipedia_internal",  # economy of topic
    "P10280": "wikipedia_internal",  # category for honorary citizens of entity
    "P1740": "wikipedia_internal",  # category for films shot at this location
    "P2667": "wikipedia_internal",  # corresponding template
    "P9241": "wikipedia_internal",  # demographics of topic
    "P1881": "wikipedia_internal",  # list of characters
    "P2633": "wikipedia_internal",  # geography of topic
    "P5125": "wikipedia_internal",  # Wikimedia outline
    "P8464": "wikipedia_internal",  # content partnership category
    "P6186": "wikipedia_internal",  # category for eponymous categories
    "P3734": "wikipedia_internal",  # category for value same as Wikidata
    "P3713": "wikipedia_internal",  # category for value not in Wikidata
    "P5996": "wikipedia_internal",  # category for films in this language
    "P3709": "wikipedia_internal",  # category for value different from Wikidata
    "P14122": "wikipedia_internal",  # category for music in this language
    "P14701": "wikipedia_internal",  # infobox chronology
    "P7861": "wikipedia_internal",  # category for files created with program
    "P12504": "wikipedia_internal",  # thesaurus combines topics
    "P12503": "wikipedia_internal",  # thesaurus's main topic
    "P12505": "wikipedia_internal",  # topic's main thesaurus
    "P11260": "wikipedia_internal",  # list item
    "P14416": "wikipedia_internal",  # Wikimedia Commons content descriptor
    "P6731": "wikipedia_internal",  # Commons quality assessment
    "P9126": "wikipedia_internal",  # Commons media contributed by
    # Wikidata's own plumbing: provenance, property documentation, sandboxes.
    "P1855": "wikidata_internal",  # Wikidata property example
    "P2959": "wikidata_internal",  # permanent duplicated item
    "P9073": "wikidata_internal",  # applicable 'stated in' value
    "P1629": "wikidata_internal",  # Wikidata item of this property
    "P2377": "wikidata_internal",  # MediaWiki hooks used
    "P10726": "wikidata_internal",  # class of non-item property value
    "P248": "wikidata_internal",  # stated in
    "P369": "wikidata_internal",  # Sandbox-Item
    "P143": "wikidata_internal",  # imported from Wikimedia project
    "P578": "wikidata_internal",  # Sandbox-TimeValue
    "P12132": "wikidata_internal",  # stated in source according to
    # Lexemes, senses and forms, which are about words rather than about the world.
    "P5137": "lexicographic",  # item for this sense
    "P7481": "lexicographic",  # variety of lexeme, form or sense
    "P5425": "lexicographic",  # Han character in this lexeme
    "P6084": "lexicographic",  # location of sense usage
    "P5923": "lexicographic",  # creates lexeme type
    # Name relations, where thousands of people share one answer and the surface leaks it.
    "P735": "many_to_one",  # given name
    "P734": "many_to_one",  # family name
    "P1950": "many_to_one",  # second family name in Spanish name
    "P1533": "many_to_one",  # family name identical to this given name
    "P5278": "many_to_one",  # surname for other gender
    "P5056": "many_to_one",  # patronym or matronym
    "P6978": "many_to_one",  # Scandinavian middle family name
    "P1560": "many_to_one",  # given name version for other gender
    "P9139": "many_to_one",  # first family name in Portuguese name
    "P2976": "many_to_one",  # patronym or matronym for this name
    # Relations asserting a likeness no question can pin down.
    "P1889": "meaningless",  # different from
    "P460": "meaningless",  # said to be the same as
    "P1382": "meaningless",  # partially coincident with
    # Ontology rather than fact: what a thing IS, which no chain can ask about.
    "P31": "type_not_fact",  # instance of
    "P279": "type_not_fact",  # subclass of
    "P1552": "type_not_fact",  # has characteristic
    "P1269": "type_not_fact",  # facet of
    "P2670": "type_not_fact",  # has part(s) of the class
    "P8225": "type_not_fact",  # is metaclass for
    "P12913": "type_not_fact",  # class of object(s) of occurrence
    # The answer is already inside the head's own name.
    "P138": "eponymy",  # named after
}


def unaskable_pid(pid: str) -> str:
    """Why no English question can be asked about one relation, empty when one can."""
    return f"unaskable:{pid}:{UNASKABLE[pid]}" if pid in UNASKABLE else ""


def unaskable(pids: Sequence[str]) -> str:
    """Why a chain cannot be asked about in English, naming the offending property, empty when it
    can.
    """
    return next((r for r in map(unaskable_pid, pids) if r), "")


# The label patterns that FIND an unaskable relation, tried in order, so the table above is grown
# by a sweep rather than by remembering — `python -m comptail.data.reject --sweep` runs them.
UNASKABLE_LABEL_RULES: tuple[tuple[str, str], ...] = (
    (r"\bof topic\b|topic'?s main\b|combines topics\b|has topic\b|main topic\b",
     "wikipedia_internal"),
    (r"\bcategor(?:y|ies)\b", "wikipedia_internal"),
    (r"\blists?\b", "wikipedia_internal"),
    (r"\btemplates?\b|\binfobox\b", "wikipedia_internal"),
    (r"\bportals?\b", "wikipedia_internal"),
    (r"\bkml\b", "wikipedia_internal"),
    # Ahead of the Wikimedia catch-all, so "imported from Wikimedia project" reads as provenance.
    (r"\bwikidata\b|\bsandbox\b|\bmediawiki\b|imported from|\bstated in\b"
     r"|permanent duplicated item|class of non-item property value", "wikidata_internal"),
    (r"\bwikimedia\b|\bwikipedia\b|\bcommons\b", "wikipedia_internal"),
    (r"\blexemes?\b|\bsense\b", "lexicographic"),
    (r"given name|family name|surname|patronym|matronym", "many_to_one"),
    (r"different from|said to be the same as|partially coincident with", "meaningless"),
    (r"^instance of$|^subclass of$|has characteristic|facet of"
     r"|has part\(s\) of the class|metaclass|class of object", "type_not_fact"),
    (r"named after", "eponymy"),
)
# Properties a rule matches on a word that means something else in their label, pinned askable by
# name because the rule is a finder and this list is what keeps it from being a filter.
ASKABLE_PIDS: frozenset[str] = frozenset({
    "P2817",   # appears in the heritage monument list
    "P814",    # IUCN protected areas category
    "P5841",   # Status in the Red List of Threatened Species in the Czech Republic
    "P12105",  # Red List of South African Plants conservation status
    "P3489",   # pregnancy category
    "P8402",   # open data portal
    "P9803",   # UEFA stadium category
    "P11463",  # travel advisory category
    "P14360",  # award category or rank
    "P14540",  # dual notion (category theory)
    "P14613",  # objects (category theory)
    "P14617",  # products (category theory)
    "P14618",  # coproducts (category theory)
    "P14626",  # monoidal category operation
})

_LABEL_RULES = tuple((re.compile(p, re.I), r) for p, r in UNASKABLE_LABEL_RULES)


def label_unaskable(pid: str, label: str) -> str:
    """The reason a property's LABEL gives for ruling it unaskable, empty when it gives none."""
    if pid in ASKABLE_PIDS:
        return ""
    return next((r for pat, r in _LABEL_RULES if pat.search(label)), "")


def sweep_unaskable(props: Iterable[Property]) -> dict[str, tuple[str, Property]]:
    """Every property the label rules rule unaskable that `UNASKABLE` does not already carry.

    Only the datatypes a hop can traverse, since an identifier is already unusable by datatype and
    listing it would bury the relations the table is actually missing.
    """
    hoppable = (p for p in props if p.entity_valued or p.datatype in LITERAL_DTS)
    found = ((p, label_unaskable(p.pid, p.label)) for p in hoppable)
    return {p.pid: (reason, p) for p, reason in found if reason and p.pid not in UNASKABLE}


def askable(props: Iterable[Property]) -> list[Property]:
    """Only the properties a question can be asked about, which is what every reader wants."""
    return [p for p in props if not unaskable_pid(p.pid)]


# Askable but a bad DEFAULT walk step — still measured and buildable, just not offered unprompted.
DISCOURAGED: dict[str, str] = {
    # Nests near-identically at every depth (village > municipality > province > country), so it
    # dominates any unfiltered ranking with redundant administrative-containment chains.
    "P131": "administrative_nesting",
}


def discouraged_pid(pid: str) -> str:
    """Why a property is hidden from unprompted suggestions despite being askable, empty when
    it isn't discouraged.
    """
    return f"discouraged:{pid}:{DISCOURAGED[pid]}" if pid in DISCOURAGED else ""


def suggestable(props: Iterable[Property]) -> list[Property]:
    """Askable properties minus the ones only worth surfacing when a reader searches for them."""
    return [p for p in askable(props) if not discouraged_pid(p.pid)]


# The reject reasons a build cannot survive at all, as against the priors below them, which state
# what the property table EXPECTS and which a measurement is entitled to overrule — see "The
# webapp" in CLAUDE.md.
FATAL_REJECTS: frozenset[str] = frozenset({"nonentity_middle"})


def fatal_reject(reason: str) -> bool:
    """Whether a reject makes the chain unenumerable rather than merely unpromising."""
    return reason in FATAL_REJECTS


def reject_hop(a: Property, b: Property, inverse: set[tuple[str, str]], *,
               ladders: bool = False) -> str:
    """Why one ordered pair cannot be adjacent hops of a chain, empty when it can."""
    # First because unanswerability dominates every structural reason, and every pid of a chain is
    # an endpoint of some junction — see "Conventions & gotchas".
    if reason := unaskable([a.pid, b.pid]):
        return reason
    if a.pid == b.pid and not (ladders and a.pid in LADDER_PIDS):
        return "same_property"
    if (a.pid, b.pid) in inverse:
        return "inverse_pair"
    if not a.entity_valued:
        return "nonentity_middle"
    if a.n_rows < MIN_PROPERTY_ROWS or b.n_rows < MIN_PROPERTY_ROWS:
        return "thin_property"
    if not a.counted or not b.counted:
        return "not_measured"
    if a.single_frac < MIN_SINGLE_FRAC or b.single_frac < MIN_SINGLE_FRAC:
        return "multi_valued"
    if a.n_objects < MIN_DISTINCT_OBJECTS or b.n_objects < MIN_DISTINCT_OBJECTS:
        return "low_diversity"
    return ""


_TermsT = TypeVar("_TermsT", bound="ChainTerms")


@dataclass
class ChainTerms:
    """Every per-property number an estimate multiplies, precomputed once so a chain of any length
    costs a handful of lookups.
    """

    props: dict[str, Property]
    obj_fracs: dict[str, dict[str, float]]
    hits: dict[str, dict[str, float]]
    inverse: set[tuple[str, str]]
    head_class: dict[str, str]

    @classmethod
    def build(cls: type[_TermsT], props: dict[str, Property], subj_sigs: Signature,
              obj_sigs: Signature, class_sizes: dict[str, int],
              inverse: set[tuple[str, str]]) -> _TermsT:
        """The per-property terms derived from the four relgraph csvs already in memory."""
        return cls(
            props=props,
            obj_fracs={pid: _fracs(obj_sigs.get(pid, {})) for pid in props},
            hits={pid: hit_rates(subj_sigs.get(pid, {}), p.n_subjects, class_sizes)
                  for pid, p in props.items()},
            inverse=inverse,
            head_class={pid: max(subj_sigs.get(pid, {}), key=lambda q: subj_sigs[pid][q],
                                 default="") for pid in props},
        )

    def usable(self, min_rows: int = 0) -> list[Property]:
        """Properties a chain may traverse at all, i.e. entity-valued or a literal terminal."""
        return [p for p in self.props.values()
                if p.n_rows >= min_rows and (p.entity_valued or p.datatype in LITERAL_DTS)]

    def chain(self, pids: Sequence[str]) -> list[Property]:
        return [self.props[p] for p in pids]


def load_terms() -> ChainTerms:
    """The per-property terms read off disk, which is every input an estimate needs."""
    subj_sigs, obj_sigs = load_signatures()
    return ChainTerms.build(load_properties(), subj_sigs, obj_sigs, load_classes(), load_inverse())


def chain_rejects(terms: ChainTerms, chain: Sequence[Property], *,
                  ladders: bool = False) -> list[str]:
    """Why each junction cannot be adjacent hops, plus a repeat anywhere in the chain."""
    out = [reject_hop(a, b, terms.inverse, ladders=ladders)
           for a, b in zip(chain, chain[1:], strict=False)]
    pids = [p.pid for p in chain]
    # A ladder may recur up to its depth limit; every other repeat still makes the chain a loop.
    over = {pid for pid in pids
            if pids.count(pid) > 1
            and not (ladders and pid in LADDER_PIDS and pids.count(pid) <= MAX_LADDER_REPEATS)}
    if over:
        out = [r or "same_property" for r in out]
    return out


def estimate_chain(terms: ChainTerms, pids: Sequence[str], *,
                   ladders: bool = False) -> Skeleton:
    """One chain's projected pool at any length, multiplying the same per-property terms
    `build_skeletons` does on its 2-hop and 3-hop special cases.
    """
    chain = terms.chain(pids)
    head = chain[0]
    reaches = [reach(terms.obj_fracs[a.pid], terms.hits[b.pid])
               for a, b in zip(chain, chain[1:], strict=False)]
    # A hop nothing reaches composes to an empty pool however healthy its two ends are.
    rejects = [r or ("no_composition" if x <= 0 else "")
               for r, x in zip(chain_rejects(terms, chain, ladders=ladders), reaches, strict=True)]

    product = 1.0
    for r in reaches:
        product *= r
    # Every hop must survive the unambiguous-gold rule, and every entity node needs an article.
    pool = head.n_subjects * product * head.subj_sitelink_frac * head.obj_sitelink_frac
    for p in chain:
        pool *= p.single_frac
    for p in chain[1:]:
        pool *= p.obj_sitelink_frac if p.entity_valued else 1.0

    return Skeleton(
        relations=">".join(pids),
        labels=" > ".join(p.label for p in chain),
        n_hops=len(chain),
        est_rows=head.n_rows * product * max(chain[-1].fanout, 1.0),
        est_pool=pool,
        reach_min=min(reaches) if reaches else 0.0,
        single_min=min(p.single_frac for p in chain),
        sitelink_min=min([head.subj_sitelink_frac] + [p.obj_sitelink_frac for p in chain[:-1]]),
        head_rows=head.n_rows,
        head_class=terms.head_class.get(head.pid, ""),
        min_objects=min(p.n_objects for p in chain),
        terminal_literal=not chain[-1].entity_valued,
        reject=next((r for r in rejects if r), ""),
    )


def extend_skeletons(
    terms: ChainTerms, parents: Iterable[Sequence[str]], *, min_rows: int = MIN_PROPERTY_ROWS,
    ladders: bool = False,
) -> Iterator[Skeleton]:
    """Every ordered one-hop extension of each parent chain, rejects included so the file stays
    the complete record of what was considered.
    """
    tail = terms.usable(min_rows)
    for parent in parents:
        if any(pid not in terms.props for pid in parent):
            continue
        for c in tail:
            yield estimate_chain(terms, [*parent, c.pid], ladders=ladders)


def build_skeletons(
    props: dict[str, Property],
    obj_sigs: Signature,
    subj_sigs: Signature,
    class_sizes: dict[str, int],
    inverse: set[tuple[str, str]],
    *,
    min_rows: int = MIN_PROPERTY_ROWS,
    extend_top: int = 0,
) -> Iterator[Skeleton]:
    """Every ordered 2-hop combination, then 3-hop extensions of the pairs worth enumerating."""
    usable = [p for p in props.values()
              if p.n_rows >= min_rows and (p.entity_valued or p.datatype in LITERAL_DTS)]
    usable.sort(key=lambda p: -p.n_rows)
    heads = [p for p in usable if p.entity_valued]
    # Precomputed per property, since recomputing them inside the cross product is the whole cost.
    obj_fracs = {p.pid: _fracs(obj_sigs.get(p.pid, {})) for p in usable}
    hits = {p.pid: hit_rates(subj_sigs.get(p.pid, {}), p.n_subjects, class_sizes) for p in usable}
    head_class = {p.pid: max(subj_sigs.get(p.pid, {}), key=lambda q: subj_sigs[p.pid][q],
                             default="") for p in heads}

    pairs: list[tuple[float, Property, Property, float]] = []
    for a in heads:
        for b in usable:
            rej = reject_hop(a, b, inverse)
            r = reach(obj_fracs[a.pid], hits[b.pid])
            # A hop nothing reaches composes to an empty pool however healthy its two ends are.
            rej = rej or ("no_composition" if r <= 0 else "")
            est_pool = (a.n_subjects * r * a.single_frac * b.single_frac
                        * a.subj_sitelink_frac * a.obj_sitelink_frac
                        * (b.obj_sitelink_frac if b.entity_valued else 1.0))
            yield Skeleton(
                relations=f"{a.pid}>{b.pid}",
                labels=f"{a.label} > {b.label}",
                n_hops=2,
                est_rows=a.n_rows * r * max(b.fanout, 1.0),
                est_pool=est_pool,
                reach_min=r,
                single_min=min(a.single_frac, b.single_frac),
                sitelink_min=min(a.subj_sitelink_frac, a.obj_sitelink_frac),
                head_rows=a.n_rows,
                head_class=head_class[a.pid],
                min_objects=min(a.n_objects, b.n_objects),
                terminal_literal=not b.entity_valued,
                reject=rej,
            )
            if not rej and b.entity_valued and est_pool >= MIN_EST_POOL_FOR_EXTENSION:
                pairs.append((est_pool, a, b, r))

    if not extend_top:
        return
    pairs.sort(key=lambda t: -t[0])
    for est_ab, a, b, r_ab in pairs[:extend_top]:
        for c in usable:
            rej = reject_hop(b, c, inverse) or ("same_property" if c.pid == a.pid else "")
            r_bc = reach(obj_fracs[b.pid], hits[c.pid])
            rej = rej or ("no_composition" if r_bc <= 0 else "")
            yield Skeleton(
                relations=f"{a.pid}>{b.pid}>{c.pid}",
                labels=f"{a.label} > {b.label} > {c.label}",
                n_hops=3,
                est_rows=a.n_rows * r_ab * r_bc * max(c.fanout, 1.0),
                est_pool=est_ab * r_bc * c.single_frac
                * (c.obj_sitelink_frac if c.entity_valued else 1.0),
                reach_min=min(r_ab, r_bc),
                single_min=min(a.single_frac, b.single_frac, c.single_frac),
                sitelink_min=min(a.subj_sitelink_frac, a.obj_sitelink_frac, b.obj_sitelink_frac),
                head_rows=a.n_rows,
                head_class=head_class[a.pid],
                min_objects=min(a.n_objects, b.n_objects, c.n_objects),
                terminal_literal=not c.entity_valued,
                reject=rej,
            )


# --- provisional templates ----------------------------------------------------
# `pid -> (single-hop question, the noun phrase the next hop nests)`, hand-written for the
# relations the shipped pools already ask about so a promoted skeleton reads the way they do.
# An `of_phrase` not ending in "of {x}" is a verb/preposition-final relative clause and must use
# "that {x}", or nesting it inside a deeper chain reads as an unmarked, garbled run-on.
PHRASINGS: dict[str, tuple[str, str]] = {
    "P6": ("Who is the head of government of {x}?", "the head of government of {x}"),
    "P17": ("What country is {x} in?", "the country that {x} is in"),
    "P19": ("Where was {x} born?", "the birthplace of {x}"),
    "P20": ("Where did {x} die?", "the place of death of {x}"),
    "P36": ("What is the capital of {x}?", "the capital of {x}"),
    "P50": ("Who was the author of {x}?", "the author of {x}"),
    "P39": ("What position does {x} hold?", "the position held by {x}"),
    "P57": ("Who directed {x}?", "the director of {x}"),
    "P58": ("Who wrote the screenplay for {x}?", "the screenwriter of {x}"),
    "P61": ("Who discovered or invented {x}?", "the discoverer of {x}"),
    "P69": ("Where did {x} study?", "the school that {x} attended"),
    "P84": ("Who was the architect of {x}?", "the architect of {x}"),
    "P86": ("Who composed {x}?", "the composer of {x}"),
    "P98": ("Who edited {x}?", "the editor of {x}"),
    "P102": ("What political party does {x} belong to?", "the political party of {x}"),
    "P110": ("Who illustrated {x}?", "the illustrator of {x}"),
    "P112": ("Who founded {x}?", "the founder of {x}"),
    "P127": ("Who owns {x}?", "the owner of {x}"),
    "P131": ("What administrative area is {x} located in?", "the area containing {x}"),
    "P135": ("What movement is {x} associated with?", "the movement of {x}"),
    "P136": ("What genre is {x}?", "the genre of {x}"),
    "P137": ("Who operates {x}?", "the operator of {x}"),
    "P138": ("Who or what is {x} named after?", "the namesake of {x}"),
    "P140": ("What religion is {x} associated with?", "the religion of {x}"),
    "P155": ("What comes immediately before {x}?", "the predecessor of {x}"),
    "P156": ("What comes immediately after {x}?", "the successor of {x}"),
    "P159": ("Where is {x} headquartered?", "the headquarters of {x}"),
    "P162": ("Who produced {x}?", "the producer of {x}"),
    "P170": ("Who created {x}?", "the creator of {x}"),
    "P175": ("Who performed {x}?", "the performer of {x}"),
    "P176": ("Who manufactures {x}?", "the manufacturer of {x}"),
    "P178": ("Who developed {x}?", "the developer of {x}"),
    "P180": ("What does {x} depict?", "the subject of {x}"),
    "P184": ("Who was the doctoral advisor of {x}?", "the doctoral advisor of {x}"),
    "P190": ("What town is twinned with {x}?", "the twin town of {x}"),
    "P194": ("What is the legislative body of {x}?", "the legislative body of {x}"),
    "P205": ("What country is the drainage basin of {x} in?", "the basin country of {x}"),
    "P206": ("What body of water is {x} located on?", "the body of water that {x} is on"),
    "P237": ("What is the coat of arms of {x}?", "the coat of arms of {x}"),
    "P264": ("What record label released {x}?", "the label of {x}"),
    "P276": ("Where is {x} located?", "the location of {x}"),
    "P286": ("Who is the head coach of {x}?", "the head coach of {x}"),
    "P287": ("Who designed {x}?", "the designer of {x}"),
    "P344": ("Who was the cinematographer of {x}?", "the cinematographer of {x}"),
    "P361": ("What is {x} part of?", "the whole that {x} belongs to"),
    "P403": ("What body of water does {x} flow into?", "the mouth of {x}"),
    "P407": ("What language is {x} written in?", "the language of {x}"),
    # A verb-phrase label ("shares border with"), not a noun phrase — the naive fallback frame
    # reads as "the shares border with of {x}", so this gets its own entry rather than a generic
    # grammar rewrite.
    "P47": ("What country does {x} border?", "the country bordering {x}"),
    "P488": ("Who is the chairperson of {x}?", "the chairperson of {x}"),
    "P449": ("What network originally aired {x}?", "the network of {x}"),
    "P463": ("What is {x} a member of?", "the organization that {x} belongs to"),
    "P495": ("What country is {x} from?", "the country of origin of {x}"),
    "P527": ("What are the parts of {x}?", "a part of {x}"),
    "P551": ("Where does {x} live?", "the residence of {x}"),
    "P569": ("When was {x} born?", "the date of birth of {x}"),
    "P571": ("In what year was {x} founded?", "the founding year of {x}"),
    "P577": ("In what year was {x} published?", "the publication year of {x}"),
    "P676": ("Who wrote the lyrics for {x}?", "the lyricist of {x}"),
    "P749": ("What is the parent organization of {x}?", "the parent organization of {x}"),
    "P800": ("What is {x} best known for?", "the notable work of {x}"),
    "P937": ("Where did {x} work?", "the work location of {x}"),
    "P610": ("What is the highest point of {x}?", "the highest point of {x}"),
    "P1001": ("What jurisdiction does {x} apply to?", "the jurisdiction that {x} applies to"),
    "P1037": ("Who directs {x}?", "the director of {x}"),
    "P1308": ("Who holds the office of {x}?", "the holder of the office of {x}"),
    "P1313": ("What office does the head of government of {x} hold?",
              "the office of the head of government of {x}"),
    "P1376": ("What is {x} the capital of?", "the place that {x} is the capital of"),
    "P1441": ("What work does {x} appear in?", "the work that {x} appears in"),
    "P13602": ("What album or EP is the single {x} taken from?",
               "the album that the single {x} is taken from"),
    "P2341": ("Where is {x} indigenous to?", "the region that {x} is indigenous to"),
    "P2936": ("What language is used in {x}?", "the language used in {x}"),
    "P1889": ("What is {x} different from?", "the entity that {x} is confused with"),
    # Added for the metapath-mined 10-hop specs in chains.py, same hand-written convention.
    "P22": ("Who is the father of {x}?", "the father of {x}"),
    "P25": ("Who is the mother of {x}?", "the mother of {x}"),
    "P26": ("Who is the spouse of {x}?", "the spouse of {x}"),
    # Added for the metapath-mined human-social-graph specs (hop 8/9, 2026-08-30).
    "P40": ("Who is the child of {x}?", "the child of {x}"),
    "P3373": ("Who is the sibling of {x}?", "the sibling of {x}"),
    "P1066": ("Who is the teacher of {x}?", "the teacher of {x}"),
    "P3342": ("Who is the significant person of {x}?", "the significant person of {x}"),
    "P737": ("Who influenced {x}?", "the influencer of {x}"),
    "P1412": ("What languages does {x} speak, write, or sign?", "the languages of {x}"),
    "P2550": ("What is {x} a recording or performance of?",
              "the work that {x} is a recording or performance of"),
    "P1877": ("Whose work is {x} after?", "the person whose work {x} is after"),
    "P27": ("What is the country of citizenship of {x}?", "the country of citizenship of {x}"),
    "P35": ("Who is the head of state of {x}?", "the head of state of {x}"),
    "P65": ("Where was {x} discovered?", "the site where {x} was discovered"),
    "P163": ("What is the flag of {x}?", "the flag of {x}"),
    "P166": ("What award was received by {x}?", "the award received by {x}"),
    "P179": ("What series is {x} part of?", "the series that {x} is part of"),
    "P421": ("What time zone is {x} located in?", "the time zone that {x} is located in"),
    "P708": ("What diocese is {x} part of?", "the diocese that {x} is part of"),
    "P840": ("Where is {x} set?", "the setting of {x}"),
    "P1018": ("What is the regulatory body of {x}?", "the regulatory body of {x}"),
    "P1038": ("Who is a relative of {x}?", "a relative of {x}"),
    "P1365": ("What did {x} replace?", "the entity that {x} replaced"),
    "P1366": ("What replaced {x}?", "the entity that replaced {x}"),
    "P1830": ("What does {x} own?", "something owned by {x}"),
    "P1906": ("What office does the head of state of {x} hold?",
              "the office of the head of state of {x}"),
    "P2541": ("What is the operating area of {x}?", "the operating area of {x}"),
    "P3602": ("What election did {x} run in?", "the election that {x} ran in"),
}

_SLUG_RE = re.compile(r"[^a-z0-9]+")
# Dropped before the head noun is taken, so "place of birth" names a node `birth`, not `at`.
_NAME_STOPWORDS = frozenset(
    {"of", "at", "in", "on", "for", "by", "to", "from", "with", "the", "a", "an"}
)


def slug(text: str) -> str:
    """A label as ONE lowercase token, since a node name with an underscore would inflate the hop
    count the split slug states.
    """
    words = [w for w in _SLUG_RE.sub(" ", text.lower()).split() if w]
    kept = [w for w in words if w not in _NAME_STOPWORDS] or words
    out = kept[-1] if kept else "node"
    return f"n{out}" if out[0].isdigit() else out


# Object-class share above which the generic fallback asks "who" rather than "what".
HUMAN_FALLBACK_THRESHOLD = 0.5


def _human_dominated(obj_sig: dict[str, int] | None) -> bool:
    """Whether a property's OBJECT side is mostly Q5 (human), read from its measured signature."""
    counts = obj_sig or {}
    total = sum(counts.values())
    return bool(total) and counts.get("Q5", 0) / total >= HUMAN_FALLBACK_THRESHOLD


def phrasing(prop: Property, obj_sig: dict[str, int] | None = None) -> tuple[str, str]:
    """The hand-written phrasing for a relation, or a generic one whose who/what reads off the
    measured object class signature rather than a curated PID list.
    """
    if prop.pid in PHRASINGS:
        return PHRASINGS[prop.pid]
    # A brace in a label would be read as a placeholder by every template it lands in.
    label = prop.label.replace("{", "").replace("}", "")
    # Many labels are already possessive ("subclass of"), which the generic frame repeats.
    label = re.sub(r"\s+of$", "", label).strip() or prop.pid
    verb = "Who" if _human_dominated(obj_sig) else "What"
    return f"{verb} is the {label} of {{x}}?", f"the {label} of {{x}}"


def spec_from_skeleton(
    skel: Skeleton, props: dict[str, Property], class_labels: dict[str, str],
    obj_sigs: Signature | None = None,
) -> ChainSpec:
    """A screenable `ChainSpec` for a skeleton, whose templates are PROVISIONAL — the screener
    never renders one, so they must be reviewed before the pool is built.
    """
    chain = [props[p] for p in skel.pids]
    head_name = slug(class_labels.get(skel.head_class, "") or "entity")
    names = [head_name]
    for prop in chain:
        candidate = slug(prop.label)
        # A duplicate placeholder would make the template ambiguous about which node it names.
        while candidate in names:
            candidate += "2"
        names.append(candidate)

    asks = [phrasing(p, (obj_sigs or {}).get(p.pid)) for p in chain]
    sub_q = [asks[i][0].format(x=f"{{{names[i]}}}") for i in range(len(chain))]
    # The composed question nests each hop's noun phrase inside the next hop's question.
    phrase = f"{{{names[0]}}}"
    prefixes = []
    for i, (ask, of) in enumerate(asks[:-1]):
        # A prefix truncates the composed question at this node, so it reads the phrase as it
        # stands before this hop nests it.
        if i:
            prefixes.append(ask.format(x=phrase))
        phrase = of.format(x=phrase)
    question = asks[-1][0].format(x=phrase)
    return ChainSpec(
        relations=skel.pids,
        node_names=tuple(names),
        question_tmpl=question,
        sub_q_tmpls=tuple(sub_q),
        prefix_q_tmpls=tuple(prefixes),
        reasoning_type=f"{skel.n_hops}hop_template",
        terminal_literal=skel.terminal_literal,
    )


# --- persistence, all of it resumable -----------------------------------------
def _open_w(path: Path, gz: bool = False) -> IO[str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if gz:
        return gzip.open(path, "wt", newline="", encoding="utf-8")
    return path.open("w", newline="", encoding="utf-8")


def _open_r(path: Path) -> IO[str]:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", newline="", encoding="utf-8")
    return path.open(newline="", encoding="utf-8")


def write_rows(path: Path, rows: Iterable[dict], names: Sequence[str], gz: bool = False) -> int:
    """Stream rows to csv unmaterialized, since the skeleton cross product does not fit in RAM."""
    n = 0
    with _open_w(path, gz) as fh:
        writer = csv.DictWriter(fh, fieldnames=list(names))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            n += 1
    return n


def save_properties(props: dict[str, Property], path: Path = PROPERTIES_CSV) -> int:
    ordered = sorted(props.values(), key=lambda p: -p.n_rows)
    return write_rows(path, (asdict(p) for p in ordered), _FIELDS)


def load_properties(path: Path = PROPERTIES_CSV) -> dict[str, Property]:
    if not path.exists():
        return {}
    with _open_r(path) as fh:
        return {r["pid"]: Property(
            pid=r["pid"], label=r["label"], datatype=r["datatype"],
            **{k: int(r.get(k) or 0) for k in _FIELDS if k.startswith("n_")},
        ) for r in csv.DictReader(fh)}


def append_signature(path: Path, pid: str, side: str, counts: dict[str, int]) -> None:
    """Append one property's class distribution and flush, so a kill loses at most that one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if new:
            writer.writerow(["pid", "side", "qid", "n"])
        # A property with no typed values still gets a row, or a resume would refetch it forever.
        writer.writerows([pid, side, qid, n] for qid, n in (counts or {"": 0}).items())
        fh.flush()


def load_signatures(path: Path = SIGNATURES_CSV) -> tuple[Signature, Signature]:
    """`(subject signatures, object signatures)` keyed by pid."""
    subj: Signature = {}
    obj: Signature = {}
    if not path.exists():
        return subj, obj
    with _open_r(path) as fh:
        for r in csv.DictReader(fh):
            bucket = (subj if r["side"] == "subj" else obj).setdefault(r["pid"], {})
            if r["qid"]:
                bucket[r["qid"]] = int(r["n"])
    return subj, obj


def save_classes(sizes: dict[str, int], path: Path = CLASSES_CSV) -> int:
    return write_rows(path, ({"qid": q, "n": n} for q, n in sizes.items()), ["qid", "n"])


def load_classes(path: Path = CLASSES_CSV) -> dict[str, int]:
    if not path.exists():
        return {}
    with _open_r(path) as fh:
        return {r["qid"]: int(r["n"]) for r in csv.DictReader(fh)}


def save_inverse(pairs: set[tuple[str, str]], path: Path = INVERSE_CSV) -> int:
    return write_rows(path, ({"a": a, "b": b} for a, b in sorted(pairs)), ["a", "b"])


def load_inverse(path: Path = INVERSE_CSV) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    with _open_r(path) as fh:
        return {(r["a"], r["b"]) for r in csv.DictReader(fh)}


# --- stages -------------------------------------------------------------------
def _needs_counts(props: dict[str, Property], min_rows: int) -> list[str]:
    return [p.pid for p in sorted(props.values(), key=lambda p: -p.n_rows)
            if p.n_rows >= min_rows and (p.entity_valued or p.datatype in LITERAL_DTS)
            and not p.counted]


def stage_properties(
    session: requests.Session, timeout: float, min_rows: int, path: Path = PROPERTIES_CSV
) -> dict[str, Property]:
    """Fetch the inventory, then per-property counts, re-saving as it goes so a kill can resume."""
    props = load_properties(path)
    if not props:
        props = fetch_properties(session)
        save_properties(props, path)
    print(f"[relgraph] {len(props)} properties, "
          f"{sum(p.entity_valued for p in props.values())} entity-valued", file=sys.stderr)
    todo = _needs_counts(props, min_rows)
    print(f"[relgraph] {len(todo)} need counts", file=sys.stderr, flush=True)
    for i, pid in enumerate(todo, start=1):
        try:
            subj, single = fetch_single_valued(pid, session, timeout)
            objects = fetch_distinct_objects(pid, session, timeout)
            sl_s, sl_o = fetch_sitelinked(pid, session, timeout)
        except Exception as exc:  # noqa: BLE001 — an uncountable property is a gap, not an abort
            print(f"[relgraph] {pid}: {type(exc).__name__}", file=sys.stderr, flush=True)
            continue
        props[pid] = _with(props[pid], n_subjects=subj, n_objects=objects, n_single=single,
                           n_sitelinked_subj=sl_s, n_sitelinked_obj=sl_o)
        if i % _SAVE_EVERY == 0 or i == len(todo):
            save_properties(props, path)
            print(f"[relgraph] counts {i}/{len(todo)}", file=sys.stderr, flush=True)
    save_properties(props, path)
    return props


def stage_signatures(
    props: dict[str, Property], session: requests.Session, timeout: float, min_rows: int,
    path: Path = SIGNATURES_CSV,
) -> None:
    """Fetch both class signatures for every usable property, skipping what the file already has."""
    subj_done, obj_done = load_signatures(path)
    todo = [(p.pid, side)
            for p in sorted(props.values(), key=lambda p: -p.n_rows)
            if p.n_rows >= min_rows and (p.entity_valued or p.datatype in LITERAL_DTS)
            for side in ("subj", "obj")
            if p.pid not in (subj_done if side == "subj" else obj_done)]
    print(f"[relgraph] {len(todo)} signatures to fetch", file=sys.stderr, flush=True)
    for i, (pid, side) in enumerate(todo, start=1):
        start = time.time()
        try:
            counts = fetch_signature(pid, side, session, timeout)
        except Exception as exc:  # noqa: BLE001 — one unanswerable property is a gap, not an abort
            print(f"[relgraph] {pid}/{side}: {type(exc).__name__}", file=sys.stderr, flush=True)
            counts = {}
        append_signature(path, pid, side, counts)
        if i % 50 == 0:
            print(f"[relgraph] signatures {i}/{len(todo)} ({time.time() - start:.1f}s last)",
                  file=sys.stderr, flush=True)


_SKELETON_FIELDS = tuple(f.name for f in fields(Skeleton))


def _skeleton_row(s: Skeleton) -> dict[str, object]:
    row = asdict(s)
    for key in ("est_rows", "est_pool"):
        row[key] = f"{getattr(s, key):.1f}"
    for key in ("reach_min", "single_min", "sitelink_min"):
        row[key] = f"{getattr(s, key):.6f}"
    return row


def stage_skeletons(path: Path, *, floor: int, extend_top: int, gz: bool) -> None:
    """Enumerate every combination into one file, rejects included so the record is complete."""
    props = load_properties()
    subj_sigs, obj_sigs = load_signatures()
    skels = build_skeletons(props, obj_sigs, subj_sigs, load_classes(), load_inverse(),
                            min_rows=floor, extend_top=extend_top)
    n = write_rows(path, (_skeleton_row(s) for s in skels), _SKELETON_FIELDS, gz)
    print(f"[relgraph] {n:,} skeletons -> {path} ({path.stat().st_size / 1e6:,.1f} MB)",
          file=sys.stderr)


def skeleton_path(base: Path = SKELETONS_CSV) -> Path:
    """The skeleton file that exists, preferring the plain csv over the gzipped one."""
    gz = Path(f"{base}.gz")
    return base if base.exists() or not gz.exists() else gz


def extended_skeleton_base(n_hops: int) -> Path:
    """Where an `extend` pass files its chains, one file per length past the cross product's."""
    return RELGRAPH_DIR / f"skeletons-{n_hops}hop.csv"


def skeleton_path_for(n_hops: int) -> Path:
    """The skeleton file holding chains of this length, which past 3 hops is an `extend` pass'."""
    return skeleton_path(extended_skeleton_base(n_hops) if n_hops > 3 else SKELETONS_CSV)


def stage_extend(path: Path, *, min_pool: int, prefix_hops: int, floor: int, gz: bool) -> None:
    """Extend every chain MEASURED at `min_pool` items by one hop, since a real count is the only
    honest way to pick parents at a depth `est_pool` runs 3.6x-75x low on.
    """
    # Deferred, because `measure` imports this module for the skeletons it measures.
    from comptail.data.measure import load_all_measurements

    parents = sorted(key for key, m in load_all_measurements().items()
                     if not m.error and len(key) == prefix_hops and m.pool >= min_pool)
    print(f"[relgraph] {len(parents):,} measured {prefix_hops}-hop parents at >= {min_pool:,} "
          f"items -> {prefix_hops + 1}-hop extensions", file=sys.stderr)
    terms = load_terms()
    n = write_rows(path, (_skeleton_row(s) for s in extend_skeletons(terms, parents,
                                                                    min_rows=floor)),
                   _SKELETON_FIELDS, gz)
    print(f"[relgraph] {n:,} skeletons -> {path} ({path.stat().st_size / 1e6:,.1f} MB)",
          file=sys.stderr)


def skeleton_from_row(row: dict[str, str]) -> Skeleton:
    """Rebuild a skeleton from its csv row."""
    return Skeleton(
        relations=row["relations"], labels=row["labels"], n_hops=int(row["n_hops"]),
        est_rows=float(row["est_rows"]), est_pool=float(row["est_pool"]),
        reach_min=float(row["reach_min"]), single_min=float(row["single_min"]),
        sitelink_min=float(row["sitelink_min"]), head_rows=int(row["head_rows"]),
        head_class=row["head_class"], min_objects=int(row["min_objects"]),
        terminal_literal=row["terminal_literal"] == "True",
        reject=row["reject"],
    )


def cover_pool_per_pick() -> int:
    """How deep a ranking a covering batch is chosen out of, per row it finally takes."""
    from comptail.data import cover
    return cover.POOL_PER_PICK


def cover_rows(rows: list[dict], n: int) -> list[dict]:
    """`n` rows spanning the candidate space rather than the highest-scoring corner of it."""
    # Deferred, because `cover` reads this module's signature type.
    from comptail.data import cover
    subj_sigs, obj_sigs = load_signatures()
    return cover.select_rows(rows, n, subj_sigs, obj_sigs)


def candidate_specs(
    path: Path | None = None, n: int = 25, n_hops: int = 0,
    session: requests.Session | None = None, skip: int = 0,
    keep: Callable[[dict], bool] | None = None, cover: int = 0,
) -> list[ChainSpec]:
    """The best-projecting skeletons as screenable specs, named after their head class."""
    # A covering batch comes out of a deeper ranking, so the kernel has room to spread over.
    want = cover * cover_pool_per_pick() if cover else n
    rows = top_skeletons(path or skeleton_path_for(n_hops), want, n_hops, skip, keep)
    if cover:
        rows = cover_rows(rows, cover)
    props = load_properties()
    labels = fetch_class_labels(sorted({r["head_class"] for r in rows if r["head_class"]}), session)
    specs: list[ChainSpec] = []
    seen: set[str] = set()
    for row in rows:
        spec = spec_from_skeleton(skeleton_from_row(row), props, labels)
        # Two skeletons can slug to one key, and a collision would silently screen only one; the
        # last node carries the numeral because it is the one node no template names.
        while spec.key in seen:
            spec = replace(spec, node_names=(*spec.node_names[:-1], spec.node_names[-1] + "2"))
        seen.add(spec.key)
        specs.append(spec)
    return specs


def top_skeletons(path: Path, n: int, n_hops: int = 0, skip: int = 0,
                  keep: Callable[[dict], bool] | None = None,
                  score: Callable[[dict], float] | None = None) -> list[dict]:
    """Viable skeletons ranked by projected pool, `skip` past the head, `n` of them or every one
    when `n` is 0, `keep` restricting the candidate set to rows it accepts and `score` replacing
    the `est_pool` ordering.
    """
    want = skip + n
    best: list[tuple[float, dict]] = []
    with _open_r(path) as fh:
        for row in csv.DictReader(fh):
            if row["reject"] or (n_hops and int(row["n_hops"]) != n_hops):
                continue
            if keep is not None and not keep(row):
                continue
            best.append((float(row["est_pool"]) if score is None else score(row), row))
            # A bounded scan trims as it goes, which is what keeps the whole file out of RAM.
            if want and len(best) > want * 8:
                best.sort(key=lambda t: -t[0])
                del best[want:]
    best.sort(key=lambda t: -t[0])
    return [row for _, row in (best[skip:want] if want else best[skip:])]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["properties", "classes", "signatures", "skeletons", "extend",
                                      "top", "all"])
    ap.add_argument("--min-rows", type=int, default=MIN_PROPERTY_ROWS,
                    help="usage floor a property must clear to be MEASURED, since anything under "
                         f"{MIN_PROPERTY_ROWS:,} is rejected as thin whatever its counts say")
    ap.add_argument("--enumerate-floor", type=int, default=0,
                    help="usage floor to enter the cross product, 0 (the default) for every "
                         "property Wikidata defines")
    ap.add_argument("--extend-top", type=int, default=5000,
                    help="pairs to extend into 3-hop skeletons, 0 for 2-hop only")
    ap.add_argument("--extends-measured", type=int, default=20_000, metavar="POOL",
                    help="`extend` parents: chains MEASURED at POOL items or more")
    ap.add_argument("--prefix-hops", type=int, default=3,
                    help="`extend` parents: the chain length those measurements are read at")
    ap.add_argument("--timeout", type=float, default=60.0,
                    help="per-property query timeout, past which the property is left as a gap")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--gzip", action="store_true", help="compress the skeleton file")
    ap.add_argument("--top", type=int, default=40, help="rows the `top` stage prints")
    ap.add_argument("--hops", type=int, default=0, help="restrict `top` to one chain length")
    ap.add_argument("--skip", type=int, default=0,
                    help="ranks to pass over before `top`, since size alone puts hub relations "
                         "above the chain shapes that have actually screened well")
    args = ap.parse_args()

    # An `extend` pass files its own length, and `top` reads whichever file holds the length asked
    # for.
    base = (extended_skeleton_base(args.prefix_hops + 1) if args.stage == "extend"
            else SKELETONS_CSV)
    out = args.out or (Path(f"{base}.gz") if args.gzip else
                       (skeleton_path_for(args.hops) if args.stage == "top" else base))
    stages = ["properties", "classes", "signatures", "skeletons"] if args.stage == "all" else [
        args.stage]

    session = requests.Session()
    try:
        for stage in stages:
            if stage == "properties":
                stage_properties(session, args.timeout, args.min_rows)
                save_inverse(fetch_inverse_pairs(session))
            elif stage == "classes":
                print(f"[relgraph] {save_classes(fetch_class_sizes(session)):,} classes",
                      file=sys.stderr)
            elif stage == "signatures":
                stage_signatures(load_properties(), session, args.timeout, args.min_rows)
            elif stage == "skeletons":
                stage_skeletons(out, floor=args.enumerate_floor,
                                extend_top=args.extend_top, gz=args.gzip)
            elif stage == "extend":
                stage_extend(out, min_pool=args.extends_measured, prefix_hops=args.prefix_hops,
                             floor=args.enumerate_floor, gz=args.gzip)
    finally:
        session.close()

    if args.stage in ("top", "all"):
        print(f"{'relations':<24} {'est_pool':>12} {'values':>9}  chain")
        for row in top_skeletons(out, args.top, args.hops, args.skip):
            print(f"{row['relations']:<24} {float(row['est_pool']):>12,.0f} "
                  f"{int(row['min_objects']):>9,}  {row['labels']}")


if __name__ == "__main__":
    main()
