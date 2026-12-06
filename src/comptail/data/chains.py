"""Build an N-hop split: every chain a `ChainSpec`'s relations allow, asked through its
templates.
"""

from __future__ import annotations

import argparse
import re
import string
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import requests

from comptail.config import WDQS_ENUM_TIMEOUT_S, WDQS_ENUM_URL
from comptail.data.naming import check_node_names, slug_from_nodes
from comptail.data.paths import items_path
from comptail.data.schema import Entity, MultiHopItem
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
from comptail.data.split import dump_multihop_items


def _tmpl_fields(tmpl: str) -> set[str]:
    """The named `{placeholders}` a format template references."""
    return {f for _, f, _, _ in string.Formatter().parse(tmpl) if f}


_YEAR_RE = re.compile(r"^(-?\d{1,4})-")


def year_from_literal(value: str) -> str | None:
    """The year of an XSD date like `1837-01-01T00:00:00Z`, negative for BCE, None if unparsed."""
    m = _YEAR_RE.match(value)
    return str(int(m.group(1))) if m else None


# How each head-qualifier kind renders its literal, keyed by the kind named in `head_qualifier`.
_QUALIFIER_PARSERS: dict[str, Callable[[str], str | None]] = {"year": year_from_literal}


def predicate_path(relation: str) -> str:
    """One hop's SPARQL predicate, a slash-joined relation composing into a path — see
    "Conventions & gotchas".
    """
    return "/".join(f"wdt:{pid}" for pid in relation.split("/"))


@dataclass(frozen=True)
class ChainSpec:
    """A fixed N-hop template — `relations` chains `node_names` head-to-answer, one sub-question per
    hop.
    """

    # One PID per hop, applied left to right over `node_names`, slash-joined for a property path.
    relations: tuple[str, ...]
    # Template parameter names, one per node, running head -> bridges -> answer.
    node_names: tuple[str, ...]
    question_tmpl: str
    sub_q_tmpls: tuple[str, ...]
    # One per prefix length 2..n_hops-1, asking the composed question truncated at that node, so
    # the marginal penalty can isolate the last composition step.
    prefix_q_tmpls: tuple[str, ...] = ()
    reasoning_type: str = "3hop_template"
    # The last hop yields a date literal, which carries no QID and so no enwiki sitelink.
    terminal_literal: bool = False
    # Classes (P279*-closed) a head may not instantiate, screening out a relation's discoveries.
    head_type_exclude: tuple[str, ...] = ()
    # Classes (P279*-closed) a head MUST instantiate, narrowing a relation to one head kind.
    head_type_include: tuple[str, ...] = ()
    # The head's surface is a "1234 Name" designation whose number identifies it on its own.
    head_numbered: bool = False
    # A `(pid, kind)` literal qualifying the head, exposed to its templates as `{head_<kind>}`.
    head_qualifier: tuple[str, str] | None = None
    # Which nodes the pattern requires an enwiki article on, empty meaning every entity node — a
    # deep chain reduces it because the join count is what decides the query plan.
    sitelink_nodes: tuple[int, ...] = ()


    def __post_init__(self) -> None:
        check_node_names(slug_from_nodes(self.node_names), self.node_names)
        if len(self.node_names) != len(self.relations) + 1:
            raise ValueError(
                f"{self.key}: {len(self.relations)} relations need "
                f"{len(self.relations) + 1} node names, got {len(self.node_names)}"
            )
        if len(self.sub_q_tmpls) != len(self.relations):
            raise ValueError(
                f"{self.key}: need one sub-question per hop, got "
                f"{len(self.sub_q_tmpls)} for {len(self.relations)} hops"
            )
        # The head's qualifier disambiguates the head, so it rides along wherever the head may be
        # named.
        head_ok = {self.node_names[0], *filter(None, (self.qualifier_field,))}
        # The composed question may name only the head, or it states a bridge the model should
        # have to recover.
        leaked = _tmpl_fields(self.question_tmpl) - head_ok
        if leaked:
            raise ValueError(
                f"{self.key}: the N-hop question names {sorted(leaked)} but may name only "
                f"{sorted(head_ok)}"
            )
        # Each single-hop control isolates one relation, so it may name only that hop's source.
        for i, tmpl in enumerate(self.sub_q_tmpls):
            allowed = head_ok if i == 0 else {self.node_names[i]}
            extra = _tmpl_fields(tmpl) - allowed
            if extra:
                raise ValueError(
                    f"{self.key}: sub-question {i} names {sorted(extra)} but may name only "
                    f"{sorted(allowed)}"
                )
        if len(self.prefix_q_tmpls) > max(self.n_hops - 2, 0):
            raise ValueError(
                f"{self.key}: a {self.n_hops}-hop chain has {max(self.n_hops - 2, 0)} intermediate "
                f"prefixes, got {len(self.prefix_q_tmpls)}"
            )
        # A prefix starts at the head like the composed question, so it may name only the head.
        for k, tmpl in enumerate(self.prefix_q_tmpls, start=2):
            extra = _tmpl_fields(tmpl) - head_ok
            if extra:
                raise ValueError(
                    f"{self.key}: prefix question p{k} names {sorted(extra)} but may name only "
                    f"{sorted(head_ok)}"
                )
        if self.head_qualifier and self.head_qualifier[1] not in _QUALIFIER_PARSERS:
            raise ValueError(
                f"{self.key}: unknown head qualifier kind {self.head_qualifier[1]!r}, "
                f"expected one of {sorted(_QUALIFIER_PARSERS)}"
            )
        # A designation number already identifies the head on its own, so a qualifier would only
        # add a surface the eponym stripper would then have to re-render.
        if self.head_qualifier and self.head_numbered:
            raise ValueError(f"{self.key}: a numbered head needs no qualifier to disambiguate it")
        stray = [i for i in self.sitelink_nodes if not 0 <= i < self.n_entity_nodes]
        if stray:
            raise ValueError(
                f"{self.key}: sitelink node(s) {stray} are outside the "
                f"{self.n_entity_nodes} entity nodes"
            )

    @property
    def key(self) -> str:
        """The dataset slug, which is the chain itself — see "Conventions & gotchas"."""
        return slug_from_nodes(self.node_names)

    @property
    def n_hops(self) -> int:
        return len(self.relations)

    @property
    def qualifier_field(self) -> str | None:
        """The template placeholder a head qualifier fills, e.g. `head_year`, or None if unused."""
        return f"head_{self.head_qualifier[1]}" if self.head_qualifier else None

    @property
    def n_entity_nodes(self) -> int:
        """How many nodes must carry an enwiki sitelink, i.e. all but a literal terminal."""
        return len(self.node_names) - (1 if self.terminal_literal else 0)

    @property
    def sitelink_indices(self) -> tuple[int, ...]:
        """The nodes the graph pattern requires an enwiki article on, every one by default."""
        return self.sitelink_nodes or tuple(range(self.n_entity_nodes))

    def _fields(self, names: Sequence[str], qualifier: str | None) -> dict[str, str]:
        """Every placeholder a template of this spec may reference."""
        fields = dict(zip(self.node_names, names, strict=True))
        if self.qualifier_field:
            fields[self.qualifier_field] = qualifier or ""
        return fields

    def question(self, names: Sequence[str], qualifier: str | None = None) -> str:
        return self.question_tmpl.format(**self._fields(names, qualifier))

    def sub_question(self, hop: int, names: Sequence[str], qualifier: str | None = None) -> str:
        return self.sub_q_tmpls[hop].format(**self._fields(names, qualifier))

    def prefix_question(self, k: int, names: Sequence[str], qualifier: str | None = None) -> str:
        """The composed question truncated at node `k`, for prefix lengths 2..n_hops-1."""
        return self.prefix_q_tmpls[k - 2].format(**self._fields(names, qualifier))

    def where_lines(
        self, *, titles: bool = True, sitelinks: bool = True, labels: bool = False,
        head_filter: bool = False,
    ) -> list[str]:
        """The graph pattern defining this chain, shared by the enumeration and the screener so
        both count the same thing.
        """
        lines = []
        kinds = " ".join(f"wd:{qid}" for qid in self.head_type_include)
        # Leading-triple form by default, since on a chain whose head class is narrower than its
        # first relation that is the plan QLever wants — see CLAUDE.md's "head type screen".
        if self.head_type_include and not head_filter:
            lines += [f"  VALUES ?headKind {{ {kinds} }}", "  ?n0 wdt:P31/wdt:P279* ?headKind ."]
        sitelink_set = set(self.sitelink_indices) if sitelinks else set()

        def node_lines(i: int) -> list[str]:
            out = []
            if i in sitelink_set:
                out.append(f"  ?n{i}Article schema:about ?n{i} ; schema:isPartOf <{ENWIKI}>"
                            + (f" ; schema:name ?n{i}Title ." if titles else " ."))
            if labels and i < self.n_entity_nodes:
                out.append(f'  OPTIONAL {{ ?n{i} rdfs:label ?n{i}Label . '
                            f'FILTER(LANG(?n{i}Label) = "en") }}')
            return out

        # A node's sitelink/label check is emitted the moment the node is bound, not batched at the
        # end — past ~5 hops the batched form pushes QLever's greedy planner onto a huge unfiltered
        # cross product before anything can narrow it, and it times out.
        lines += node_lines(0)
        for i, rel in enumerate(self.relations):
            lines.append(f"  ?n{i} {predicate_path(rel)} ?n{i + 1} .")
            lines += node_lines(i + 1)
        if self.head_qualifier:
            lines.append(f"  ?n0 wdt:{self.head_qualifier[0]} ?n0Qual .")
        # The membership-test form, for the opposite regime: a head class broader than the chain
        # itself, where the leading triple closes P31/P279* over the graph before a hop narrows it.
        if self.head_type_include and head_filter:
            lines += ["  FILTER EXISTS {", f"    VALUES ?headKind {{ {kinds} }}",
                      "    ?n0 wdt:P31/wdt:P279* ?headKind .", "  }"]
        return lines

    def sparql(self, limit: int | None = None) -> str:
        """SPARQL enumerating the chain with enwiki sitelinks on every entity node."""
        # A reduced set is a measurement shortcut, so building from one would leave a node with no
        # title to name it by.
        if self.sitelink_nodes:
            raise ValueError(
                f"{self.key}: sitelink_nodes={self.sitelink_nodes} measures a chain but cannot "
                f"build one, since every entity node needs its enwiki title"
            )
        lines = self.where_lines(labels=True)
        sel = " ".join(f"?n{i} ?n{i}Label ?n{i}Title" for i in range(self.n_entity_nodes))
        if self.head_qualifier:
            sel += " ?n0Qual"
        if self.terminal_literal:
            sel += f" ?n{self.n_hops}"
        body = "\n".join(lines)
        tail = f"\nLIMIT {int(limit)}" if limit is not None else ""
        return PREFIXES + f"\nSELECT DISTINCT {sel}\nWHERE {{\n{body}\n}}{tail}\n"


# The natural kinds a P61 head is *discovered* in rather than invented, led by the asteroids that
# were 82% of the unscreened pool — see "Conventions & gotchas".
DISCOVERED_KINDS: tuple[str, ...] = (
    "Q6999",       # astronomical object
    "Q16521",      # taxon
    "Q7239",       # organism
    "Q23038290",   # fossil taxon
    "Q40614",      # fossil
    "Q11344",      # chemical element
    "Q8054",       # protein
    "Q12136",      # disease
    "Q112193867",  # type of disease
    "Q169872",     # symptom
    "Q1441305",    # medical sign
    "Q4936952",    # anatomical structure
    "Q7946",       # mineral
    "Q8063",       # rock
    "Q736917",     # geological formation
    "Q271669",     # landform
    "Q839954",     # archaeological site
    "Q465299",     # archaeological culture
    "Q220659",     # archaeological artefact
    "Q173387",     # grave
    "Q381885",     # tomb
    "Q39614",      # cemetery
    "Q1640824",    # inscription
    "Q2221906",    # geographic location
    "Q82794",      # region
    "Q56061",      # administrative territorial entity
    "Q5",          # human
)

# P61 means "discoverer or inventor", so only the head type screen makes this a chain about
# inventions.
INVENTION_SCHOOL_SPEC = ChainSpec(
    relations=("P61", "P69", "P571"),  # inventor -> educated at -> inception
    node_names=("invention", "inventor", "school", "year"),
    question_tmpl=(
        "In what year was the university founded where the inventor of {invention} studied?"
    ),
    sub_q_tmpls=(
        "Who invented {invention}?",
        "Where did {inventor} study?",
        "In what year was {school} founded?",
    ),
    # The 2-hop prefix, whose accuracy against hop C's isolates the final composition step.
    prefix_q_tmpls=("Where did the inventor of {invention} study?",),
    terminal_literal=True,
    head_type_exclude=DISCOVERED_KINDS,
)

# The same skeleton on P84 (architect), whose heads are a genuinely deeper tail than the 2-hop pool.
BUILDING_ARCHITECT_SPEC = ChainSpec(
    relations=("P84", "P69", "P571"),  # architect -> educated at -> inception
    node_names=("building", "architect", "school", "year"),
    question_tmpl=(
        "In what year was the school founded where the architect of {building} studied?"
    ),
    sub_q_tmpls=(
        "Who was the architect of {building}?",
        "Where did {architect} study?",
        "In what year was {school} founded?",
    ),
    prefix_q_tmpls=("Where did the architect of {building} study?",),
    terminal_literal=True,
)

# The asteroids the invention chain screens out, as a numbered pool whose eponymous names are
# stripped rather than dropped.
ASTEROID_SCHOOL_SPEC = ChainSpec(
    relations=("P61", "P69", "P571"),  # discoverer -> educated at -> inception
    node_names=("asteroid", "discoverer", "school", "year"),
    question_tmpl=(
        "In what year was the university founded where the discoverer of asteroid {asteroid} "
        "studied?"
    ),
    sub_q_tmpls=(
        "Who discovered asteroid {asteroid}?",
        "Where did {discoverer} study?",
        "In what year was {school} founded?",
    ),
    prefix_q_tmpls=("Where did the discoverer of asteroid {asteroid} study?",),
    terminal_literal=True,
    head_type_include=("Q3863",),  # asteroid
    head_numbered=True,
)

# The 2-hop pool's own head->bridge hop extended to the school, so the two datasets share hop A.
WORK_SCHOOL_SPEC = ChainSpec(
    relations=("P50", "P69", "P571"),  # author -> educated at -> inception
    node_names=("work", "author", "school", "year"),
    question_tmpl=(
        "In what year was the school founded where the author of {work} studied?"
    ),
    sub_q_tmpls=(
        "Who was the author of {work}?",
        "Where did {author} study?",
        "In what year was {school} founded?",
    ),
    prefix_q_tmpls=("Where did the author of {work} study?",),
    terminal_literal=True,
)

# WORK_SCHOOL_SPEC truncated one hop early, so its composed question IS that chain's p2 prefix.
WORK_ALMA_MATER_SPEC = ChainSpec(
    relations=("P50", "P69"),  # author -> educated at
    node_names=("work", "author", "school"),
    question_tmpl="Where did the author of {work} study?",
    sub_q_tmpls=(
        "Who was the author of {work}?",
        "Where did {author} study?",
    ),
    reasoning_type="2hop_template",
)

# The 2-hop pool's skeleton on film, whose director axis is ~5x deeper than the author axis and
# whose release year is what disambiguates a remake — see "Conventions & gotchas".
FILM_DIRECTOR_BIRTHPLACE_SPEC = ChainSpec(
    relations=("P57", "P19"),  # director -> place of birth
    node_names=("film", "director", "birthplace"),
    question_tmpl="Where was the director of the {head_year} film {film} born?",
    sub_q_tmpls=(
        "Who directed the {head_year} film {film}?",
        "Where was {director} born?",
    ),
    reasoning_type="2hop_template",
    head_type_include=("Q11424",),  # film, which drops the TV episodes P57 also lands on
    head_qualifier=("P577", "year"),  # publication date, reduced to the earliest release
)

# `work_author_birthplace` continued one hop, so its composed question is this chain's p2
# prefix verbatim — see "Conventions & gotchas" on the answer axis before reading a result off it.
BIRTHPLACE_CAPITAL_SPEC = ChainSpec(
    relations=("P50", "P19", "P17/P36"),  # author -> place of birth -> its country's capital
    node_names=("work", "author", "birthplace", "capital"),
    question_tmpl="What is the national capital of the birthplace of the author of {work}?",
    sub_q_tmpls=(
        "Who was the author of {work}?",
        "Where was {author} born?",
        "What is the national capital of the country that {birthplace} is in?",
    ),
    prefix_q_tmpls=("Where was the author of {work} born?",),
)

# Six hops deep, filtered on the birthplace itself being a NATIONAL capital (P1376), not merely
# in one — a narrower, rarer condition than `BIRTHPLACE_CAPITAL_SPEC`'s P17/P36 path.
ARTICLE_AUTHOR_OCCUPATION_SPEC = ChainSpec(
    relations=("P50", "P19", "P1376", "P6", "P22", "P106"),
    node_names=("article", "author", "birth", "capital", "government", "father", "occupation"),
    question_tmpl=(
        "What is the occupation of the father of the head of government of the capital of the "
        "birthplace of the author of {article}?"
    ),
    sub_q_tmpls=(
        "Who was the author of {article}?",
        "Where was {author} born?",
        "What is {birth} the capital of?",
        "Who is the head of government of {capital}?",
        "Who is {government}'s father?",
        "What is {father}'s occupation?",
    ),
    prefix_q_tmpls=(
        "Where was the author of {article} born?",
        "What is the capital of the birthplace of the author of {article}?",
        "Who is the head of government of the capital of the birthplace of the author of "
        "{article}?",
        "Who is the father of the head of government of the capital of the birthplace of the "
        "author of {article}?",
    ),
    reasoning_type="6hop_template",
)

# The deepest sports-venue path the 2026-08-21 metapath walk found that never returns to a node it
# has already visited (fanout 1.23, 312 of 503 sampled heads resolving).
SPORTS_VENUE_CAPITAL_SPEC = ChainSpec(
    relations=("P131", "P131", "P36"),  # located in -> located in -> capital
    node_names=("venue", "settlement", "region", "capital"),
    question_tmpl=(
        "What is the capital of the region that contains the settlement where {venue} is located?"
    ),
    sub_q_tmpls=(
        "In what settlement is {venue} located?",
        "In what region is {settlement} located?",
        "What is the capital of {region}?",
    ),
    prefix_q_tmpls=("In what region is the settlement where {venue} is located?",),
    head_type_include=("Q1076486",),
)

# The `P13602` music chains enter through a neighbouring single (`P155`/`P156`), since a single and
# its own album share a performer and the album hop would otherwise be a shortcut.
SINGLE_PREDECESSOR_CAPITAL_SPEC = ChainSpec(
    # follows -> from album -> performer -> label -> founder -> born -> in -> capital
    relations=("P155", "P13602", "P175", "P264", "P112", "P19", "P131", "P36"),
    node_names=(
        "single", "predecessor", "album", "performer", "label", "founder", "birthplace", "region",
        "capital",
    ),
    question_tmpl=(
        "What is the capital of the administrative region containing the birthplace of the founder "
        "of the record label of the performer of the album that the single preceding {single} is "
        "taken from?"
    ),
    sub_q_tmpls=(
        "What single comes immediately before {single}?",
        "What album or EP is the single {predecessor} taken from?",
        "Who performs {album}?",
        "What record label is {performer} signed to?",
        "Who founded {label}?",
        "Where was {founder} born?",
        "What administrative region is {birthplace} located in?",
        "What is the capital of {region}?",
    ),
    prefix_q_tmpls=(
        "What album or EP is the single preceding {single} taken from?",
        "Who performs the album that the single preceding {single} is taken from?",
        "What record label is the performer signed to of the album that the single preceding "
        "{single} is taken from?",
        "Who founded the record label of the performer of the album that the single preceding "
        "{single} is taken from?",
        "Where was the founder born of the record label of the performer of the album that the "
        "single preceding {single} is taken from?",
        "What administrative region contains the birthplace of the founder of the record label of "
        "the performer of the album that the single preceding {single} is taken from?",
    ),
    reasoning_type="8hop_template",
)

# pool 6,506 / 218 answers / bridge 0.0042 — the best-answered of the five.
SINGLE_SUCCESSOR_CAPITAL_SPEC = ChainSpec(
    # followed by -> from album -> performer -> label -> founder -> born -> in -> capital
    relations=("P156", "P13602", "P175", "P264", "P112", "P19", "P131", "P36"),
    node_names=(
        "single", "successor", "album", "performer", "label", "founder", "birthplace", "region",
        "capital",
    ),
    question_tmpl=(
        "What is the capital of the administrative region containing the birthplace of the founder "
        "of the record label of the performer of the album that the single following {single} is "
        "taken from?"
    ),
    sub_q_tmpls=(
        "What single comes immediately after {single}?",
        "What album or EP is the single {successor} taken from?",
        "Who performs {album}?",
        "What record label is {performer} signed to?",
        "Who founded {label}?",
        "Where was {founder} born?",
        "What administrative region is {birthplace} located in?",
        "What is the capital of {region}?",
    ),
    prefix_q_tmpls=(
        "What album or EP is the single following {single} taken from?",
        "Who performs the album that the single following {single} is taken from?",
        "What record label is the performer signed to of the album that the single following "
        "{single} is taken from?",
        "Who founded the record label of the performer of the album that the single following "
        "{single} is taken from?",
        "Where was the founder born of the record label of the performer of the album that the "
        "single following {single} is taken from?",
        "What administrative region contains the birthplace of the founder of the record label of "
        "the performer of the album that the single following {single} is taken from?",
    ),
    reasoning_type="8hop_template",
)

# pool 5,897 / 192 answers / 7 of 8 relations hand-phrased, the most askable of the five.
SINGLE_ALBUM_WATER_SPEC = ChainSpec(
    # from album -> performer -> label -> founder -> born -> in -> capital -> on water
    relations=("P13602", "P175", "P264", "P112", "P19", "P131", "P36", "P206"),
    node_names=(
        "single", "album", "performer", "label", "founder", "birthplace", "region", "capital",
        "water",
    ),
    question_tmpl=(
        "What body of water is the capital located on of the administrative region containing the "
        "birthplace of the founder of the record label of the performer of the album that "
        "{single} is taken from?"
    ),
    sub_q_tmpls=(
        "What album or EP is the single {single} taken from?",
        "Who performs {album}?",
        "What record label is {performer} signed to?",
        "Who founded {label}?",
        "Where was {founder} born?",
        "What administrative region is {birthplace} located in?",
        "What is the capital of {region}?",
        "What body of water is {capital} located on?",
    ),
    prefix_q_tmpls=(
        "Who performs the album that {single} is taken from?",
        "What record label is the performer signed to of the album that {single} is taken from?",
        "Who founded the record label of the performer of the album that {single} is taken from?",
        "Where was the founder born of the record label of the performer of the album that "
        "{single} is taken from?",
        "What administrative region contains the birthplace of the founder of the record label of "
        "the performer of the album that {single} is taken from?",
        "What is the capital of the administrative region containing the birthplace of the founder "
        "of the record label of the performer of the album that {single} is taken from?",
    ),
    reasoning_type="8hop_template",
)


BUSINESS_LOCATION_ENTITY_ENTITY2_GOVERNMENT_EDUCATED_ENTITY22_CAPITAL_COUNTRY_SPEC = ChainSpec(
    relations=(
        'P159',
        'P131',
        'P131',
        'P6',
        'P69',
        'P131',
        'P1376',
        'P17',
    ),
    node_names=(
        'business',
        'location',
        'entity',
        'entity2',
        'government',
        'educated',
        'entity22',
        'capital',
        'country',
    ),
    question_tmpl='What country is the place that the area containing the school that the head of '
                  'government of the area containing the area containing the headquarters of '
                  '{business} attended is the capital of in?',
    sub_q_tmpls=(
        'Where is {business} headquartered?',
        'What administrative area is {location} located in?',
        'What administrative area is {entity} located in?',
        'Who is the head of government of {entity2}?',
        'Where did {government} study?',
        'What administrative area is {educated} located in?',
        'What is {entity22} the capital of?',
        'What country is {capital} in?',
    ),
    prefix_q_tmpls=(
        'What administrative area is the headquarters of {business} located in?',
        'What administrative area is the area containing the headquarters of {business} located '
        'in?',
        'Who is the head of government of the area containing the area containing the '
        'headquarters of {business}?',
        'Where did the head of government of the area containing the area containing the '
        'headquarters of {business} study?',
        'What administrative area is the school that the head of government of the area '
        'containing the area containing the headquarters of {business} attended located in?',
        'What is the area containing the school that the head of government of the area '
        'containing the area containing the headquarters of {business} attended the capital of?',
    ),
    reasoning_type='8hop_template',
    head_type_include=('Q4830453',),
    sitelink_nodes=(0, 8),
)

BUILDING_ENTITY_ENTITY2_CAPITAL_WATER_COUNTRY_POINT_COUNTRY2_STATE_SPEC = ChainSpec(
    relations=(
        'P131',
        'P131',
        'P36',
        'P206',
        'P205',
        'P610',
        'P17',
        'P35',
    ),
    node_names=(
        'building',
        'entity',
        'entity2',
        'capital',
        'water',
        'country',
        'point',
        'country2',
        'state',
    ),
    question_tmpl='Who is the head of state of the country that the highest point of the basin '
                  'country of the body of water that the capital of the area containing the area '
                  'containing {building} is on is in?',
    sub_q_tmpls=(
        'What administrative area is {building} located in?',
        'What administrative area is {entity} located in?',
        'What is the capital of {entity2}?',
        'What body of water is {capital} located on?',
        'What country is the drainage basin of {water} in?',
        'What is the highest point of {country}?',
        'What country is {point} in?',
        'Who is the head of state of {country2}?',
    ),
    prefix_q_tmpls=(
        'What administrative area is the area containing {building} located in?',
        'What is the capital of the area containing the area containing {building}?',
        'What body of water is the capital of the area containing the area containing {building} '
        'located on?',
        'What country is the drainage basin of the body of water that the capital of the area '
        'containing the area containing {building} is on in?',
        'What is the highest point of the basin country of the body of water that the capital of '
        'the area containing the area containing {building} is on?',
        'What country is the highest point of the basin country of the body of water that the '
        'capital of the area containing the area containing {building} is on in?',
    ),
    reasoning_type='8hop_template',
    head_type_include=('Q16970',),
    sitelink_nodes=(0, 8),
)

ASTEROID_DISCOVERY_ENTITY_ENTITY2_CAPITAL_WATER_COUNTRY_GOVERNMENT_HOLDER_SPEC = ChainSpec(
    relations=(
        'P65',
        'P131',
        'P131',
        'P36',
        'P206',
        'P17',
        'P1313',
        'P1308',
    ),
    node_names=(
        'asteroid',
        'discovery',
        'entity',
        'entity2',
        'capital',
        'water',
        'country',
        'government',
        'holder',
    ),
    question_tmpl='Who holds the office of the office of the head of government of the country '
                  'that the body of water that the capital of the area containing the area '
                  'containing the site where {asteroid} was discovered is on is in?',
    sub_q_tmpls=(
        'Where was {asteroid} discovered?',
        'What administrative area is {discovery} located in?',
        'What administrative area is {entity} located in?',
        'What is the capital of {entity2}?',
        'What body of water is {capital} located on?',
        'What country is {water} in?',
        'What office does the head of government of {country} hold?',
        'Who holds the office of {government}?',
    ),
    prefix_q_tmpls=(
        'What administrative area is the site where {asteroid} was discovered located in?',
        'What administrative area is the area containing the site where {asteroid} was discovered '
        'located in?',
        'What is the capital of the area containing the area containing the site where {asteroid} '
        'was discovered?',
        'What body of water is the capital of the area containing the area containing the site '
        'where {asteroid} was discovered located on?',
        'What country is the body of water that the capital of the area containing the area '
        'containing the site where {asteroid} was discovered is on in?',
        'What office does the head of government of the country that the body of water that the '
        'capital of the area containing the area containing the site where {asteroid} was '
        'discovered is on is in hold?',
    ),
    reasoning_type='8hop_template',
    head_type_include=('Q3863',),
    sitelink_nodes=(0, 8),
)

CHAIN_SPECS = {
    s.key: s
    for s in (
        INVENTION_SCHOOL_SPEC,
        BUILDING_ARCHITECT_SPEC,
        ASTEROID_SCHOOL_SPEC,
        WORK_SCHOOL_SPEC,
        WORK_ALMA_MATER_SPEC,
        FILM_DIRECTOR_BIRTHPLACE_SPEC,
        BIRTHPLACE_CAPITAL_SPEC,
        ARTICLE_AUTHOR_OCCUPATION_SPEC,
        SPORTS_VENUE_CAPITAL_SPEC,
        SINGLE_PREDECESSOR_CAPITAL_SPEC,
        SINGLE_SUCCESSOR_CAPITAL_SPEC,
        SINGLE_ALBUM_WATER_SPEC,
        BUSINESS_LOCATION_ENTITY_ENTITY2_GOVERNMENT_EDUCATED_ENTITY22_CAPITAL_COUNTRY_SPEC,
        BUILDING_ENTITY_ENTITY2_CAPITAL_WATER_COUNTRY_POINT_COUNTRY2_STATE_SPEC,
        ASTEROID_DISCOVERY_ENTITY_ENTITY2_CAPITAL_WATER_COUNTRY_GOVERNMENT_HOLDER_SPEC,
    )
}


# --- pure row -> item mapping (no network) -----------------------------------
def _entity_from_row(row: dict, var: str) -> Entity:
    name = value_of(row, f"{var}Label") or ""
    title = value_of(row, f"{var}Title")
    # Both endpoints can return a missing or bare-QID label, so fall back to the enwiki title.
    if not name or is_bare_qid(name):
        name = title or name
    return Entity(
        name=name,
        qid=qid_from_uri(value_of(row, var) or ""),
        aliases=split_aliases(value_of(row, f"{var}AltLabel"), name),
        wiki_title=title,
    )


def head_qualifier_of(row: dict, spec: ChainSpec) -> str | None:
    """A row's rendered head qualifier, or None when the spec has none or cannot parse the
    literal.
    """
    if not spec.head_qualifier:
        return None
    raw = value_of(row, "n0Qual")
    return _QUALIFIER_PARSERS[spec.head_qualifier[1]](raw) if raw else None


def row_to_item(row: dict, spec: ChainSpec) -> MultiHopItem | None:
    """Map one SPARQL row to a `MultiHopItem`, or None when any node lacks an id or a name."""
    qualifier = head_qualifier_of(row, spec)
    # A head whose qualifier will not render cannot be asked about unambiguously, so drop it.
    if spec.head_qualifier and not qualifier:
        return None
    nodes = [_entity_from_row(row, f"n{i}") for i in range(spec.n_entity_nodes)]
    # The enwiki title always carries the designation number, which a stale Wikidata label may not.
    if spec.head_numbered and nodes[0].wiki_title:
        nodes[0] = replace(nodes[0], name=nodes[0].wiki_title)
    if spec.terminal_literal:
        raw = value_of(row, f"n{spec.n_hops}")
        year = year_from_literal(raw) if raw else None
        if not year:
            return None
        # A literal terminal deliberately carries no QID, which is what excludes it from the
        # pageviews axis.
        nodes.append(Entity(name=year))
    if any(not n.name for n in nodes) or any(not n.qid for n in nodes[: spec.n_entity_nodes]):
        return None
    names = [n.name for n in nodes]
    return MultiHopItem(
        item_id=f"{spec.key}-{nodes[0].qid}",
        dataset=spec.key,
        question=spec.question(names, qualifier),
        nodes=tuple(nodes),
        sub_questions=tuple(spec.sub_question(i, names, qualifier) for i in range(spec.n_hops)),
        prefix_questions=tuple(
            spec.prefix_question(k, names, qualifier)
            for k in range(2, 2 + len(spec.prefix_q_tmpls))
        ),
        head_qualifier=qualifier,
        reasoning_type=spec.reasoning_type,
        aliases_expanded=True,
    )


def reduce_head_qualifier(rows: Sequence[dict], spec: ChainSpec) -> list[dict]:
    """Pin every row of a head to that head's EARLIEST qualifier, so a multi-valued literal cannot
    make the surface depend on row order.
    """
    if not spec.head_qualifier:
        return list(rows)
    best: dict[str, str] = {}
    for row in rows:
        head, rendered = value_of(row, "n0") or "", head_qualifier_of(row, spec)
        if rendered is not None and (head not in best or int(rendered) < int(best[head])):
            best[head] = rendered
    out = []
    for row in rows:
        pinned = best.get(value_of(row, "n0") or "")
        out.append(row if pinned is None
                   else {**row, "n0Qual": {"type": "literal", "value": f"{pinned}-01-01"}})
    return out


def items_from_rows(rows: Iterable[dict], spec: ChainSpec) -> list[MultiHopItem]:
    """Map rows to items de-duped on item_id, dropping any chain whose gold is multi-valued at any
    hop.
    """
    from collections import defaultdict

    rows = reduce_head_qualifier(list(rows), spec)
    mapped: list[MultiHopItem] = []
    # One src-node -> {targets} map per hop, so ambiguity is caught wherever it appears.
    targets: list[dict[str, set[str]]] = [defaultdict(set) for _ in range(spec.n_hops)]
    for row in rows:
        item = row_to_item(row, spec)
        if item is None:
            continue
        mapped.append(item)
        for h in range(spec.n_hops):
            tgt = item.nodes[h + 1]
            targets[h][item.nodes[h].qid or ""].add(tgt.qid or tgt.name)

    out: dict[str, MultiHopItem] = {}
    for item in mapped:
        if any(len(targets[h][item.nodes[h].qid or ""]) != 1 for h in range(spec.n_hops)):
            continue
        out.setdefault(item.item_id, item)
    return list(out.values())


# Source QIDs per out-degree query, small enough that a VALUES block stays cheap to plan.
_DEGREE_CHUNK = 1500


def true_out_degree_ambiguous(
    relation: str, qids: Iterable[str], session: requests.Session | None = None,
) -> set[str]:
    """The QIDs a relation truly gives several values, whether or not those branches completed."""
    pool = sorted(set(qids))
    found: set[str] = set()
    for i in range(0, len(pool), _DEGREE_CHUNK):
        sources = " ".join(f"wd:{qid}" for qid in pool[i : i + _DEGREE_CHUNK])
        q = (
            PREFIXES + f"\nSELECT ?s\nWHERE {{\n  {{ SELECT ?s (COUNT(DISTINCT ?o) AS ?k)\n"
            f"    WHERE {{\n      VALUES ?s {{ {sources} }}\n"
            f"      ?s {predicate_path(relation)} ?o .\n    }} GROUP BY ?s\n  }}\n"
            f"  FILTER(?k > 1)\n}}\n"
        )
        rows = run_sparql(q, url=WDQS_ENUM_URL, timeout_s=WDQS_ENUM_TIMEOUT_S, session=session)
        found |= {qid for row in rows if (qid := qid_from_uri(value_of(row, "s") or ""))}
    return found


def true_ambiguous_hops(
    spec: ChainSpec, items: Sequence[MultiHopItem], session: requests.Session | None = None,
) -> dict[int, set[str]]:
    """Each hop's truly multi-valued source QIDs, asked over the sources this build produced."""
    out: dict[int, set[str]] = {}
    for hop, relation in enumerate(spec.relations):
        sources = {qid for item in items if (qid := item.nodes[hop].qid)}
        if flagged := true_out_degree_ambiguous(relation, sources, session):
            out[hop] = flagged
    return out


def drop_true_ambiguous(
    items: Sequence[MultiHopItem], flagged: dict[int, set[str]],
) -> tuple[list[MultiHopItem], list[MultiHopItem]]:
    """Split items into (kept, dropped), the latter passing through a flagged source at its hop."""
    kept: list[MultiHopItem] = []
    dropped: list[MultiHopItem] = []
    for item in items:
        bad = any(item.nodes[hop].qid in qids for hop, qids in flagged.items())
        (dropped if bad else kept).append(item)
    return kept, dropped


# Tokens too generic for a shared one to signal that the head is named after the bridge.
_LEAK_STOPWORDS = frozenset({
    "the", "of", "a", "an", "and", "in", "for", "de", "la", "le", "von", "van", "der", "no",
    "system", "theory", "equation", "law", "effect", "model", "method", "process", "machine",
    "test", "rule", "number", "building", "house", "church", "hall", "tower", "school", "museum",
    "station", "bridge", "theatre", "theater", "hotel", "park", "centre", "center", "memorial",
})


def _name_stems(text: str) -> set[str]:
    """Five-character stems of a name's content words, which is what makes `Burgers'` match
    `Burgers`.
    """
    text = re.sub(r"\s*\([^)]*\)\s*$", "", text)
    return {t[:5] for t in re.findall(r"[a-z]+", text.lower())
            if len(t) > 2 and t not in _LEAK_STOPWORDS}


def head_reveals_bridge(item: MultiHopItem) -> bool:
    """Whether the composed question gives a bridge away, so the chain is shorter than it looks."""
    # Stems catch eponymy on the first bridge, where the head is named after a person.
    if _name_stems(item.nodes[0].name) & _name_stems(item.nodes[1].name):
        return True
    # An entity answer is given away the same way a bridge is; a literal terminal carries no QID.
    downstream = [*item.bridges, *([item.answer] if item.answer.qid else [])]
    # Verbatim containment is the validator's own hard-error rule, applied to every node.
    return any(n.name and n.name in item.question for n in downstream)


# A numbered minor planet's surface is "(1234) Foo", whose number names it without naming anyone.
_DESIGNATION_RE = re.compile(r"^\(?(\d+)\)?\s+(\S.*)$")


def split_designation(name: str) -> tuple[str, str] | None:
    """A numbered head's `(number, name)` halves, or None when it carries no leading number."""
    m = _DESIGNATION_RE.match(name.strip())
    return (m.group(1), m.group(2)) if m else None


def head_is_bare_number(item: MultiHopItem) -> bool:
    """Whether a head's surface is only its designation number, its whole name having been
    eponymous.
    """
    return item.head.name.strip().isdigit()


def _retemplate(item: MultiHopItem, spec: ChainSpec, nodes: tuple[Entity, ...]) -> MultiHopItem:
    """The item with new nodes and every question re-rendered from their names."""
    names = [n.name for n in nodes]
    qual = item.head_qualifier
    return replace(
        item,
        nodes=nodes,
        question=spec.question(names, qual),
        sub_questions=tuple(spec.sub_question(i, names, qual) for i in range(spec.n_hops)),
        prefix_questions=tuple(
            spec.prefix_question(k, names, qual)
            for k in range(2, 2 + len(spec.prefix_q_tmpls))
        ),
    )


def strip_head_eponyms(item: MultiHopItem, spec: ChainSpec) -> MultiHopItem | None:
    """The item with every bridge-revealing token dropped from a numbered head's name, or None when
    the head carries no number to keep it identifiable.
    """
    parts = split_designation(item.head.name)
    if parts is None:
        return None
    number, name = parts
    bad = set().union(*(_name_stems(b.name) for b in item.bridges))
    kept = [tok for tok in name.split() if not (_name_stems(tok) & bad)]
    if len(kept) == len(name.split()):
        return item
    # A remnant of nothing but stopwords ("1666 van") identifies nothing, so let the number stand.
    if not _name_stems(" ".join(kept)):
        kept = []
    # The number survives alone when the whole name was eponymous, which the caller may reject.
    head = replace(item.head, name=" ".join([number, *kept]).strip())
    return _retemplate(item, spec, (head, *item.nodes[1:]))


def partition_numbered_eponyms(
    items: Iterable[MultiHopItem], spec: ChainSpec
) -> tuple[list[MultiHopItem], list[MultiHopItem], list[MultiHopItem]]:
    """Split numbered heads into (untouched, stripped, bare) — nothing given away, some name tokens
    removed, and the whole name removed.
    """
    untouched, stripped, bare = [], [], []
    for item in items:
        rewritten = strip_head_eponyms(item, spec)
        # An unnumbered head is left for the leakage screen, which drops it if it gives a bridge
        # away.
        if rewritten is None or rewritten.head.name == item.head.name:
            untouched.append(item)
        elif head_is_bare_number(rewritten):
            bare.append(rewritten)
        else:
            stripped.append(rewritten)
    return untouched, stripped, bare


def partition_name_leakage(
    items: Iterable[MultiHopItem],
) -> tuple[list[MultiHopItem], list[MultiHopItem]]:
    """Split items into (kept, eponymous), the latter being unusable rather than merely noisy."""
    kept: list[MultiHopItem] = []
    leaked: list[MultiHopItem] = []
    for item in items:
        (leaked if head_reveals_bridge(item) else kept).append(item)
    return kept, leaked


def has_vacuous_hop(item: MultiHopItem) -> bool:
    """Whether some hop lands back on its own source, so the chain is shorter than it claims."""
    ids = [n.qid or n.name for n in item.nodes]
    return any(a == b for a, b in zip(ids, ids[1:], strict=False))


def partition_vacuous_hops(
    items: Iterable[MultiHopItem],
) -> tuple[list[MultiHopItem], list[MultiHopItem]]:
    """Split items into (kept, vacuous), the latter carrying an identity hop — see "Conventions &
    gotchas".
    """
    kept: list[MultiHopItem] = []
    vacuous: list[MultiHopItem] = []
    for item in items:
        (vacuous if has_vacuous_hop(item) else kept).append(item)
    return kept, vacuous


def partition_surface_collisions(
    items: Iterable[MultiHopItem],
) -> tuple[list[MultiHopItem], list[MultiHopItem]]:
    """Split items into (kept, colliding), the latter sharing a question with a DIFFERENT gold
    chain — see "Conventions & gotchas" on film remakes.
    """
    from collections import defaultdict

    pool = list(items)
    chains: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for item in pool:
        chains[item.question].add(tuple(n.qid or n.name for n in item.nodes[1:]))
    kept: list[MultiHopItem] = []
    colliding: list[MultiHopItem] = []
    for item in pool:
        (colliding if len(chains[item.question]) > 1 else kept).append(item)
    return kept, colliding


# --- network -----------------------------------------------------------------
# One VALUES block of heads per round-trip, sized to keep the type query inside a second.
_TYPE_BATCH = 400


def discovered_head_qids(
    qids: Iterable[str],
    exclude: Sequence[str],
    session: requests.Session | None = None,
) -> set[str]:
    """The subset of `qids` instantiating one of `exclude` transitively, i.e. found not made."""
    if not exclude:
        return set()
    pool = sorted(set(qids))
    bad = " ".join(f"wd:{qid}" for qid in exclude)
    found: set[str] = set()
    for i in range(0, len(pool), _TYPE_BATCH):
        heads = " ".join(f"wd:{qid}" for qid in pool[i : i + _TYPE_BATCH])
        q = (
            PREFIXES + f"\nSELECT DISTINCT ?h\nWHERE {{\n  VALUES ?h {{ {heads} }}\n"
            f"  VALUES ?bad {{ {bad} }}\n  ?h wdt:P31/wdt:P279* ?bad .\n}}\n"
        )
        rows = run_sparql(q, url=WDQS_ENUM_URL, timeout_s=WDQS_ENUM_TIMEOUT_S, session=session)
        found |= {qid for row in rows if (qid := qid_from_uri(value_of(row, "h") or ""))}
    return found


def partition_discovered_heads(
    items: Sequence[MultiHopItem],
    spec: ChainSpec,
    session: requests.Session | None = None,
) -> tuple[list[MultiHopItem], list[MultiHopItem]]:
    """Split items into (kept, discovered), the latter being what P61's `discoverer` sense drags
    in.
    """
    bad = discovered_head_qids(
        (it.nodes[0].qid or "" for it in items), spec.head_type_exclude, session
    )
    kept: list[MultiHopItem] = []
    discovered: list[MultiHopItem] = []
    for item in items:
        (discovered if (item.nodes[0].qid or "") in bad else kept).append(item)
    return kept, discovered


# Past this many entity nodes, a single query joining every enwiki sitelink inline pushes QLever's
# planner onto the stall `metapath.py`'s STRICT_HOPS=4 dodges — see `fetch_rows_staged`.
STAGED_FETCH_ENTITY_NODES = 4
_TITLE_CHUNK = 1500


def _titles_map_qlever(
    qids: Iterable[str], session: requests.Session | None
) -> dict[str, tuple[str, str]]:
    """``{qid: (title, label)}`` from QLever, batched over a VALUES set rather than joined inline
    at every chain node.
    """
    qids = list(qids)
    out: dict[str, tuple[str, str]] = {}
    for i in range(0, len(qids), _TITLE_CHUNK):
        chunk = qids[i : i + _TITLE_CHUNK]
        values = " ".join(f"wd:{q}" for q in chunk)
        query = PREFIXES + f"""
SELECT ?e ?eTitle ?eLabel WHERE {{
  VALUES ?e {{ {values} }}
  ?eArticle schema:about ?e ; schema:isPartOf <{ENWIKI}> ; schema:name ?eTitle .
  OPTIONAL {{ ?e rdfs:label ?eLabel . FILTER(LANG(?eLabel) = "en") }}
}}
"""
        for r in run_sparql(
            query, url=WDQS_ENUM_URL, timeout_s=WDQS_ENUM_TIMEOUT_S, session=session
        ):
            qid = qid_from_uri(value_of(r, "e") or "")
            title = value_of(r, "eTitle")
            if qid and title:
                out[qid] = (title, value_of(r, "eLabel") or title)
    return out


# Heads per VALUES-bound traversal query, the same order of magnitude as `metapath.py`'s per-class
# walk batch — a query that starts from a small BOUND set of heads and traverses forward is cheap
# for QLever's planner even 7 hops deep, unlike leaving ?n0 unbound across the whole graph.
_HEAD_CHUNK = 400


def _head_qids_qlever(spec: ChainSpec, session: requests.Session | None) -> list[str]:
    """Every enwiki-sitelinked head this chain's first hop and head-type screen admit, queried on
    its own so the deep traversal below never has to resolve the head class itself.
    """
    lines = []
    if spec.head_type_include:
        good = " ".join(f"wd:{qid}" for qid in spec.head_type_include)
        lines += [f"  VALUES ?headKind {{ {good} }}", "  ?n0 wdt:P31/wdt:P279* ?headKind ."]
    lines.append(f"  ?n0 {predicate_path(spec.relations[0])} ?n1 .")
    lines.append(f"  ?n0Article schema:about ?n0 ; schema:isPartOf <{ENWIKI}> .")
    body = "\n".join(lines)
    query = PREFIXES + f"\nSELECT DISTINCT ?n0\nWHERE {{\n{body}\n}}\n"
    rows = run_sparql(query, url=WDQS_ENUM_URL, timeout_s=WDQS_ENUM_TIMEOUT_S, session=session)
    return [qid for r in rows if (qid := qid_from_uri(value_of(r, "n0") or ""))]


def _chain_from_heads_sparql(spec: ChainSpec, qids: Sequence[str]) -> str:
    """One VALUES-bound chunk of heads traversing every hop, entity QIDs only — no wikipedia join,
    no title.
    """
    values = " ".join(f"wd:{q}" for q in qids)
    lines = [f"  VALUES ?n0 {{ {values} }}"]
    for i, rel in enumerate(spec.relations):
        lines.append(f"  ?n{i} {predicate_path(rel)} ?n{i + 1} .")
    if spec.head_qualifier:
        lines.append(f"  ?n0 wdt:{spec.head_qualifier[0]} ?n0Qual .")
    sel = " ".join(f"?n{i}" for i in range(spec.n_entity_nodes))
    if spec.head_qualifier:
        sel += " ?n0Qual"
    if spec.terminal_literal:
        sel += f" ?n{spec.n_hops}"
    body = "\n".join(lines)
    return PREFIXES + f"\nSELECT DISTINCT {sel}\nWHERE {{\n{body}\n}}\n"


def fetch_rows_staged(
    spec: ChainSpec,
    limit: int | None = None,
    session: requests.Session | None = None,
    workers: int = 1,
) -> list[dict]:
    """Enumerate a spec's chains by first resolving the head population, then traversing every hop
    from small VALUES-bound chunks of it, with every node's enwiki title fetched after in its own
    batched lookup — so a deep chain never asks QLever to plan one join spanning every hop AND
    every wikipedia sitelink from an unbound start.
    """
    heads = _head_qids_qlever(spec, session)
    if limit is not None:
        heads = heads[:limit]
    chunks = [heads[i : i + _HEAD_CHUNK] for i in range(0, len(heads), _HEAD_CHUNK)]

    def traverse(chunk: list[str]) -> list[dict]:
        # A per-thread session, since one `requests.Session` is not safe to share across threads.
        return run_sparql(
            _chain_from_heads_sparql(spec, chunk), url=WDQS_ENUM_URL,
            timeout_s=WDQS_ENUM_TIMEOUT_S, session=None if workers > 1 else session,
        )

    bare: list[dict] = []
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for part in pool.map(traverse, chunks):
                bare.extend(part)
    else:
        for chunk in chunks:
            bare.extend(traverse(chunk))
    qids = {
        qid
        for row in bare
        for i in range(spec.n_entity_nodes)
        if (qid := qid_from_uri(value_of(row, f"n{i}") or ""))
    }
    titles = _titles_map_qlever(qids, session)
    aliases = fetch_aliases(qids, session)
    rows: list[dict] = []
    for row in bare:
        # The single-query build inner-joins every node's sitelink, so a chain missing even one
        # node's title is dropped here rather than reaching `items_from_rows` half-named.
        named = [
            q
            for i in range(spec.n_entity_nodes)
            if (q := qid_from_uri(value_of(row, f"n{i}") or "")) and q in titles
        ]
        if len(named) != spec.n_entity_nodes:
            continue
        out = dict(row)
        for i, qid in enumerate(named):
            title, label = titles[qid]
            out[f"n{i}Title"] = {"type": "literal", "value": title}
            out[f"n{i}Label"] = {"type": "literal", "value": label}
            if qid in aliases:
                out[f"n{i}AltLabel"] = {"type": "literal", "value": aliases[qid]}
        rows.append(out)
    return rows


def fetch_rows(
    spec: ChainSpec,
    limit: int | None = None,
    session: requests.Session | None = None,
    staged: bool | None = None,
) -> list[dict]:
    """Enumerate a spec's chains on QLever and restitch aliases into WDQS's row shape, `staged`
    overriding the node-count heuristic for a chain the one-query form cannot plan.
    """
    if staged if staged is not None else spec.n_entity_nodes > STAGED_FETCH_ENTITY_NODES:
        return fetch_rows_staged(spec, limit=limit, session=session)
    rows = run_sparql(
        spec.sparql(limit=limit),
        url=WDQS_ENUM_URL,
        timeout_s=WDQS_ENUM_TIMEOUT_S,
        session=session,
    )
    qids = {
        qid
        for row in rows
        for i in range(spec.n_entity_nodes)
        if (qid := qid_from_uri(value_of(row, f"n{i}") or ""))
    }
    aliases = fetch_aliases(qids, session)
    for row in rows:
        for i in range(spec.n_entity_nodes):
            qid = qid_from_uri(value_of(row, f"n{i}") or "")
            if qid and qid in aliases:
                row[f"n{i}AltLabel"] = {"type": "literal", "value": aliases[qid]}
    return rows


def build_chain_items(
    spec: ChainSpec = INVENTION_SCHOOL_SPEC,
    limit: int | None = None,
    session: requests.Session | None = None,
) -> list[MultiHopItem]:
    """Enumerate a spec's chains and return normalized items, with `limit` for smoke tests only."""
    return items_from_rows(fetch_rows(spec, limit=limit, session=session), spec)


# Screens a build may be told to keep, each named for the `--keep-*` flag that keeps it.
KEEPABLE = frozenset({"eponyms", "discoveries", "number_only", "collisions", "vacuous"})


@dataclass(frozen=True)
class BuildScreen:
    """What one construction screen removed from a pool, with a sentence saying so."""

    name: str
    removed: int
    kept: int
    note: str


@dataclass
class PoolBuild:
    """A built pool together with what every construction screen removed from it."""

    spec: ChainSpec
    items: list[MultiHopItem]
    n_rows: int
    n_heads: int
    n_gold: int
    screens: list[BuildScreen] = field(default_factory=list)

    @property
    def lines(self) -> list[str]:
        """The whole build as the CLI prints it, one sentence per stage."""
        return [f"{self.n_rows} chain rows over {self.n_heads} heads -> {self.n_gold} items "
                "with unambiguous gold at every hop", *(s.note for s in self.screens)]

    @property
    def alias_coverage(self) -> tuple[int, int]:
        """How many of the pool's measurable entities carry at least one Wikidata alias."""
        measurable = [e for it in self.items for e in it.entity_nodes()]
        return sum(bool(e.aliases) for e in measurable), len(measurable)


def _share(part: int, whole: int) -> str:
    """A screen's cost as a percentage of what it was handed, guarded against an empty pool."""
    return f"{100 * part / max(whole, 1):.1f}%"


def _eg(examples: Iterable[str]) -> str:
    """A few of the chains a screen removed, or nothing at all when it removed none."""
    shown = "; ".join(examples)
    return f", e.g. {shown}" if shown else ""


def build_pool(
    spec: ChainSpec,
    *,
    limit: int | None = None,
    session: requests.Session | None = None,
    keep: Iterable[str] = (),
    staged: bool | None = None,
) -> PoolBuild:
    """Enumerate a spec's chains and run every construction screen, which is the whole build bar
    writing the file.
    """
    keeping = frozenset(keep)
    if unknown := sorted(keeping - KEEPABLE):
        raise ValueError(f"{spec.key}: unknown screen(s) to keep {unknown}")
    rows = fetch_rows(spec, limit=limit, session=session, staged=staged)
    heads = {qid_from_uri(value_of(r, "n0") or "") for r in rows}
    items = items_from_rows(rows, spec)
    build = PoolBuild(spec=spec, items=items, n_rows=len(rows), n_heads=len(heads),
                      n_gold=len(items))
    items, ambiguous = drop_true_ambiguous(items, true_ambiguous_hops(spec, items, session=session))
    build.screens.append(BuildScreen(
        "true_ambiguous_gold", len(ambiguous), len(items),
        f"dropped {len(ambiguous)} chains through a truly multi-valued hop "
        f"({_share(len(ambiguous), len(items) + len(ambiguous))})"
        + _eg(i.question for i in ambiguous[:2])))
    if spec.head_numbered:
        untouched, stripped, bare = partition_numbered_eponyms(items, spec)
        build.screens.append(BuildScreen(
            "numbered_eponyms", 0, len(items),
            f"stripped an eponymous name token from {len(stripped)} numbered heads"
            + _eg(i.head.name for i in stripped[:3])))
        keep_bare = "number_only" in keeping
        dropped = 0 if keep_bare else len(bare)
        build.screens.append(BuildScreen(
            "number_only", dropped, len(items) - dropped,
            f"{'kept' if keep_bare else 'dropped'} {len(bare)} heads whose whole name was "
            f"eponymous ({_share(len(bare), len(items))})"))
        surviving = {i.item_id: i for i in
                     (*untouched, *stripped, *(bare if keep_bare else ()))}
        items = [surviving[i.item_id] for i in items if i.item_id in surviving]
    if spec.head_type_exclude and "discoveries" not in keeping:
        items, discovered = partition_discovered_heads(items, spec)
        build.screens.append(BuildScreen(
            "discoveries", len(discovered), len(items),
            f"dropped {len(discovered)} discovered heads "
            f"({_share(len(discovered), len(items) + len(discovered))})"
            + _eg(i.nodes[0].name for i in discovered[:3])))
    if "vacuous" not in keeping:
        items, vacuous = partition_vacuous_hops(items)
        build.screens.append(BuildScreen(
            "vacuous", len(vacuous), len(items),
            f"dropped {len(vacuous)} chains with an identity hop "
            f"({_share(len(vacuous), len(items) + len(vacuous))})"
            + _eg(f"{i.nodes[0].name} -> {i.answer.name}" for i in vacuous[:3])))
    if "eponyms" not in keeping:
        items, leaked = partition_name_leakage(items)
        build.screens.append(BuildScreen(
            "eponyms", len(leaked), len(items),
            f"dropped {len(leaked)} eponymous chains "
            f"({_share(len(leaked), len(items) + len(leaked))})"
            + _eg(f"{i.nodes[0].name} -> {i.nodes[1].name}" for i in leaked[:3])))
    if "collisions" not in keeping:
        items, colliding = partition_surface_collisions(items)
        build.screens.append(BuildScreen(
            "collisions", len(colliding), len(items),
            f"dropped {len(colliding)} chains whose question has another gold "
            f"({_share(len(colliding), len(items) + len(colliding))})"
            + _eg(i.question for i in colliding[:2])))
    build.items = items
    return build


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", choices=list(CHAIN_SPECS),
                    default="building_architect_school_year")
    ap.add_argument(
        "--limit", type=int, default=None,
        help="SMOKE TESTS ONLY: a bare LIMIT samples the head of the Zipf curve, because "
             "Wikidata assigns QIDs in fame order",
    )
    ap.add_argument("--out", type=Path, default=None, help="override the output jsonl path")
    ap.add_argument("--keep-eponyms", action="store_true",
                    help="keep chains whose head is named after the bridge, which give hop A away")
    ap.add_argument("--keep-discoveries", action="store_true",
                    help="keep heads that are natural kinds, e.g. the asteroids P61 drags in")
    ap.add_argument("--keep-number-only", action="store_true",
                    help="keep numbered heads whose WHOLE name was eponymous, as a bare number")
    ap.add_argument("--keep-collisions", action="store_true",
                    help="keep chains sharing a question with a different gold, e.g. film remakes")
    ap.add_argument("--keep-vacuous", action="store_true",
                    help="keep chains with an identity hop, e.g. a birthplace that IS the capital")
    args = ap.parse_args()

    spec = CHAIN_SPECS[args.spec]
    out = args.out or items_path(spec.key, create=True)
    print(f"[{spec.key}] querying QLever ({' -> '.join(spec.relations)})…")
    build = build_pool(spec, limit=args.limit,
                       keep={name for name in KEEPABLE if getattr(args, f"keep_{name}")})
    for line in build.lines:
        print(f"[{spec.key}] {line}")
    dump_multihop_items(build.items, out)

    with_alias, measurable = build.alias_coverage
    print(f"[{spec.key}] wrote {len(build.items)} items -> {out}")
    print(
        f"[{spec.key}] alias coverage: {with_alias}/{measurable} entities "
        f"({100 * with_alias / max(measurable, 1):.1f}% have >=1 Wikidata alias)"
    )
    for it in build.items[:5]:
        print(f"  {it.item_id}: {it.question} -> {it.answer.name}")


if __name__ == "__main__":
    main()
