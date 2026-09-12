"""Templated N-hop dataset construction, generalizing the 2-hop `ChainSchema` to a chain of
relations whose terminal hop may yield a literal rather than an entity.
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
from comptail.data.split import dump_multihop_items
from comptail.data.templated import (
    _ENWIKI,
    _PREFIXES,
    _alias_map_qlever,
    _aliases_from_altlabel,
    _is_bare_qid,
    _qid_from_uri,
    _val,
    run_sparql,
)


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
        self, *, titles: bool = True, sitelinks: bool = True, labels: bool = False
    ) -> list[str]:
        """The graph pattern defining this chain, shared by the enumeration and the screener so
        both count the same thing.
        """
        lines = []
        if self.head_type_include:
            good = " ".join(f"wd:{qid}" for qid in self.head_type_include)
            lines += [f"  VALUES ?headKind {{ {good} }}", "  ?n0 wdt:P31/wdt:P279* ?headKind ."]
        sitelink_set = set(self.sitelink_indices) if sitelinks else set()

        def node_lines(i: int) -> list[str]:
            out = []
            if i in sitelink_set:
                out.append(f"  ?n{i}Article schema:about ?n{i} ; schema:isPartOf <{_ENWIKI}>"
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
        return _PREFIXES + f"\nSELECT DISTINCT {sel}\nWHERE {{\n{body}\n}}{tail}\n"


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

# HB: P61 means "discoverer OR inventor", so the head type screen is what makes this an inventions
# chain — see "Conventions & gotchas" before using it.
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

# HE: the same skeleton on P84, whose heads are a genuinely deeper tail than the 2-hop pool.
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

# HB's other half: the asteroids the invention chain screens OUT, taken on their own terms as a
# numbered pool whose eponymous names are stripped rather than dropped.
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

# The best-surviving depth-3 metapath mined for head class Q1076486 (sports venue) in the 2026-08-21
# HOPS=8 walk (job 18084): near single-valued (measured fanout 1.23) with 312/503 sampled heads
# resolving. The class's deeper (5-7 hop) survivors all round-trip through a shares-border-with or
# basin-country detour back onto a node already on the chain, so this 3-hop prefix is the deepest
# genuinely non-repeating path the walk found for this class — see the 8-hop discovery notes.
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

# The one Q1076486 (sports venue) metapath the 2026-08-21 HOPS=8 walk carried to depth 7 (job
# 18084). CAVEAT carried over from the walk read, not fixed here: `applies to jurisdiction` on a
# country's flag round-trips onto the same country `shares border with` already reached two hops
# earlier, so `jurisdiction` (node 4) is very often QID-identical to `neighbor` (node 2) — a
# non-adjacent repeat `has_vacuous_hop` does not catch, since it only screens a hop landing on its
# OWN source. The chain is 7 real edges, but hops 3-4 frequently contribute no new entity. See
# [[comptail-8hop-discovery-in-flight]].
LYRICIST_BIRTHDATE_SPEC = ChainSpec(
    relations=("P17", "P47", "P163", "P1001", "P85", "P676", "P569"),
    node_names=(
        "venue", "country", "neighbor", "flag", "jurisdiction", "anthem", "lyricist", "birthdate",
    ),
    question_tmpl=(
        "What is the date of birth of the lyricist of the anthem of the jurisdiction of the flag "
        "of the country bordering the country that {venue} is located in?"
    ),
    sub_q_tmpls=(
        "What country is {venue} located in?",
        "What country borders {country}?",
        "What is {neighbor}'s flag?",
        "What jurisdiction does {flag} apply to?",
        "What is {jurisdiction}'s anthem?",
        "Who wrote the lyrics to {anthem}?",
        "What is {lyricist}'s date of birth?",
    ),
    prefix_q_tmpls=(
        "What country borders the country that {venue} is located in?",
        "What is the flag of the country bordering the country that {venue} is located in?",
        "What jurisdiction does the flag of the country bordering the country that {venue} is "
        "located in apply to?",
        "What is the anthem of the jurisdiction of the flag of the country bordering the country "
        "that {venue} is located in?",
        "Who wrote the lyrics to the anthem of the jurisdiction of the flag of the country "
        "bordering the country that {venue} is located in?",
    ),
    reasoning_type="7hop_template",
    terminal_literal=True,
    head_type_include=("Q1076486",),
)

# The five depth-8 metapaths that survived MEASUREMENT, not the walk's own sample: of the 71
# candidates with a bottleneck node above 10,000 distinct objects, these are the only ones failing
# a single screen gate. Measured against QLever 2026-08-23, 0 endpoint errors — see "Candidate
# discovery". Each fails ONLY `colliding_head_frac` (0.131-0.181), which is shipped precedent:
# `film_director_birthplace` sits at 0.176. Their bridge concentration is 0.0038-0.0167 against a
# 0.15 gate, i.e. 10-40x better than required, which is what makes them worth building for H2 —
# a pool whose top-5 bridges carry most of its items cannot measure a bridge effect at all.
# Selection rule that found them, and the one to reuse: rank a deep chain by its BOTTLENECK node
# (the smallest `n_objects` on the chain), never by projected heads, and never screen it with a
# `head_type_include` — on nine sitelink joins the P31/P279* closure times out at 1832s, and where
# it did complete it made the pool WORSE (top1 0.130 -> 0.254, bridge 0.818 -> 0.962).

# pool 50,750 / 161 answers / top1 0.086 / entropy 5.48 / bridge 0.0167 — the largest usable depth-8
# pool measured, on the same P57>P19 prefix `film_director_birthplace` already costs.
FILM_POSITION_JURISDICTION_SPEC = ChainSpec(
    # director -> born -> capital of -> in -> head of gov -> position -> part of -> jurisdiction
    relations=("P57", "P19", "P1376", "P131", "P6", "P39", "P361", "P1001"),
    node_names=(
        "film", "director", "birthplace", "state", "region", "premier", "position", "body",
        "jurisdiction",
    ),
    question_tmpl=(
        "What jurisdiction does the body containing the position held by the head of government "
        "of the administrative region containing the state that the birthplace of the director of "
        "{film} is the capital of apply to?"
    ),
    sub_q_tmpls=(
        "Who directed {film}?",
        "Where was {director} born?",
        "What is {birthplace} the capital of?",
        "What administrative region is {state} located in?",
        "Who is the head of government of {region}?",
        "What position does {premier} hold?",
        "What is {position} part of?",
        "What jurisdiction does {body} apply to?",
    ),
    prefix_q_tmpls=(
        "Where was the director of {film} born?",
        "What is the birthplace of the director of {film} the capital of?",
        "What administrative region contains the state that the birthplace of the director of "
        "{film} is the capital of?",
        "Who is the head of government of the administrative region containing the state that the "
        "birthplace of the director of {film} is the capital of?",
        "What position is held by the head of government of the administrative region containing "
        "the state that the birthplace of the director of {film} is the capital of?",
        "What body contains the position held by the head of government of the administrative "
        "region containing the state that the birthplace of the director of {film} is the capital "
        "of?",
    ),
    reasoning_type="8hop_template",
)

# The four `P13602` music chains, whose heads are singles (52,899 enwiki articles) and whose bridge
# concentration is the best of any depth-8 chain measured (0.0042-0.0066). `P155`/`P156` open two of
# them on the ladder relations `relgraph.LADDER_PIDS` whitelists, which is what keeps a
# single -> album hop from being the shortcut it would otherwise be: the single and its album share
# a performer, so entering through the NEIGHBOURING single makes hop 2 carry real information.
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

# The one literal-terminal chain of the five: pool 5,142 / 174 answers / top1 0.084, the lowest
# guessing floor measured at this depth.
SINGLE_SUCCESSOR_YEAR_SPEC = ChainSpec(
    # followed by -> from album -> performer -> label -> founder -> born -> capital of -> inception
    relations=("P156", "P13602", "P175", "P264", "P112", "P19", "P1376", "P571"),
    node_names=(
        "single", "successor", "album", "performer", "label", "founder", "birthplace", "state",
        "year",
    ),
    question_tmpl=(
        "In what year was the state founded that the birthplace of the founder of the record label "
        "of the performer of the album that the single following {single} is taken from is the "
        "capital of?"
    ),
    sub_q_tmpls=(
        "What single comes immediately after {single}?",
        "What album or EP is the single {successor} taken from?",
        "Who performs {album}?",
        "What record label is {performer} signed to?",
        "Who founded {label}?",
        "Where was {founder} born?",
        "What is {birthplace} the capital of?",
        "In what year was {state} founded?",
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
        "What state is the birthplace the capital of, of the founder of the record label of the "
        "performer of the album that the single following {single} is taken from?",
    ),
    reasoning_type="8hop_template",
    terminal_literal=True,
)



# 20 non-familial 8/10/11-hop specs added 2026-09-06 from metapath-mined candidates, screened by
# pv_geomean head/tail split (candidate_tail_results_deep.jsonl): dynamic_range >= 100x and
# n_items >= 500, i.e. genuinely Zipfian pools, not the shallow/concentrated hub rejects. The
# handful whose question chains an office-yielding hop into another (P1308/P1906/P1313) keep the
# doubled "office of the office of" wording verbatim, matching the phrasing already rendered
# into their built items.jsonl -- see CLAUDE.md's PHRASINGS note for the general fix.
ENTITY_WATERCOURSE_COUNTRY_ARMS_JURISDICTION_STATE_CITIZENSHIP_GOVERNMENT_HOLDER_SPEC = ChainSpec(
    relations=(
        'P403',
        'P17',
        'P237',
        'P1001',
        'P35',
        'P27',
        'P1313',
        'P1308',
    ),
    node_names=(
        'entity',
        'watercourse',
        'country',
        'arms',
        'jurisdiction',
        'state',
        'citizenship',
        'government',
        'holder',
    ),
    question_tmpl='Who holds the office of the office of the head of government of the country of '
                  'citizenship of the head of state of the jurisdiction that the coat of arms of '
                  'the country that the mouth of {entity} is in applies to?',
    sub_q_tmpls=(
        'What body of water does {entity} flow into?',
        'What country is {watercourse} in?',
        'What is the coat of arms of {country}?',
        'What jurisdiction does {arms} apply to?',
        'Who is the head of state of {jurisdiction}?',
        'What is the country of citizenship of {state}?',
        'What office does the head of government of {citizenship} hold?',
        'Who holds the office of {government}?',
    ),
    prefix_q_tmpls=(
        'What country is the mouth of {entity} in?',
        'What is the coat of arms of the country that the mouth of {entity} is in?',
        'What jurisdiction does the coat of arms of the country that the mouth of {entity} is in '
        'apply to?',
        'Who is the head of state of the jurisdiction that the coat of arms of the country that '
        'the mouth of {entity} is in applies to?',
        'What is the country of citizenship of the head of state of the jurisdiction that the '
        'coat of arms of the country that the mouth of {entity} is in applies to?',
        'What office does the head of government of the country of citizenship of the head of '
        'state of the jurisdiction that the coat of arms of the country that the mouth of '
        '{entity} is in applies to hold?',
    ),
    reasoning_type='8hop_template',
    head_type_include=('Q355304',),
    sitelink_nodes=(0, 8),
)

COMPOSITION_PERFORMER_LABEL_FOUNDER_BIRTH_ENTITY_CAPITAL_ENTITY2_ENTITY22_SPEC = ChainSpec(
    relations=(
        'P175',
        'P264',
        'P112',
        'P19',
        'P131',
        'P36',
        'P131',
        'P131',
    ),
    node_names=(
        'composition',
        'performer',
        'label',
        'founder',
        'birth',
        'entity',
        'capital',
        'entity2',
        'entity22',
    ),
    question_tmpl='What administrative area is the area containing the capital of the area '
                  'containing the birthplace of the founder of the label of the performer of '
                  '{composition} located in?',
    sub_q_tmpls=(
        'Who performed {composition}?',
        'What record label released {performer}?',
        'Who founded {label}?',
        'Where was {founder} born?',
        'What administrative area is {birth} located in?',
        'What is the capital of {entity}?',
        'What administrative area is {capital} located in?',
        'What administrative area is {entity2} located in?',
    ),
    prefix_q_tmpls=(
        'What record label released the performer of {composition}?',
        'Who founded the label of the performer of {composition}?',
        'Where was the founder of the label of the performer of {composition} born?',
        'What administrative area is the birthplace of the founder of the label of the performer '
        'of {composition} located in?',
        'What is the capital of the area containing the birthplace of the founder of the label of '
        'the performer of {composition}?',
        'What administrative area is the capital of the area containing the birthplace of the '
        'founder of the label of the performer of {composition} located in?',
    ),
    reasoning_type='8hop_template',
    head_type_include=('Q105543609',),
    sitelink_nodes=(0, 8),
)

DOCUMENT_COUNTRY_FLAG_JURISDICTION_STATE_CITIZENSHIP_STATE2_HOLDER_BIRTH_ENTITY_ENTITY2_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P17',
        'P163',
        'P1001',
        'P35',
        'P27',
        'P1906',
        'P1308',
        'P19',
        'P131',
        'P131',
    ),
    node_names=(
        'document',
        'country',
        'flag',
        'jurisdiction',
        'state',
        'citizenship',
        'state2',
        'holder',
        'birth',
        'entity',
        'entity2',
    ),
    question_tmpl='What administrative area is the area containing the birthplace of the holder '
                  'of the office of the office of the head of state of the country of citizenship '
                  'of the head of state of the jurisdiction that the flag of the country that '
                  '{document} is in applies to located in?',
    sub_q_tmpls=(
        'What country is {document} in?',
        'What is the flag of {country}?',
        'What jurisdiction does {flag} apply to?',
        'Who is the head of state of {jurisdiction}?',
        'What is the country of citizenship of {state}?',
        'What office does the head of state of {citizenship} hold?',
        'Who holds the office of {state2}?',
        'Where was {holder} born?',
        'What administrative area is {birth} located in?',
        'What administrative area is {entity} located in?',
    ),
    prefix_q_tmpls=(
        'What is the flag of the country that {document} is in?',
        'What jurisdiction does the flag of the country that {document} is in apply to?',
        'Who is the head of state of the jurisdiction that the flag of the country that '
        '{document} is in applies to?',
        'What is the country of citizenship of the head of state of the jurisdiction that the '
        'flag of the country that {document} is in applies to?',
        'What office does the head of state of the country of citizenship of the head of state of '
        'the jurisdiction that the flag of the country that {document} is in applies to hold?',
        'Who holds the office of the office of the head of state of the country of citizenship of '
        'the head of state of the jurisdiction that the flag of the country that {document} is in '
        'applies to?',
        'Where was the holder of the office of the office of the head of state of the country of '
        'citizenship of the head of state of the jurisdiction that the flag of the country that '
        '{document} is in applies to born?',
        'What administrative area is the birthplace of the holder of the office of the office of '
        'the head of state of the country of citizenship of the head of state of the jurisdiction '
        'that the flag of the country that {document} is in applies to located in?',
    ),
    reasoning_type='10hop_template',
    head_type_include=('Q49848',),
    sitelink_nodes=(0, 10),
)

MOUNTAIN_RANGE_ENTITY_CAPITAL_ENTITY2_ENTITY22_BODY_JURISDICTION_GOVERNMENT_SPEC = ChainSpec(
    relations=(
        'P4552',
        'P131',
        'P36',
        'P131',
        'P131',
        'P194',
        'P1001',
        'P6',
    ),
    node_names=(
        'mountain',
        'range',
        'entity',
        'capital',
        'entity2',
        'entity22',
        'body',
        'jurisdiction',
        'government',
    ),
    question_tmpl='Who is the head of government of the jurisdiction that the legislative body of '
                  'the area containing the area containing the capital of the area containing the '
                  'mountain range of {mountain} applies to?',
    sub_q_tmpls=(
        'What is the mountain range of {mountain}?',
        'What administrative area is {range} located in?',
        'What is the capital of {entity}?',
        'What administrative area is {capital} located in?',
        'What administrative area is {entity2} located in?',
        'What is the legislative body of {entity22}?',
        'What jurisdiction does {body} apply to?',
        'Who is the head of government of {jurisdiction}?',
    ),
    prefix_q_tmpls=(
        'What administrative area is the mountain range of {mountain} located in?',
        'What is the capital of the area containing the mountain range of {mountain}?',
        'What administrative area is the capital of the area containing the mountain range of '
        '{mountain} located in?',
        'What administrative area is the area containing the capital of the area containing the '
        'mountain range of {mountain} located in?',
        'What is the legislative body of the area containing the area containing the capital of '
        'the area containing the mountain range of {mountain}?',
        'What jurisdiction does the legislative body of the area containing the area containing '
        'the capital of the area containing the mountain range of {mountain} apply to?',
    ),
    reasoning_type='8hop_template',
    head_type_include=('Q8502',),
    sitelink_nodes=(0, 8),
)

DOCUMENT_COUNTRY_FLAG_JURISDICTION_STATE_CITIZENSHIP_STATE2_HOLDER_BIRTH_ENTITY_ENTITY2_GOVERNMENT_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P17',
        'P163',
        'P1001',
        'P35',
        'P27',
        'P1906',
        'P1308',
        'P19',
        'P131',
        'P131',
        'P6',
    ),
    node_names=(
        'document',
        'country',
        'flag',
        'jurisdiction',
        'state',
        'citizenship',
        'state2',
        'holder',
        'birth',
        'entity',
        'entity2',
        'government',
    ),
    question_tmpl='Who is the head of government of the area containing the area containing the '
                  'birthplace of the holder of the office of the office of the head of state of '
                  'the country of citizenship of the head of state of the jurisdiction that the '
                  'flag of the country that {document} is in applies to?',
    sub_q_tmpls=(
        'What country is {document} in?',
        'What is the flag of {country}?',
        'What jurisdiction does {flag} apply to?',
        'Who is the head of state of {jurisdiction}?',
        'What is the country of citizenship of {state}?',
        'What office does the head of state of {citizenship} hold?',
        'Who holds the office of {state2}?',
        'Where was {holder} born?',
        'What administrative area is {birth} located in?',
        'What administrative area is {entity} located in?',
        'Who is the head of government of {entity2}?',
    ),
    prefix_q_tmpls=(
        'What is the flag of the country that {document} is in?',
        'What jurisdiction does the flag of the country that {document} is in apply to?',
        'Who is the head of state of the jurisdiction that the flag of the country that '
        '{document} is in applies to?',
        'What is the country of citizenship of the head of state of the jurisdiction that the '
        'flag of the country that {document} is in applies to?',
        'What office does the head of state of the country of citizenship of the head of state of '
        'the jurisdiction that the flag of the country that {document} is in applies to hold?',
        'Who holds the office of the office of the head of state of the country of citizenship of '
        'the head of state of the jurisdiction that the flag of the country that {document} is in '
        'applies to?',
        'Where was the holder of the office of the office of the head of state of the country of '
        'citizenship of the head of state of the jurisdiction that the flag of the country that '
        '{document} is in applies to born?',
        'What administrative area is the birthplace of the holder of the office of the office of '
        'the head of state of the country of citizenship of the head of state of the jurisdiction '
        'that the flag of the country that {document} is in applies to located in?',
        'What administrative area is the area containing the birthplace of the holder of the '
        'office of the office of the head of state of the country of citizenship of the head of '
        'state of the jurisdiction that the flag of the country that {document} is in applies to '
        'located in?',
    ),
    reasoning_type='11hop_template',
    head_type_include=('Q49848',),
    sitelink_nodes=(0, 11),
)

SCHOOL_ENTITY_BODY_COUNTRY_FLAG_JURISDICTION_GOVERNMENT_CITIZENSHIP_STATE_SPEC = ChainSpec(
    relations=(
        'P131',
        'P190',
        'P17',
        'P163',
        'P1001',
        'P6',
        'P27',
        'P35',
    ),
    node_names=(
        'school',
        'entity',
        'body',
        'country',
        'flag',
        'jurisdiction',
        'government',
        'citizenship',
        'state',
    ),
    question_tmpl='Who is the head of state of the country of citizenship of the head of '
                  'government of the jurisdiction that the flag of the country that the twin town '
                  'of the area containing {school} is in applies to?',
    sub_q_tmpls=(
        'What administrative area is {school} located in?',
        'What town is twinned with {entity}?',
        'What country is {body} in?',
        'What is the flag of {country}?',
        'What jurisdiction does {flag} apply to?',
        'Who is the head of government of {jurisdiction}?',
        'What is the country of citizenship of {government}?',
        'Who is the head of state of {citizenship}?',
    ),
    prefix_q_tmpls=(
        'What town is twinned with the area containing {school}?',
        'What country is the twin town of the area containing {school} in?',
        'What is the flag of the country that the twin town of the area containing {school} is in?',
        'What jurisdiction does the flag of the country that the twin town of the area containing '
        '{school} is in apply to?',
        'Who is the head of government of the jurisdiction that the flag of the country that the '
        'twin town of the area containing {school} is in applies to?',
        'What is the country of citizenship of the head of government of the jurisdiction that '
        'the flag of the country that the twin town of the area containing {school} is in applies '
        'to?',
    ),
    reasoning_type='8hop_template',
    head_type_include=('Q1080794',),
    sitelink_nodes=(0, 8),
)

COLLECTION_COUNTRY_GOVERNMENT_HOLDER_PARTY_CHAIRPERSON_BIRTH_ENTITY_CAPITAL_ENTITY2_ENTITY22_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P17',
        'P1313',
        'P1308',
        'P102',
        'P488',
        'P19',
        'P131',
        'P36',
        'P131',
        'P131',
    ),
    node_names=(
        'collection',
        'country',
        'government',
        'holder',
        'party',
        'chairperson',
        'birth',
        'entity',
        'capital',
        'entity2',
        'entity22',
    ),
    question_tmpl='What administrative area is the area containing the capital of the area '
                  'containing the birthplace of the chairperson of the political party of the '
                  'holder of the office of the office of the head of government of the country '
                  'that {collection} is in located in?',
    sub_q_tmpls=(
        'What country is {collection} in?',
        'What office does the head of government of {country} hold?',
        'Who holds the office of {government}?',
        'What political party does {holder} belong to?',
        'Who is the chairperson of {party}?',
        'Where was {chairperson} born?',
        'What administrative area is {birth} located in?',
        'What is the capital of {entity}?',
        'What administrative area is {capital} located in?',
        'What administrative area is {entity2} located in?',
    ),
    prefix_q_tmpls=(
        'What office does the head of government of the country that {collection} is in hold?',
        'Who holds the office of the office of the head of government of the country that '
        '{collection} is in?',
        'What political party does the holder of the office of the office of the head of '
        'government of the country that {collection} is in belong to?',
        'Who is the chairperson of the political party of the holder of the office of the office '
        'of the head of government of the country that {collection} is in?',
        'Where was the chairperson of the political party of the holder of the office of the '
        'office of the head of government of the country that {collection} is in born?',
        'What administrative area is the birthplace of the chairperson of the political party of '
        'the holder of the office of the office of the head of government of the country that '
        '{collection} is in located in?',
        'What is the capital of the area containing the birthplace of the chairperson of the '
        'political party of the holder of the office of the office of the head of government of '
        'the country that {collection} is in?',
        'What administrative area is the capital of the area containing the birthplace of the '
        'chairperson of the political party of the holder of the office of the office of the head '
        'of government of the country that {collection} is in located in?',
    ),
    reasoning_type='10hop_template',
    head_type_include=('Q2668072',),
    sitelink_nodes=(0, 10),
)

ENTITY_WATER_COUNTRY_FLAG_JURISDICTION_ANTHEM_LYRICIST_BIRTH_ENTITY2_CAPITAL_ENTITY22_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P206',
        'P17',
        'P163',
        'P1001',
        'P85',
        'P676',
        'P19',
        'P131',
        'P36',
        'P131',
    ),
    node_names=(
        'entity',
        'water',
        'country',
        'flag',
        'jurisdiction',
        'anthem',
        'lyricist',
        'birth',
        'entity2',
        'capital',
        'entity22',
    ),
    question_tmpl='What administrative area is the capital of the area containing the birthplace '
                  'of the lyricist of the anthem of the jurisdiction that the flag of the country '
                  'that the body of water that {entity} is on is in applies to located in?',
    sub_q_tmpls=(
        'What body of water is {entity} located on?',
        'What country is {water} in?',
        'What is the flag of {country}?',
        'What jurisdiction does {flag} apply to?',
        'What is the anthem of {jurisdiction}?',
        'Who wrote the lyrics for {anthem}?',
        'Where was {lyricist} born?',
        'What administrative area is {birth} located in?',
        'What is the capital of {entity2}?',
        'What administrative area is {capital} located in?',
    ),
    prefix_q_tmpls=(
        'What country is the body of water that {entity} is on in?',
        'What is the flag of the country that the body of water that {entity} is on is in?',
        'What jurisdiction does the flag of the country that the body of water that {entity} is '
        'on is in apply to?',
        'What is the anthem of the jurisdiction that the flag of the country that the body of '
        'water that {entity} is on is in applies to?',
        'Who wrote the lyrics for the anthem of the jurisdiction that the flag of the country '
        'that the body of water that {entity} is on is in applies to?',
        'Where was the lyricist of the anthem of the jurisdiction that the flag of the country '
        'that the body of water that {entity} is on is in applies to born?',
        'What administrative area is the birthplace of the lyricist of the anthem of the '
        'jurisdiction that the flag of the country that the body of water that {entity} is on is '
        'in applies to located in?',
        'What is the capital of the area containing the birthplace of the lyricist of the anthem '
        'of the jurisdiction that the flag of the country that the body of water that {entity} is '
        'on is in applies to?',
    ),
    reasoning_type='10hop_template',
    head_type_include=('Q23442',),
    sitelink_nodes=(0, 10),
)

ENTITY_WATER_COUNTRY_GOVERNMENT_JURISDICTION_GOVERNMENT2_CITIZENSHIP_STATE_HOLDER_BIRTH_ENTITY2_ENTITY22_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P206',
        'P17',
        'P1313',
        'P1001',
        'P6',
        'P27',
        'P1906',
        'P1308',
        'P19',
        'P131',
        'P131',
    ),
    node_names=(
        'entity',
        'water',
        'country',
        'government',
        'jurisdiction',
        'government2',
        'citizenship',
        'state',
        'holder',
        'birth',
        'entity2',
        'entity22',
    ),
    question_tmpl='What administrative area is the area containing the birthplace of the holder '
                  'of the office of the office of the head of state of the country of citizenship '
                  'of the head of government of the jurisdiction that the office of the head of '
                  'government of the country that the body of water that {entity} is on is in '
                  'applies to located in?',
    sub_q_tmpls=(
        'What body of water is {entity} located on?',
        'What country is {water} in?',
        'What office does the head of government of {country} hold?',
        'What jurisdiction does {government} apply to?',
        'Who is the head of government of {jurisdiction}?',
        'What is the country of citizenship of {government2}?',
        'What office does the head of state of {citizenship} hold?',
        'Who holds the office of {state}?',
        'Where was {holder} born?',
        'What administrative area is {birth} located in?',
        'What administrative area is {entity2} located in?',
    ),
    prefix_q_tmpls=(
        'What country is the body of water that {entity} is on in?',
        'What office does the head of government of the country that the body of water that '
        '{entity} is on is in hold?',
        'What jurisdiction does the office of the head of government of the country that the body '
        'of water that {entity} is on is in apply to?',
        'Who is the head of government of the jurisdiction that the office of the head of '
        'government of the country that the body of water that {entity} is on is in applies to?',
        'What is the country of citizenship of the head of government of the jurisdiction that '
        'the office of the head of government of the country that the body of water that {entity} '
        'is on is in applies to?',
        'What office does the head of state of the country of citizenship of the head of '
        'government of the jurisdiction that the office of the head of government of the country '
        'that the body of water that {entity} is on is in applies to hold?',
        'Who holds the office of the office of the head of state of the country of citizenship of '
        'the head of government of the jurisdiction that the office of the head of government of '
        'the country that the body of water that {entity} is on is in applies to?',
        'Where was the holder of the office of the office of the head of state of the country of '
        'citizenship of the head of government of the jurisdiction that the office of the head of '
        'government of the country that the body of water that {entity} is on is in applies to '
        'born?',
        'What administrative area is the birthplace of the holder of the office of the office of '
        'the head of state of the country of citizenship of the head of government of the '
        'jurisdiction that the office of the head of government of the country that the body of '
        'water that {entity} is on is in applies to located in?',
    ),
    reasoning_type='11hop_template',
    head_type_include=('Q23442',),
    sitelink_nodes=(0, 11),
)

FILM_DIRECTOR_BIRTH_ENTITY_ENTITY2_CAPITAL_WATER_COUNTRY_FLAG_JURISDICTION_DOMAIN_SPEC = ChainSpec(
    relations=(
        'P57',
        'P19',
        'P131',
        'P131',
        'P36',
        'P206',
        'P17',
        'P163',
        'P1001',
        'P78',
    ),
    node_names=(
        'film',
        'director',
        'birth',
        'entity',
        'entity2',
        'capital',
        'water',
        'country',
        'flag',
        'jurisdiction',
        'domain',
    ),
    question_tmpl='What is the top-level Internet domain of the jurisdiction that the flag of the '
                  'country that the body of water that the capital of the area containing the '
                  'area containing the birthplace of the director of {film} is on is in applies '
                  'to?',
    sub_q_tmpls=(
        'Who directed {film}?',
        'Where was {director} born?',
        'What administrative area is {birth} located in?',
        'What administrative area is {entity} located in?',
        'What is the capital of {entity2}?',
        'What body of water is {capital} located on?',
        'What country is {water} in?',
        'What is the flag of {country}?',
        'What jurisdiction does {flag} apply to?',
        'What is the top-level Internet domain of {jurisdiction}?',
    ),
    prefix_q_tmpls=(
        'Where was the director of {film} born?',
        'What administrative area is the birthplace of the director of {film} located in?',
        'What administrative area is the area containing the birthplace of the director of {film} '
        'located in?',
        'What is the capital of the area containing the area containing the birthplace of the '
        'director of {film}?',
        'What body of water is the capital of the area containing the area containing the '
        'birthplace of the director of {film} located on?',
        'What country is the body of water that the capital of the area containing the area '
        'containing the birthplace of the director of {film} is on in?',
        'What is the flag of the country that the body of water that the capital of the area '
        'containing the area containing the birthplace of the director of {film} is on is in?',
        'What jurisdiction does the flag of the country that the body of water that the capital '
        'of the area containing the area containing the birthplace of the director of {film} is '
        'on is in apply to?',
    ),
    reasoning_type='10hop_template',
    head_type_include=('Q11424',),
    sitelink_nodes=(0, 10),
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

WORK_ORIGIN_BORDER_CAPITAL_COUNTRY_FLAG_JURISDICTION_GOVERNMENT_PARTY_SPEC = ChainSpec(
    relations=(
        'P495',
        'P47',
        'P36',
        'P17',
        'P163',
        'P1001',
        'P6',
        'P102',
    ),
    node_names=(
        'work',
        'origin',
        'border',
        'capital',
        'country',
        'flag',
        'jurisdiction',
        'government',
        'party',
    ),
    question_tmpl='What political party does the head of government of the jurisdiction that the '
                  'flag of the country that the capital of the country bordering the country of '
                  'origin of {work} is in applies to belong to?',
    sub_q_tmpls=(
        'What country is {work} from?',
        'What country does {origin} border?',
        'What is the capital of {border}?',
        'What country is {capital} in?',
        'What is the flag of {country}?',
        'What jurisdiction does {flag} apply to?',
        'Who is the head of government of {jurisdiction}?',
        'What political party does {government} belong to?',
    ),
    prefix_q_tmpls=(
        'What country does the country of origin of {work} border?',
        'What is the capital of the country bordering the country of origin of {work}?',
        'What country is the capital of the country bordering the country of origin of {work} in?',
        'What is the flag of the country that the capital of the country bordering the country of '
        'origin of {work} is in?',
        'What jurisdiction does the flag of the country that the capital of the country bordering '
        'the country of origin of {work} is in apply to?',
        'Who is the head of government of the jurisdiction that the flag of the country that the '
        'capital of the country bordering the country of origin of {work} is in applies to?',
    ),
    reasoning_type='8hop_template',
    head_type_include=('Q47461344',),
    sitelink_nodes=(0, 8),
)

ASTEROID_DISCOVERY_ENTITY_ENTITY2_CAPITAL_WATER_COUNTRY_GOVERNMENT_JURISDICTION_STATE_CITIZENSHIP_GOVERNMENT2_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P65',
        'P131',
        'P131',
        'P36',
        'P206',
        'P17',
        'P1313',
        'P1001',
        'P35',
        'P27',
        'P6',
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
        'jurisdiction',
        'state',
        'citizenship',
        'government2',
    ),
    question_tmpl='Who is the head of government of the country of citizenship of the head of '
                  'state of the jurisdiction that the office of the head of government of the '
                  'country that the body of water that the capital of the area containing the '
                  'area containing the site where {asteroid} was discovered is on is in applies '
                  'to?',
    sub_q_tmpls=(
        'Where was {asteroid} discovered?',
        'What administrative area is {discovery} located in?',
        'What administrative area is {entity} located in?',
        'What is the capital of {entity2}?',
        'What body of water is {capital} located on?',
        'What country is {water} in?',
        'What office does the head of government of {country} hold?',
        'What jurisdiction does {government} apply to?',
        'Who is the head of state of {jurisdiction}?',
        'What is the country of citizenship of {state}?',
        'Who is the head of government of {citizenship}?',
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
        'What jurisdiction does the office of the head of government of the country that the body '
        'of water that the capital of the area containing the area containing the site where '
        '{asteroid} was discovered is on is in apply to?',
        'Who is the head of state of the jurisdiction that the office of the head of government '
        'of the country that the body of water that the capital of the area containing the area '
        'containing the site where {asteroid} was discovered is on is in applies to?',
        'What is the country of citizenship of the head of state of the jurisdiction that the '
        'office of the head of government of the country that the body of water that the capital '
        'of the area containing the area containing the site where {asteroid} was discovered is '
        'on is in applies to?',
    ),
    reasoning_type='11hop_template',
    head_type_include=('Q3863',),
    sitelink_nodes=(0, 11),
)

NAME_NAME2_BODY_COUNTRY_STATE_HELD_JURISDICTION_GOVERNMENT_HOLDER_CITIZENSHIP_DOMAIN_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P407',
        'P1018',
        'P17',
        'P35',
        'P39',
        'P1001',
        'P1313',
        'P1308',
        'P27',
        'P78',
    ),
    node_names=(
        'name',
        'name2',
        'body',
        'country',
        'state',
        'held',
        'jurisdiction',
        'government',
        'holder',
        'citizenship',
        'domain',
    ),
    question_tmpl='What is the top-level Internet domain of the country of citizenship of the '
                  'holder of the office of the office of the head of government of the '
                  'jurisdiction that the position held by the head of state of the country that '
                  'the regulatory body of the language of {name} is in applies to?',
    sub_q_tmpls=(
        'What language is {name} written in?',
        'What is the regulatory body of {name2}?',
        'What country is {body} in?',
        'Who is the head of state of {country}?',
        'What position does {state} hold?',
        'What jurisdiction does {held} apply to?',
        'What office does the head of government of {jurisdiction} hold?',
        'Who holds the office of {government}?',
        'What is the country of citizenship of {holder}?',
        'What is the top-level Internet domain of {citizenship}?',
    ),
    prefix_q_tmpls=(
        'What is the regulatory body of the language of {name}?',
        'What country is the regulatory body of the language of {name} in?',
        'Who is the head of state of the country that the regulatory body of the language of '
        '{name} is in?',
        'What position does the head of state of the country that the regulatory body of the '
        'language of {name} is in hold?',
        'What jurisdiction does the position held by the head of state of the country that the '
        'regulatory body of the language of {name} is in apply to?',
        'What office does the head of government of the jurisdiction that the position held by '
        'the head of state of the country that the regulatory body of the language of {name} is '
        'in applies to hold?',
        'Who holds the office of the office of the head of government of the jurisdiction that '
        'the position held by the head of state of the country that the regulatory body of the '
        'language of {name} is in applies to?',
        'What is the country of citizenship of the holder of the office of the office of the head '
        'of government of the jurisdiction that the position held by the head of state of the '
        'country that the regulatory body of the language of {name} is in applies to?',
    ),
    reasoning_type='10hop_template',
    head_type_include=('Q101352',),
    sitelink_nodes=(0, 10),
)

SEASON_COUNTRY_FLAG_JURISDICTION_WIKIPROJECT_SUBJECT_REPLACES_CAPITAL_GOVERNMENT_SPEC = ChainSpec(
    relations=(
        'P17',
        'P163',
        'P1001',
        'P6104',
        'P921',
        'P1365',
        'P36',
        'P6',
    ),
    node_names=(
        'season',
        'country',
        'flag',
        'jurisdiction',
        'wikiproject',
        'subject',
        'replaces',
        'capital',
        'government',
    ),
    question_tmpl='Who is the head of government of the capital of the entity that the main '
                  'subject of the maintained by WikiProject of the jurisdiction that the flag of '
                  'the country that {season} is in applies to replaced?',
    sub_q_tmpls=(
        'What country is {season} in?',
        'What is the flag of {country}?',
        'What jurisdiction does {flag} apply to?',
        'What is the maintained by WikiProject of {jurisdiction}?',
        'What is the main subject of {wikiproject}?',
        'What did {subject} replace?',
        'What is the capital of {replaces}?',
        'Who is the head of government of {capital}?',
    ),
    prefix_q_tmpls=(
        'What is the flag of the country that {season} is in?',
        'What jurisdiction does the flag of the country that {season} is in apply to?',
        'What is the maintained by WikiProject of the jurisdiction that the flag of the country '
        'that {season} is in applies to?',
        'What is the main subject of the maintained by WikiProject of the jurisdiction that the '
        'flag of the country that {season} is in applies to?',
        'What did the main subject of the maintained by WikiProject of the jurisdiction that the '
        'flag of the country that {season} is in applies to replace?',
        'What is the capital of the entity that the main subject of the maintained by WikiProject '
        'of the jurisdiction that the flag of the country that {season} is in applies to '
        'replaced?',
    ),
    reasoning_type='8hop_template',
    head_type_include=('Q27020041',),
    sitelink_nodes=(0, 8),
)

HUMAN_CITIZENSHIP_COUNTRY_GOVERNMENT_EDUCATED_ENTITY_ENTITY2_CAPITAL_ENTITY22_SPEC = ChainSpec(
    relations=(
        'P27',
        'P17',
        'P6',
        'P69',
        'P131',
        'P131',
        'P36',
        'P131',
    ),
    node_names=(
        'human',
        'citizenship',
        'country',
        'government',
        'educated',
        'entity',
        'entity2',
        'capital',
        'entity22',
    ),
    question_tmpl='What administrative area is the capital of the area containing the area '
                  'containing the school that the head of government of the country that the '
                  'country of citizenship of {human} is in attended located in?',
    sub_q_tmpls=(
        'What is the country of citizenship of {human}?',
        'What country is {citizenship} in?',
        'Who is the head of government of {country}?',
        'Where did {government} study?',
        'What administrative area is {educated} located in?',
        'What administrative area is {entity} located in?',
        'What is the capital of {entity2}?',
        'What administrative area is {capital} located in?',
    ),
    prefix_q_tmpls=(
        'What country is the country of citizenship of {human} in?',
        'Who is the head of government of the country that the country of citizenship of {human} '
        'is in?',
        'Where did the head of government of the country that the country of citizenship of '
        '{human} is in study?',
        'What administrative area is the school that the head of government of the country that '
        'the country of citizenship of {human} is in attended located in?',
        'What administrative area is the area containing the school that the head of government '
        'of the country that the country of citizenship of {human} is in attended located in?',
        'What is the capital of the area containing the area containing the school that the head '
        'of government of the country that the country of citizenship of {human} is in attended?',
    ),
    reasoning_type='8hop_template',
    head_type_include=('Q5',),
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

ENTITY_WATERCOURSE_COUNTRY_ARMS_JURISDICTION_GOVERNMENT_CITIZENSHIP_POINT_ENTITY2_ENTITY22_CAPITAL_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P403',
        'P17',
        'P237',
        'P1001',
        'P6',
        'P27',
        'P610',
        'P131',
        'P131',
        'P36',
    ),
    node_names=(
        'entity',
        'watercourse',
        'country',
        'arms',
        'jurisdiction',
        'government',
        'citizenship',
        'point',
        'entity2',
        'entity22',
        'capital',
    ),
    question_tmpl='What is the capital of the area containing the area containing the highest '
                  'point of the country of citizenship of the head of government of the '
                  'jurisdiction that the coat of arms of the country that the mouth of {entity} '
                  'is in applies to?',
    sub_q_tmpls=(
        'What body of water does {entity} flow into?',
        'What country is {watercourse} in?',
        'What is the coat of arms of {country}?',
        'What jurisdiction does {arms} apply to?',
        'Who is the head of government of {jurisdiction}?',
        'What is the country of citizenship of {government}?',
        'What is the highest point of {citizenship}?',
        'What administrative area is {point} located in?',
        'What administrative area is {entity2} located in?',
        'What is the capital of {entity22}?',
    ),
    prefix_q_tmpls=(
        'What country is the mouth of {entity} in?',
        'What is the coat of arms of the country that the mouth of {entity} is in?',
        'What jurisdiction does the coat of arms of the country that the mouth of {entity} is in '
        'apply to?',
        'Who is the head of government of the jurisdiction that the coat of arms of the country '
        'that the mouth of {entity} is in applies to?',
        'What is the country of citizenship of the head of government of the jurisdiction that '
        'the coat of arms of the country that the mouth of {entity} is in applies to?',
        'What is the highest point of the country of citizenship of the head of government of the '
        'jurisdiction that the coat of arms of the country that the mouth of {entity} is in '
        'applies to?',
        'What administrative area is the highest point of the country of citizenship of the head '
        'of government of the jurisdiction that the coat of arms of the country that the mouth of '
        '{entity} is in applies to located in?',
        'What administrative area is the area containing the highest point of the country of '
        'citizenship of the head of government of the jurisdiction that the coat of arms of the '
        'country that the mouth of {entity} is in applies to located in?',
    ),
    reasoning_type='10hop_template',
    head_type_include=('Q355304',),
    sitelink_nodes=(0, 10),
)

BUILDING_ENTITY_ENTITY2_CAPITAL_WATER_COUNTRY_FLAG_JURISDICTION_BODY_COUNTRY2_DOMAIN_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P131',
        'P131',
        'P36',
        'P206',
        'P205',
        'P163',
        'P1001',
        'P194',
        'P17',
        'P78',
    ),
    node_names=(
        'building',
        'entity',
        'entity2',
        'capital',
        'water',
        'country',
        'flag',
        'jurisdiction',
        'body',
        'country2',
        'domain',
    ),
    question_tmpl='What is the top-level Internet domain of the country that the legislative body '
                  'of the jurisdiction that the flag of the basin country of the body of water '
                  'that the capital of the area containing the area containing {building} is on '
                  'applies to is in?',
    sub_q_tmpls=(
        'What administrative area is {building} located in?',
        'What administrative area is {entity} located in?',
        'What is the capital of {entity2}?',
        'What body of water is {capital} located on?',
        'What country is the drainage basin of {water} in?',
        'What is the flag of {country}?',
        'What jurisdiction does {flag} apply to?',
        'What is the legislative body of {jurisdiction}?',
        'What country is {body} in?',
        'What is the top-level Internet domain of {country2}?',
    ),
    prefix_q_tmpls=(
        'What administrative area is the area containing {building} located in?',
        'What is the capital of the area containing the area containing {building}?',
        'What body of water is the capital of the area containing the area containing {building} '
        'located on?',
        'What country is the drainage basin of the body of water that the capital of the area '
        'containing the area containing {building} is on in?',
        'What is the flag of the basin country of the body of water that the capital of the area '
        'containing the area containing {building} is on?',
        'What jurisdiction does the flag of the basin country of the body of water that the '
        'capital of the area containing the area containing {building} is on apply to?',
        'What is the legislative body of the jurisdiction that the flag of the basin country of '
        'the body of water that the capital of the area containing the area containing {building} '
        'is on applies to?',
        'What country is the legislative body of the jurisdiction that the flag of the basin '
        'country of the body of water that the capital of the area containing the area containing '
        '{building} is on applies to in?',
    ),
    reasoning_type='10hop_template',
    head_type_include=('Q16970',),
    sitelink_nodes=(0, 10),
)

# 14 non-familial 12-hop specs added 2026-09-06 from metapath-mined candidates, screened by
# pv_geomean head/tail split (candidate_tail_results_12hop.jsonl): dynamic_range >= 100x and
# n_items >= 500. node_names were realigned to the already-built pool's directory name where
# metapath.class_labels() had drifted since build time (job 18564 was still writing to it).
HUMAN_BIRTH_CAPITAL_ENTITY_CAPITAL2_ENTITY2_BODY_COUNTRY_GOVERNMENT_HOLDER_CITIZENSHIP_FLAG_JURISDICTION_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P19',
        'P1376',
        'P131',
        'P36',
        'P131',
        'P190',
        'P17',
        'P1313',
        'P1308',
        'P27',
        'P163',
        'P1001',
    ),
    node_names=(
        'human',
        'birth',
        'capital',
        'entity',
        'capital2',
        'entity2',
        'body',
        'country',
        'government',
        'holder',
        'citizenship',
        'flag',
        'jurisdiction',
    ),
    question_tmpl='What jurisdiction does the flag of the country of citizenship of the holder of '
                  'the office of the office of the head of government of the country that the '
                  'twin town of the area containing the capital of the area containing the place '
                  'that the birthplace of {human} is the capital of is in apply to?',
    sub_q_tmpls=(
        'Where was {human} born?',
        'What is {birth} the capital of?',
        'What administrative area is {capital} located in?',
        'What is the capital of {entity}?',
        'What administrative area is {capital2} located in?',
        'What town is twinned with {entity2}?',
        'What country is {body} in?',
        'What office does the head of government of {country} hold?',
        'Who holds the office of {government}?',
        'What is the country of citizenship of {holder}?',
        'What is the flag of {citizenship}?',
        'What jurisdiction does {flag} apply to?',
    ),
    prefix_q_tmpls=(
        'What is the birthplace of {human} the capital of?',
        'What administrative area is the place that the birthplace of {human} is the capital of '
        'located in?',
        'What is the capital of the area containing the place that the birthplace of {human} is '
        'the capital of?',
        'What administrative area is the capital of the area containing the place that the '
        'birthplace of {human} is the capital of located in?',
        'What town is twinned with the area containing the capital of the area containing the '
        'place that the birthplace of {human} is the capital of?',
        'What country is the twin town of the area containing the capital of the area containing '
        'the place that the birthplace of {human} is the capital of in?',
        'What office does the head of government of the country that the twin town of the area '
        'containing the capital of the area containing the place that the birthplace of {human} '
        'is the capital of is in hold?',
        'Who holds the office of the office of the head of government of the country that the '
        'twin town of the area containing the capital of the area containing the place that the '
        'birthplace of {human} is the capital of is in?',
        'What is the country of citizenship of the holder of the office of the office of the head '
        'of government of the country that the twin town of the area containing the capital of '
        'the area containing the place that the birthplace of {human} is the capital of is in?',
        'What is the flag of the country of citizenship of the holder of the office of the office '
        'of the head of government of the country that the twin town of the area containing the '
        'capital of the area containing the place that the birthplace of {human} is the capital '
        'of is in?',
    ),
    reasoning_type='12hop_template',
    head_type_include=('Q5',),
    sitelink_nodes=(0, 12),
)

FILM_DIRECTOR_BIRTH_ENTITY_ENTITY2_CAPITAL_WATER_COUNTRY_FLAG_JURISDICTION_STATE_CITIZENSHIP_GOVERNMENT_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P57',
        'P19',
        'P131',
        'P131',
        'P36',
        'P206',
        'P17',
        'P163',
        'P1001',
        'P35',
        'P27',
        'P6',
    ),
    node_names=(
        'film',
        'director',
        'birth',
        'entity',
        'entity2',
        'capital',
        'water',
        'country',
        'flag',
        'jurisdiction',
        'state',
        'citizenship',
        'government',
    ),
    question_tmpl='Who is the head of government of the country of citizenship of the head of '
                  'state of the jurisdiction that the flag of the country that the body of water '
                  'that the capital of the area containing the area containing the birthplace of '
                  'the director of {film} is on is in applies to?',
    sub_q_tmpls=(
        'Who directed {film}?',
        'Where was {director} born?',
        'What administrative area is {birth} located in?',
        'What administrative area is {entity} located in?',
        'What is the capital of {entity2}?',
        'What body of water is {capital} located on?',
        'What country is {water} in?',
        'What is the flag of {country}?',
        'What jurisdiction does {flag} apply to?',
        'Who is the head of state of {jurisdiction}?',
        'What is the country of citizenship of {state}?',
        'Who is the head of government of {citizenship}?',
    ),
    prefix_q_tmpls=(
        'Where was the director of {film} born?',
        'What administrative area is the birthplace of the director of {film} located in?',
        'What administrative area is the area containing the birthplace of the director of {film} '
        'located in?',
        'What is the capital of the area containing the area containing the birthplace of the '
        'director of {film}?',
        'What body of water is the capital of the area containing the area containing the '
        'birthplace of the director of {film} located on?',
        'What country is the body of water that the capital of the area containing the area '
        'containing the birthplace of the director of {film} is on in?',
        'What is the flag of the country that the body of water that the capital of the area '
        'containing the area containing the birthplace of the director of {film} is on is in?',
        'What jurisdiction does the flag of the country that the body of water that the capital '
        'of the area containing the area containing the birthplace of the director of {film} is '
        'on is in apply to?',
        'Who is the head of state of the jurisdiction that the flag of the country that the body '
        'of water that the capital of the area containing the area containing the birthplace of '
        'the director of {film} is on is in applies to?',
        'What is the country of citizenship of the head of state of the jurisdiction that the '
        'flag of the country that the body of water that the capital of the area containing the '
        'area containing the birthplace of the director of {film} is on is in applies to?',
    ),
    reasoning_type='12hop_template',
    head_type_include=('Q11424',),
    sitelink_nodes=(0, 12),
)

ORGANIZATION_COUNTRY_CAPITAL_WATER_COUNTRY2_FLAG_JURISDICTION_GOVERNMENT_CITIZENSHIP_ANTHEM_LYRICIST_DEATH_ENTITY_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P17',
        'P36',
        'P206',
        'P205',
        'P163',
        'P1001',
        'P6',
        'P27',
        'P85',
        'P676',
        'P20',
        'P131',
    ),
    node_names=(
        'organization',
        'country',
        'capital',
        'water',
        'country2',
        'flag',
        'jurisdiction',
        'government',
        'citizenship',
        'anthem',
        'lyricist',
        'death',
        'entity',
    ),
    question_tmpl='What administrative area is the place of death of the lyricist of the anthem '
                  'of the country of citizenship of the head of government of the jurisdiction '
                  'that the flag of the basin country of the body of water that the capital of '
                  'the country that {organization} is in is on applies to located in?',
    sub_q_tmpls=(
        'What country is {organization} in?',
        'What is the capital of {country}?',
        'What body of water is {capital} located on?',
        'What country is the drainage basin of {water} in?',
        'What is the flag of {country2}?',
        'What jurisdiction does {flag} apply to?',
        'Who is the head of government of {jurisdiction}?',
        'What is the country of citizenship of {government}?',
        'What is the anthem of {citizenship}?',
        'Who wrote the lyrics for {anthem}?',
        'Where did {lyricist} die?',
        'What administrative area is {death} located in?',
    ),
    prefix_q_tmpls=(
        'What is the capital of the country that {organization} is in?',
        'What body of water is the capital of the country that {organization} is in located on?',
        'What country is the drainage basin of the body of water that the capital of the country '
        'that {organization} is in is on in?',
        'What is the flag of the basin country of the body of water that the capital of the '
        'country that {organization} is in is on?',
        'What jurisdiction does the flag of the basin country of the body of water that the '
        'capital of the country that {organization} is in is on apply to?',
        'Who is the head of government of the jurisdiction that the flag of the basin country of '
        'the body of water that the capital of the country that {organization} is in is on '
        'applies to?',
        'What is the country of citizenship of the head of government of the jurisdiction that '
        'the flag of the basin country of the body of water that the capital of the country that '
        '{organization} is in is on applies to?',
        'What is the anthem of the country of citizenship of the head of government of the '
        'jurisdiction that the flag of the basin country of the body of water that the capital of '
        'the country that {organization} is in is on applies to?',
        'Who wrote the lyrics for the anthem of the country of citizenship of the head of '
        'government of the jurisdiction that the flag of the basin country of the body of water '
        'that the capital of the country that {organization} is in is on applies to?',
        'Where did the lyricist of the anthem of the country of citizenship of the head of '
        'government of the jurisdiction that the flag of the basin country of the body of water '
        'that the capital of the country that {organization} is in is on applies to die?',
    ),
    reasoning_type='12hop_template',
    head_type_include=('Q43229',),
    sitelink_nodes=(0, 12),
)

BUILDING_COUNTRY_BORDER_STATE_JURISDICTION_GOVERNMENT_CITIZENSHIP_GOVERNMENT2_HOLDER_BIRTH_ENTITY_CAPITAL_ENTITY2_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P17',
        'P47',
        'P1906',
        'P1001',
        'P6',
        'P27',
        'P1313',
        'P1308',
        'P19',
        'P131',
        'P36',
        'P131',
    ),
    node_names=(
        'building',
        'country',
        'border',
        'state',
        'jurisdiction',
        'government',
        'citizenship',
        'government2',
        'holder',
        'birth',
        'entity',
        'capital',
        'entity2',
    ),
    question_tmpl='What administrative area is the capital of the area containing the birthplace '
                  'of the holder of the office of the office of the head of government of the '
                  'country of citizenship of the head of government of the jurisdiction that the '
                  'office of the head of state of the country bordering the country that '
                  '{building} is in applies to located in?',
    sub_q_tmpls=(
        'What country is {building} in?',
        'What country does {country} border?',
        'What office does the head of state of {border} hold?',
        'What jurisdiction does {state} apply to?',
        'Who is the head of government of {jurisdiction}?',
        'What is the country of citizenship of {government}?',
        'What office does the head of government of {citizenship} hold?',
        'Who holds the office of {government2}?',
        'Where was {holder} born?',
        'What administrative area is {birth} located in?',
        'What is the capital of {entity}?',
        'What administrative area is {capital} located in?',
    ),
    prefix_q_tmpls=(
        'What country does the country that {building} is in border?',
        'What office does the head of state of the country bordering the country that {building} '
        'is in hold?',
        'What jurisdiction does the office of the head of state of the country bordering the '
        'country that {building} is in apply to?',
        'Who is the head of government of the jurisdiction that the office of the head of state '
        'of the country bordering the country that {building} is in applies to?',
        'What is the country of citizenship of the head of government of the jurisdiction that '
        'the office of the head of state of the country bordering the country that {building} is '
        'in applies to?',
        'What office does the head of government of the country of citizenship of the head of '
        'government of the jurisdiction that the office of the head of state of the country '
        'bordering the country that {building} is in applies to hold?',
        'Who holds the office of the office of the head of government of the country of '
        'citizenship of the head of government of the jurisdiction that the office of the head of '
        'state of the country bordering the country that {building} is in applies to?',
        'Where was the holder of the office of the office of the head of government of the '
        'country of citizenship of the head of government of the jurisdiction that the office of '
        'the head of state of the country bordering the country that {building} is in applies to '
        'born?',
        'What administrative area is the birthplace of the holder of the office of the office of '
        'the head of government of the country of citizenship of the head of government of the '
        'jurisdiction that the office of the head of state of the country bordering the country '
        'that {building} is in applies to located in?',
        'What is the capital of the area containing the birthplace of the holder of the office of '
        'the office of the head of government of the country of citizenship of the head of '
        'government of the jurisdiction that the office of the head of state of the country '
        'bordering the country that {building} is in applies to?',
    ),
    reasoning_type='12hop_template',
    head_type_include=('Q113813711',),
    sitelink_nodes=(0, 12),
)

ENTITY_COUNTRY_CAPITAL_WATER_COUNTRY2_FLAG_JURISDICTION_GOVERNMENT_CITIZENSHIP_ANTHEM_LYRICIST_DEATH_ENTITY2_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P17',
        'P36',
        'P206',
        'P205',
        'P163',
        'P1001',
        'P6',
        'P27',
        'P85',
        'P676',
        'P20',
        'P131',
    ),
    node_names=(
        'entity',
        'country',
        'capital',
        'water',
        'country2',
        'flag',
        'jurisdiction',
        'government',
        'citizenship',
        'anthem',
        'lyricist',
        'death',
        'entity2',
    ),
    question_tmpl='What administrative area is the place of death of the lyricist of the anthem '
                  'of the country of citizenship of the head of government of the jurisdiction '
                  'that the flag of the basin country of the body of water that the capital of '
                  'the country that {entity} is in is on applies to located in?',
    sub_q_tmpls=(
        'What country is {entity} in?',
        'What is the capital of {country}?',
        'What body of water is {capital} located on?',
        'What country is the drainage basin of {water} in?',
        'What is the flag of {country2}?',
        'What jurisdiction does {flag} apply to?',
        'Who is the head of government of {jurisdiction}?',
        'What is the country of citizenship of {government}?',
        'What is the anthem of {citizenship}?',
        'Who wrote the lyrics for {anthem}?',
        'Where did {lyricist} die?',
        'What administrative area is {death} located in?',
    ),
    prefix_q_tmpls=(
        'What is the capital of the country that {entity} is in?',
        'What body of water is the capital of the country that {entity} is in located on?',
        'What country is the drainage basin of the body of water that the capital of the country '
        'that {entity} is in is on in?',
        'What is the flag of the basin country of the body of water that the capital of the '
        'country that {entity} is in is on?',
        'What jurisdiction does the flag of the basin country of the body of water that the '
        'capital of the country that {entity} is in is on apply to?',
        'Who is the head of government of the jurisdiction that the flag of the basin country of '
        'the body of water that the capital of the country that {entity} is in is on applies to?',
        'What is the country of citizenship of the head of government of the jurisdiction that '
        'the flag of the basin country of the body of water that the capital of the country that '
        '{entity} is in is on applies to?',
        'What is the anthem of the country of citizenship of the head of government of the '
        'jurisdiction that the flag of the basin country of the body of water that the capital of '
        'the country that {entity} is in is on applies to?',
        'Who wrote the lyrics for the anthem of the country of citizenship of the head of '
        'government of the jurisdiction that the flag of the basin country of the body of water '
        'that the capital of the country that {entity} is in is on applies to?',
        'Where did the lyricist of the anthem of the country of citizenship of the head of '
        'government of the jurisdiction that the flag of the basin country of the body of water '
        'that the capital of the country that {entity} is in is on applies to die?',
    ),
    reasoning_type='12hop_template',
    head_type_include=('Q43229',),
    sitelink_nodes=(0, 12),
)

ENTITY_COUNTRY_CAPITAL_WATER_COUNTRY2_FLAG_JURISDICTION_GOVERNMENT_CITIZENSHIP_STATE_SPOUSE_BIRTH_ENTITY2_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P17',
        'P36',
        'P206',
        'P205',
        'P163',
        'P1001',
        'P6',
        'P27',
        'P35',
        'P26',
        'P19',
        'P131',
    ),
    node_names=(
        'entity',
        'country',
        'capital',
        'water',
        'country2',
        'flag',
        'jurisdiction',
        'government',
        'citizenship',
        'state',
        'spouse',
        'birth',
        'entity2',
    ),
    question_tmpl='What administrative area is the birthplace of the spouse of the head of state '
                  'of the country of citizenship of the head of government of the jurisdiction '
                  'that the flag of the basin country of the body of water that the capital of '
                  'the country that {entity} is in is on applies to located in?',
    sub_q_tmpls=(
        'What country is {entity} in?',
        'What is the capital of {country}?',
        'What body of water is {capital} located on?',
        'What country is the drainage basin of {water} in?',
        'What is the flag of {country2}?',
        'What jurisdiction does {flag} apply to?',
        'Who is the head of government of {jurisdiction}?',
        'What is the country of citizenship of {government}?',
        'Who is the head of state of {citizenship}?',
        'Who is the spouse of {state}?',
        'Where was {spouse} born?',
        'What administrative area is {birth} located in?',
    ),
    prefix_q_tmpls=(
        'What is the capital of the country that {entity} is in?',
        'What body of water is the capital of the country that {entity} is in located on?',
        'What country is the drainage basin of the body of water that the capital of the country '
        'that {entity} is in is on in?',
        'What is the flag of the basin country of the body of water that the capital of the '
        'country that {entity} is in is on?',
        'What jurisdiction does the flag of the basin country of the body of water that the '
        'capital of the country that {entity} is in is on apply to?',
        'Who is the head of government of the jurisdiction that the flag of the basin country of '
        'the body of water that the capital of the country that {entity} is in is on applies to?',
        'What is the country of citizenship of the head of government of the jurisdiction that '
        'the flag of the basin country of the body of water that the capital of the country that '
        '{entity} is in is on applies to?',
        'Who is the head of state of the country of citizenship of the head of government of the '
        'jurisdiction that the flag of the basin country of the body of water that the capital of '
        'the country that {entity} is in is on applies to?',
        'Who is the spouse of the head of state of the country of citizenship of the head of '
        'government of the jurisdiction that the flag of the basin country of the body of water '
        'that the capital of the country that {entity} is in is on applies to?',
        'Where was the spouse of the head of state of the country of citizenship of the head of '
        'government of the jurisdiction that the flag of the basin country of the body of water '
        'that the capital of the country that {entity} is in is on applies to born?',
    ),
    reasoning_type='12hop_template',
    head_type_include=('Q811979',),
    sitelink_nodes=(0, 12),
)

ENTITY_COUNTRY_CAPITAL_WATER_COUNTRY2_FLAG_JURISDICTION_GOVERNMENT_CITIZENSHIP_STATE_BIRTH_ENTITY2_ENTITY22_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P17',
        'P36',
        'P206',
        'P205',
        'P163',
        'P1001',
        'P6',
        'P27',
        'P35',
        'P19',
        'P131',
        'P131',
    ),
    node_names=(
        'entity',
        'country',
        'capital',
        'water',
        'country2',
        'flag',
        'jurisdiction',
        'government',
        'citizenship',
        'state',
        'birth',
        'entity2',
        'entity22',
    ),
    question_tmpl='What administrative area is the area containing the birthplace of the head of '
                  'state of the country of citizenship of the head of government of the '
                  'jurisdiction that the flag of the basin country of the body of water that the '
                  'capital of the country that {entity} is in is on applies to located in?',
    sub_q_tmpls=(
        'What country is {entity} in?',
        'What is the capital of {country}?',
        'What body of water is {capital} located on?',
        'What country is the drainage basin of {water} in?',
        'What is the flag of {country2}?',
        'What jurisdiction does {flag} apply to?',
        'Who is the head of government of {jurisdiction}?',
        'What is the country of citizenship of {government}?',
        'Who is the head of state of {citizenship}?',
        'Where was {state} born?',
        'What administrative area is {birth} located in?',
        'What administrative area is {entity2} located in?',
    ),
    prefix_q_tmpls=(
        'What is the capital of the country that {entity} is in?',
        'What body of water is the capital of the country that {entity} is in located on?',
        'What country is the drainage basin of the body of water that the capital of the country '
        'that {entity} is in is on in?',
        'What is the flag of the basin country of the body of water that the capital of the '
        'country that {entity} is in is on?',
        'What jurisdiction does the flag of the basin country of the body of water that the '
        'capital of the country that {entity} is in is on apply to?',
        'Who is the head of government of the jurisdiction that the flag of the basin country of '
        'the body of water that the capital of the country that {entity} is in is on applies to?',
        'What is the country of citizenship of the head of government of the jurisdiction that '
        'the flag of the basin country of the body of water that the capital of the country that '
        '{entity} is in is on applies to?',
        'Who is the head of state of the country of citizenship of the head of government of the '
        'jurisdiction that the flag of the basin country of the body of water that the capital of '
        'the country that {entity} is in is on applies to?',
        'Where was the head of state of the country of citizenship of the head of government of '
        'the jurisdiction that the flag of the basin country of the body of water that the '
        'capital of the country that {entity} is in is on applies to born?',
        'What administrative area is the birthplace of the head of state of the country of '
        'citizenship of the head of government of the jurisdiction that the flag of the basin '
        'country of the body of water that the capital of the country that {entity} is in is on '
        'applies to located in?',
    ),
    reasoning_type='12hop_template',
    head_type_include=('Q39614',),
    sitelink_nodes=(0, 12),
)

WORK_ORIGIN_BORDER_CAPITAL_COUNTRY_BODY_JURISDICTION_GOVERNMENT_PARTY_CHAIRPERSON_BIRTH_ENTITY_ENTITY2_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P495',
        'P47',
        'P36',
        'P17',
        'P194',
        'P1001',
        'P6',
        'P102',
        'P488',
        'P19',
        'P131',
        'P131',
    ),
    node_names=(
        'work',
        'origin',
        'border',
        'capital',
        'country',
        'body',
        'jurisdiction',
        'government',
        'party',
        'chairperson',
        'birth',
        'entity',
        'entity2',
    ),
    question_tmpl='What administrative area is the area containing the birthplace of the '
                  'chairperson of the political party of the head of government of the '
                  'jurisdiction that the legislative body of the country that the capital of the '
                  'country bordering the country of origin of {work} is in applies to located in?',
    sub_q_tmpls=(
        'What country is {work} from?',
        'What country does {origin} border?',
        'What is the capital of {border}?',
        'What country is {capital} in?',
        'What is the legislative body of {country}?',
        'What jurisdiction does {body} apply to?',
        'Who is the head of government of {jurisdiction}?',
        'What political party does {government} belong to?',
        'Who is the chairperson of {party}?',
        'Where was {chairperson} born?',
        'What administrative area is {birth} located in?',
        'What administrative area is {entity} located in?',
    ),
    prefix_q_tmpls=(
        'What country does the country of origin of {work} border?',
        'What is the capital of the country bordering the country of origin of {work}?',
        'What country is the capital of the country bordering the country of origin of {work} in?',
        'What is the legislative body of the country that the capital of the country bordering '
        'the country of origin of {work} is in?',
        'What jurisdiction does the legislative body of the country that the capital of the '
        'country bordering the country of origin of {work} is in apply to?',
        'Who is the head of government of the jurisdiction that the legislative body of the '
        'country that the capital of the country bordering the country of origin of {work} is in '
        'applies to?',
        'What political party does the head of government of the jurisdiction that the '
        'legislative body of the country that the capital of the country bordering the country of '
        'origin of {work} is in applies to belong to?',
        'Who is the chairperson of the political party of the head of government of the '
        'jurisdiction that the legislative body of the country that the capital of the country '
        'bordering the country of origin of {work} is in applies to?',
        'Where was the chairperson of the political party of the head of government of the '
        'jurisdiction that the legislative body of the country that the capital of the country '
        'bordering the country of origin of {work} is in applies to born?',
        'What administrative area is the birthplace of the chairperson of the political party of '
        'the head of government of the jurisdiction that the legislative body of the country that '
        'the capital of the country bordering the country of origin of {work} is in applies to '
        'located in?',
    ),
    reasoning_type='12hop_template',
    head_type_include=('Q47461344',),
    sitelink_nodes=(0, 12),
)

CEMETERY_COUNTRY_CAPITAL_WATER_COUNTRY2_FLAG_JURISDICTION_GOVERNMENT_CITIZENSHIP_STATE_BIRTH_ENTITY_ENTITY2_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P17',
        'P36',
        'P206',
        'P205',
        'P163',
        'P1001',
        'P6',
        'P27',
        'P35',
        'P19',
        'P131',
        'P131',
    ),
    node_names=(
        'cemetery',
        'country',
        'capital',
        'water',
        'country2',
        'flag',
        'jurisdiction',
        'government',
        'citizenship',
        'state',
        'birth',
        'entity',
        'entity2',
    ),
    question_tmpl='What administrative area is the area containing the birthplace of the head of '
                  'state of the country of citizenship of the head of government of the '
                  'jurisdiction that the flag of the basin country of the body of water that the '
                  'capital of the country that {cemetery} is in is on applies to located in?',
    sub_q_tmpls=(
        'What country is {cemetery} in?',
        'What is the capital of {country}?',
        'What body of water is {capital} located on?',
        'What country is the drainage basin of {water} in?',
        'What is the flag of {country2}?',
        'What jurisdiction does {flag} apply to?',
        'Who is the head of government of {jurisdiction}?',
        'What is the country of citizenship of {government}?',
        'Who is the head of state of {citizenship}?',
        'Where was {state} born?',
        'What administrative area is {birth} located in?',
        'What administrative area is {entity} located in?',
    ),
    prefix_q_tmpls=(
        'What is the capital of the country that {cemetery} is in?',
        'What body of water is the capital of the country that {cemetery} is in located on?',
        'What country is the drainage basin of the body of water that the capital of the country '
        'that {cemetery} is in is on in?',
        'What is the flag of the basin country of the body of water that the capital of the '
        'country that {cemetery} is in is on?',
        'What jurisdiction does the flag of the basin country of the body of water that the '
        'capital of the country that {cemetery} is in is on apply to?',
        'Who is the head of government of the jurisdiction that the flag of the basin country of '
        'the body of water that the capital of the country that {cemetery} is in is on applies '
        'to?',
        'What is the country of citizenship of the head of government of the jurisdiction that '
        'the flag of the basin country of the body of water that the capital of the country that '
        '{cemetery} is in is on applies to?',
        'Who is the head of state of the country of citizenship of the head of government of the '
        'jurisdiction that the flag of the basin country of the body of water that the capital of '
        'the country that {cemetery} is in is on applies to?',
        'Where was the head of state of the country of citizenship of the head of government of '
        'the jurisdiction that the flag of the basin country of the body of water that the '
        'capital of the country that {cemetery} is in is on applies to born?',
        'What administrative area is the birthplace of the head of state of the country of '
        'citizenship of the head of government of the jurisdiction that the flag of the basin '
        'country of the body of water that the capital of the country that {cemetery} is in is on '
        'applies to located in?',
    ),
    reasoning_type='12hop_template',
    head_type_include=('Q39614',),
    sitelink_nodes=(0, 12),
)

HILL_COUNTRY_CAPITAL_WATER_COUNTRY2_FLAG_JURISDICTION_GOVERNMENT_CITIZENSHIP_STATE_BIRTH_ENTITY_ENTITY2_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P17',
        'P36',
        'P206',
        'P205',
        'P163',
        'P1001',
        'P6',
        'P27',
        'P35',
        'P19',
        'P131',
        'P131',
    ),
    node_names=(
        'hill',
        'country',
        'capital',
        'water',
        'country2',
        'flag',
        'jurisdiction',
        'government',
        'citizenship',
        'state',
        'birth',
        'entity',
        'entity2',
    ),
    question_tmpl='What administrative area is the area containing the birthplace of the head of '
                  'state of the country of citizenship of the head of government of the '
                  'jurisdiction that the flag of the basin country of the body of water that the '
                  'capital of the country that {hill} is in is on applies to located in?',
    sub_q_tmpls=(
        'What country is {hill} in?',
        'What is the capital of {country}?',
        'What body of water is {capital} located on?',
        'What country is the drainage basin of {water} in?',
        'What is the flag of {country2}?',
        'What jurisdiction does {flag} apply to?',
        'Who is the head of government of {jurisdiction}?',
        'What is the country of citizenship of {government}?',
        'Who is the head of state of {citizenship}?',
        'Where was {state} born?',
        'What administrative area is {birth} located in?',
        'What administrative area is {entity} located in?',
    ),
    prefix_q_tmpls=(
        'What is the capital of the country that {hill} is in?',
        'What body of water is the capital of the country that {hill} is in located on?',
        'What country is the drainage basin of the body of water that the capital of the country '
        'that {hill} is in is on in?',
        'What is the flag of the basin country of the body of water that the capital of the '
        'country that {hill} is in is on?',
        'What jurisdiction does the flag of the basin country of the body of water that the '
        'capital of the country that {hill} is in is on apply to?',
        'Who is the head of government of the jurisdiction that the flag of the basin country of '
        'the body of water that the capital of the country that {hill} is in is on applies to?',
        'What is the country of citizenship of the head of government of the jurisdiction that '
        'the flag of the basin country of the body of water that the capital of the country that '
        '{hill} is in is on applies to?',
        'Who is the head of state of the country of citizenship of the head of government of the '
        'jurisdiction that the flag of the basin country of the body of water that the capital of '
        'the country that {hill} is in is on applies to?',
        'Where was the head of state of the country of citizenship of the head of government of '
        'the jurisdiction that the flag of the basin country of the body of water that the '
        'capital of the country that {hill} is in is on applies to born?',
        'What administrative area is the birthplace of the head of state of the country of '
        'citizenship of the head of government of the jurisdiction that the flag of the basin '
        'country of the body of water that the capital of the country that {hill} is in is on '
        'applies to located in?',
    ),
    reasoning_type='12hop_template',
    head_type_include=('Q39614',),
    sitelink_nodes=(0, 12),
)

RIVER_COUNTRY_CAPITAL_WATER_COUNTRY2_FLAG_JURISDICTION_GOVERNMENT_CITIZENSHIP_STATE_BIRTH_ENTITY_ENTITY2_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P17',
        'P36',
        'P206',
        'P205',
        'P163',
        'P1001',
        'P6',
        'P27',
        'P35',
        'P19',
        'P131',
        'P131',
    ),
    node_names=(
        'river',
        'country',
        'capital',
        'water',
        'country2',
        'flag',
        'jurisdiction',
        'government',
        'citizenship',
        'state',
        'birth',
        'entity',
        'entity2',
    ),
    question_tmpl='What administrative area is the area containing the birthplace of the head of '
                  'state of the country of citizenship of the head of government of the '
                  'jurisdiction that the flag of the basin country of the body of water that the '
                  'capital of the country that {river} is in is on applies to located in?',
    sub_q_tmpls=(
        'What country is {river} in?',
        'What is the capital of {country}?',
        'What body of water is {capital} located on?',
        'What country is the drainage basin of {water} in?',
        'What is the flag of {country2}?',
        'What jurisdiction does {flag} apply to?',
        'Who is the head of government of {jurisdiction}?',
        'What is the country of citizenship of {government}?',
        'Who is the head of state of {citizenship}?',
        'Where was {state} born?',
        'What administrative area is {birth} located in?',
        'What administrative area is {entity} located in?',
    ),
    prefix_q_tmpls=(
        'What is the capital of the country that {river} is in?',
        'What body of water is the capital of the country that {river} is in located on?',
        'What country is the drainage basin of the body of water that the capital of the country '
        'that {river} is in is on in?',
        'What is the flag of the basin country of the body of water that the capital of the '
        'country that {river} is in is on?',
        'What jurisdiction does the flag of the basin country of the body of water that the '
        'capital of the country that {river} is in is on apply to?',
        'Who is the head of government of the jurisdiction that the flag of the basin country of '
        'the body of water that the capital of the country that {river} is in is on applies to?',
        'What is the country of citizenship of the head of government of the jurisdiction that '
        'the flag of the basin country of the body of water that the capital of the country that '
        '{river} is in is on applies to?',
        'Who is the head of state of the country of citizenship of the head of government of the '
        'jurisdiction that the flag of the basin country of the body of water that the capital of '
        'the country that {river} is in is on applies to?',
        'Where was the head of state of the country of citizenship of the head of government of '
        'the jurisdiction that the flag of the basin country of the body of water that the '
        'capital of the country that {river} is in is on applies to born?',
        'What administrative area is the birthplace of the head of state of the country of '
        'citizenship of the head of government of the jurisdiction that the flag of the basin '
        'country of the body of water that the capital of the country that {river} is in is on '
        'applies to located in?',
    ),
    reasoning_type='12hop_template',
    head_type_include=('Q39614',),
    sitelink_nodes=(0, 12),
)

SCULPTURE_COUNTRY_BORDER_ARMS_JURISDICTION_STATE_CITIZENSHIP_GOVERNMENT_HOLDER_BIRTH_ENTITY_CAPITAL_ENTITY2_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P17',
        'P47',
        'P237',
        'P1001',
        'P35',
        'P27',
        'P1313',
        'P1308',
        'P19',
        'P131',
        'P36',
        'P131',
    ),
    node_names=(
        'sculpture',
        'country',
        'border',
        'arms',
        'jurisdiction',
        'state',
        'citizenship',
        'government',
        'holder',
        'birth',
        'entity',
        'capital',
        'entity2',
    ),
    question_tmpl='What administrative area is the capital of the area containing the birthplace '
                  'of the holder of the office of the office of the head of government of the '
                  'country of citizenship of the head of state of the jurisdiction that the coat '
                  'of arms of the country bordering the country that {sculpture} is in applies to '
                  'located in?',
    sub_q_tmpls=(
        'What country is {sculpture} in?',
        'What country does {country} border?',
        'What is the coat of arms of {border}?',
        'What jurisdiction does {arms} apply to?',
        'Who is the head of state of {jurisdiction}?',
        'What is the country of citizenship of {state}?',
        'What office does the head of government of {citizenship} hold?',
        'Who holds the office of {government}?',
        'Where was {holder} born?',
        'What administrative area is {birth} located in?',
        'What is the capital of {entity}?',
        'What administrative area is {capital} located in?',
    ),
    prefix_q_tmpls=(
        'What country does the country that {sculpture} is in border?',
        'What is the coat of arms of the country bordering the country that {sculpture} is in?',
        'What jurisdiction does the coat of arms of the country bordering the country that '
        '{sculpture} is in apply to?',
        'Who is the head of state of the jurisdiction that the coat of arms of the country '
        'bordering the country that {sculpture} is in applies to?',
        'What is the country of citizenship of the head of state of the jurisdiction that the '
        'coat of arms of the country bordering the country that {sculpture} is in applies to?',
        'What office does the head of government of the country of citizenship of the head of '
        'state of the jurisdiction that the coat of arms of the country bordering the country '
        'that {sculpture} is in applies to hold?',
        'Who holds the office of the office of the head of government of the country of '
        'citizenship of the head of state of the jurisdiction that the coat of arms of the '
        'country bordering the country that {sculpture} is in applies to?',
        'Where was the holder of the office of the office of the head of government of the '
        'country of citizenship of the head of state of the jurisdiction that the coat of arms of '
        'the country bordering the country that {sculpture} is in applies to born?',
        'What administrative area is the birthplace of the holder of the office of the office of '
        'the head of government of the country of citizenship of the head of state of the '
        'jurisdiction that the coat of arms of the country bordering the country that {sculpture} '
        'is in applies to located in?',
        'What is the capital of the area containing the birthplace of the holder of the office of '
        'the office of the head of government of the country of citizenship of the head of state '
        'of the jurisdiction that the coat of arms of the country bordering the country that '
        '{sculpture} is in applies to?',
    ),
    reasoning_type='12hop_template',
    head_type_include=('Q860861',),
    sitelink_nodes=(0, 12),
)

NAME_NAME2_BODY_COUNTRY_STATE_HELD_JURISDICTION_GOVERNMENT_HOLDER_CITIZENSHIP_WIKIPROJECT_SUBJECT_CAPITAL_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P407',
        'P1018',
        'P17',
        'P35',
        'P39',
        'P1001',
        'P1313',
        'P1308',
        'P27',
        'P6104',
        'P921',
        'P36',
    ),
    node_names=(
        'name',
        'name2',
        'body',
        'country',
        'state',
        'held',
        'jurisdiction',
        'government',
        'holder',
        'citizenship',
        'wikiproject',
        'subject',
        'capital',
    ),
    question_tmpl='What is the capital of the main subject of the maintained by WikiProject of '
                  'the country of citizenship of the holder of the office of the office of the '
                  'head of government of the jurisdiction that the position held by the head of '
                  'state of the country that the regulatory body of the language of {name} is in '
                  'applies to?',
    sub_q_tmpls=(
        'What language is {name} written in?',
        'What is the regulatory body of {name2}?',
        'What country is {body} in?',
        'Who is the head of state of {country}?',
        'What position does {state} hold?',
        'What jurisdiction does {held} apply to?',
        'What office does the head of government of {jurisdiction} hold?',
        'Who holds the office of {government}?',
        'What is the country of citizenship of {holder}?',
        'What is the maintained by WikiProject of {citizenship}?',
        'What is the main subject of {wikiproject}?',
        'What is the capital of {subject}?',
    ),
    prefix_q_tmpls=(
        'What is the regulatory body of the language of {name}?',
        'What country is the regulatory body of the language of {name} in?',
        'Who is the head of state of the country that the regulatory body of the language of '
        '{name} is in?',
        'What position does the head of state of the country that the regulatory body of the '
        'language of {name} is in hold?',
        'What jurisdiction does the position held by the head of state of the country that the '
        'regulatory body of the language of {name} is in apply to?',
        'What office does the head of government of the jurisdiction that the position held by '
        'the head of state of the country that the regulatory body of the language of {name} is '
        'in applies to hold?',
        'Who holds the office of the office of the head of government of the jurisdiction that '
        'the position held by the head of state of the country that the regulatory body of the '
        'language of {name} is in applies to?',
        'What is the country of citizenship of the holder of the office of the office of the head '
        'of government of the jurisdiction that the position held by the head of state of the '
        'country that the regulatory body of the language of {name} is in applies to?',
        'What is the maintained by WikiProject of the country of citizenship of the holder of the '
        'office of the office of the head of government of the jurisdiction that the position '
        'held by the head of state of the country that the regulatory body of the language of '
        '{name} is in applies to?',
        'What is the main subject of the maintained by WikiProject of the country of citizenship '
        'of the holder of the office of the office of the head of government of the jurisdiction '
        'that the position held by the head of state of the country that the regulatory body of '
        'the language of {name} is in applies to?',
    ),
    reasoning_type='12hop_template',
    head_type_include=('Q101352',),
    sitelink_nodes=(0, 12),
)

BUILDING_ENTITY_ENTITY2_CAPITAL_WATER_COUNTRY_POINT_COUNTRY2_BODY_JURISDICTION_GOVERNMENT_CITIZENSHIP_DOMAIN_SPEC = ChainSpec(  # noqa: E501
    relations=(
        'P131',
        'P131',
        'P36',
        'P206',
        'P205',
        'P610',
        'P17',
        'P194',
        'P1001',
        'P6',
        'P27',
        'P78',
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
        'body',
        'jurisdiction',
        'government',
        'citizenship',
        'domain',
    ),
    question_tmpl='What is the top-level Internet domain of the country of citizenship of the '
                  'head of government of the jurisdiction that the legislative body of the '
                  'country that the highest point of the basin country of the body of water that '
                  'the capital of the area containing the area containing {building} is on is in '
                  'applies to?',
    sub_q_tmpls=(
        'What administrative area is {building} located in?',
        'What administrative area is {entity} located in?',
        'What is the capital of {entity2}?',
        'What body of water is {capital} located on?',
        'What country is the drainage basin of {water} in?',
        'What is the highest point of {country}?',
        'What country is {point} in?',
        'What is the legislative body of {country2}?',
        'What jurisdiction does {body} apply to?',
        'Who is the head of government of {jurisdiction}?',
        'What is the country of citizenship of {government}?',
        'What is the top-level Internet domain of {citizenship}?',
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
        'What is the legislative body of the country that the highest point of the basin country '
        'of the body of water that the capital of the area containing the area containing '
        '{building} is on is in?',
        'What jurisdiction does the legislative body of the country that the highest point of the '
        'basin country of the body of water that the capital of the area containing the area '
        'containing {building} is on is in apply to?',
        'Who is the head of government of the jurisdiction that the legislative body of the '
        'country that the highest point of the basin country of the body of water that the '
        'capital of the area containing the area containing {building} is on is in applies to?',
        'What is the country of citizenship of the head of government of the jurisdiction that '
        'the legislative body of the country that the highest point of the basin country of the '
        'body of water that the capital of the area containing the area containing {building} is '
        'on is in applies to?',
    ),
    reasoning_type='12hop_template',
    head_type_include=('Q16970',),
    sitelink_nodes=(0, 12),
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
        LYRICIST_BIRTHDATE_SPEC,
        FILM_POSITION_JURISDICTION_SPEC,
        SINGLE_PREDECESSOR_CAPITAL_SPEC,
        SINGLE_SUCCESSOR_CAPITAL_SPEC,
        SINGLE_ALBUM_WATER_SPEC,
        SINGLE_SUCCESSOR_YEAR_SPEC,
        ENTITY_WATERCOURSE_COUNTRY_ARMS_JURISDICTION_STATE_CITIZENSHIP_GOVERNMENT_HOLDER_SPEC,
        COMPOSITION_PERFORMER_LABEL_FOUNDER_BIRTH_ENTITY_CAPITAL_ENTITY2_ENTITY22_SPEC,
        DOCUMENT_COUNTRY_FLAG_JURISDICTION_STATE_CITIZENSHIP_STATE2_HOLDER_BIRTH_ENTITY_ENTITY2_SPEC,
        MOUNTAIN_RANGE_ENTITY_CAPITAL_ENTITY2_ENTITY22_BODY_JURISDICTION_GOVERNMENT_SPEC,
        DOCUMENT_COUNTRY_FLAG_JURISDICTION_STATE_CITIZENSHIP_STATE2_HOLDER_BIRTH_ENTITY_ENTITY2_GOVERNMENT_SPEC,
        SCHOOL_ENTITY_BODY_COUNTRY_FLAG_JURISDICTION_GOVERNMENT_CITIZENSHIP_STATE_SPEC,
        COLLECTION_COUNTRY_GOVERNMENT_HOLDER_PARTY_CHAIRPERSON_BIRTH_ENTITY_CAPITAL_ENTITY2_ENTITY22_SPEC,
        ENTITY_WATER_COUNTRY_FLAG_JURISDICTION_ANTHEM_LYRICIST_BIRTH_ENTITY2_CAPITAL_ENTITY22_SPEC,
        ENTITY_WATER_COUNTRY_GOVERNMENT_JURISDICTION_GOVERNMENT2_CITIZENSHIP_STATE_HOLDER_BIRTH_ENTITY2_ENTITY22_SPEC,
        FILM_DIRECTOR_BIRTH_ENTITY_ENTITY2_CAPITAL_WATER_COUNTRY_FLAG_JURISDICTION_DOMAIN_SPEC,
        BUSINESS_LOCATION_ENTITY_ENTITY2_GOVERNMENT_EDUCATED_ENTITY22_CAPITAL_COUNTRY_SPEC,
        BUILDING_ENTITY_ENTITY2_CAPITAL_WATER_COUNTRY_POINT_COUNTRY2_STATE_SPEC,
        WORK_ORIGIN_BORDER_CAPITAL_COUNTRY_FLAG_JURISDICTION_GOVERNMENT_PARTY_SPEC,
        ASTEROID_DISCOVERY_ENTITY_ENTITY2_CAPITAL_WATER_COUNTRY_GOVERNMENT_JURISDICTION_STATE_CITIZENSHIP_GOVERNMENT2_SPEC,
        NAME_NAME2_BODY_COUNTRY_STATE_HELD_JURISDICTION_GOVERNMENT_HOLDER_CITIZENSHIP_DOMAIN_SPEC,
        SEASON_COUNTRY_FLAG_JURISDICTION_WIKIPROJECT_SUBJECT_REPLACES_CAPITAL_GOVERNMENT_SPEC,
        HUMAN_CITIZENSHIP_COUNTRY_GOVERNMENT_EDUCATED_ENTITY_ENTITY2_CAPITAL_ENTITY22_SPEC,
        ASTEROID_DISCOVERY_ENTITY_ENTITY2_CAPITAL_WATER_COUNTRY_GOVERNMENT_HOLDER_SPEC,
        ENTITY_WATERCOURSE_COUNTRY_ARMS_JURISDICTION_GOVERNMENT_CITIZENSHIP_POINT_ENTITY2_ENTITY22_CAPITAL_SPEC,
        BUILDING_ENTITY_ENTITY2_CAPITAL_WATER_COUNTRY_FLAG_JURISDICTION_BODY_COUNTRY2_DOMAIN_SPEC,
        HUMAN_BIRTH_CAPITAL_ENTITY_CAPITAL2_ENTITY2_BODY_COUNTRY_GOVERNMENT_HOLDER_CITIZENSHIP_FLAG_JURISDICTION_SPEC,
        FILM_DIRECTOR_BIRTH_ENTITY_ENTITY2_CAPITAL_WATER_COUNTRY_FLAG_JURISDICTION_STATE_CITIZENSHIP_GOVERNMENT_SPEC,
        ORGANIZATION_COUNTRY_CAPITAL_WATER_COUNTRY2_FLAG_JURISDICTION_GOVERNMENT_CITIZENSHIP_ANTHEM_LYRICIST_DEATH_ENTITY_SPEC,
        BUILDING_COUNTRY_BORDER_STATE_JURISDICTION_GOVERNMENT_CITIZENSHIP_GOVERNMENT2_HOLDER_BIRTH_ENTITY_CAPITAL_ENTITY2_SPEC,
        ENTITY_COUNTRY_CAPITAL_WATER_COUNTRY2_FLAG_JURISDICTION_GOVERNMENT_CITIZENSHIP_ANTHEM_LYRICIST_DEATH_ENTITY2_SPEC,
        ENTITY_COUNTRY_CAPITAL_WATER_COUNTRY2_FLAG_JURISDICTION_GOVERNMENT_CITIZENSHIP_STATE_SPOUSE_BIRTH_ENTITY2_SPEC,
        ENTITY_COUNTRY_CAPITAL_WATER_COUNTRY2_FLAG_JURISDICTION_GOVERNMENT_CITIZENSHIP_STATE_BIRTH_ENTITY2_ENTITY22_SPEC,
        WORK_ORIGIN_BORDER_CAPITAL_COUNTRY_BODY_JURISDICTION_GOVERNMENT_PARTY_CHAIRPERSON_BIRTH_ENTITY_ENTITY2_SPEC,
        CEMETERY_COUNTRY_CAPITAL_WATER_COUNTRY2_FLAG_JURISDICTION_GOVERNMENT_CITIZENSHIP_STATE_BIRTH_ENTITY_ENTITY2_SPEC,
        HILL_COUNTRY_CAPITAL_WATER_COUNTRY2_FLAG_JURISDICTION_GOVERNMENT_CITIZENSHIP_STATE_BIRTH_ENTITY_ENTITY2_SPEC,
        RIVER_COUNTRY_CAPITAL_WATER_COUNTRY2_FLAG_JURISDICTION_GOVERNMENT_CITIZENSHIP_STATE_BIRTH_ENTITY_ENTITY2_SPEC,
        SCULPTURE_COUNTRY_BORDER_ARMS_JURISDICTION_STATE_CITIZENSHIP_GOVERNMENT_HOLDER_BIRTH_ENTITY_CAPITAL_ENTITY2_SPEC,
        NAME_NAME2_BODY_COUNTRY_STATE_HELD_JURISDICTION_GOVERNMENT_HOLDER_CITIZENSHIP_WIKIPROJECT_SUBJECT_CAPITAL_SPEC,
        BUILDING_ENTITY_ENTITY2_CAPITAL_WATER_COUNTRY_POINT_COUNTRY2_BODY_JURISDICTION_GOVERNMENT_CITIZENSHIP_DOMAIN_SPEC,
    )
}


# --- pure row -> item mapping (no network) -----------------------------------
def _entity_from_row(row: dict, var: str) -> Entity:
    name = _val(row, f"{var}Label") or ""
    title = _val(row, f"{var}Title")
    # Both endpoints can return a missing or bare-QID label, so fall back to the enwiki title.
    if not name or _is_bare_qid(name):
        name = title or name
    return Entity(
        name=name,
        qid=_qid_from_uri(_val(row, var) or ""),
        aliases=_aliases_from_altlabel(_val(row, f"{var}AltLabel"), name),
        wiki_title=title,
    )


def head_qualifier_of(row: dict, spec: ChainSpec) -> str | None:
    """A row's rendered head qualifier, or None when the spec has none or cannot parse the
    literal.
    """
    if not spec.head_qualifier:
        return None
    raw = _val(row, "n0Qual")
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
        raw = _val(row, f"n{spec.n_hops}")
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
        head, rendered = _val(row, "n0") or "", head_qualifier_of(row, spec)
        if rendered is not None and (head not in best or int(rendered) < int(best[head])):
            best[head] = rendered
    out = []
    for row in rows:
        pinned = best.get(_val(row, "n0") or "")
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
            _PREFIXES + f"\nSELECT DISTINCT ?h\nWHERE {{\n  VALUES ?h {{ {heads} }}\n"
            f"  VALUES ?bad {{ {bad} }}\n  ?h wdt:P31/wdt:P279* ?bad .\n}}\n"
        )
        rows = run_sparql(q, url=WDQS_ENUM_URL, timeout_s=WDQS_ENUM_TIMEOUT_S, session=session)
        found |= {qid for row in rows if (qid := _qid_from_uri(_val(row, "h") or ""))}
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
        query = _PREFIXES + f"""
SELECT ?e ?eTitle ?eLabel WHERE {{
  VALUES ?e {{ {values} }}
  ?eArticle schema:about ?e ; schema:isPartOf <{_ENWIKI}> ; schema:name ?eTitle .
  OPTIONAL {{ ?e rdfs:label ?eLabel . FILTER(LANG(?eLabel) = "en") }}
}}
"""
        for r in run_sparql(
            query, url=WDQS_ENUM_URL, timeout_s=WDQS_ENUM_TIMEOUT_S, session=session
        ):
            qid = _qid_from_uri(_val(r, "e") or "")
            title = _val(r, "eTitle")
            if qid and title:
                out[qid] = (title, _val(r, "eLabel") or title)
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
    lines.append(f"  ?n0Article schema:about ?n0 ; schema:isPartOf <{_ENWIKI}> .")
    body = "\n".join(lines)
    query = _PREFIXES + f"\nSELECT DISTINCT ?n0\nWHERE {{\n{body}\n}}\n"
    rows = run_sparql(query, url=WDQS_ENUM_URL, timeout_s=WDQS_ENUM_TIMEOUT_S, session=session)
    return [qid for r in rows if (qid := _qid_from_uri(_val(r, "n0") or ""))]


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
    return _PREFIXES + f"\nSELECT DISTINCT {sel}\nWHERE {{\n{body}\n}}\n"


def fetch_rows_staged(
    spec: ChainSpec,
    limit: int | None = None,
    session: requests.Session | None = None,
) -> list[dict]:
    """Enumerate a spec's chains by first resolving the head population, then traversing every hop
    from small VALUES-bound chunks of it, with every node's enwiki title fetched after in its own
    batched lookup — so a deep chain never asks QLever to plan one join spanning every hop AND
    every wikipedia sitelink from an unbound start.
    """
    heads = _head_qids_qlever(spec, session)
    if limit is not None:
        heads = heads[:limit]
    bare: list[dict] = []
    for i in range(0, len(heads), _HEAD_CHUNK):
        chunk = heads[i : i + _HEAD_CHUNK]
        bare.extend(run_sparql(
            _chain_from_heads_sparql(spec, chunk),
            url=WDQS_ENUM_URL, timeout_s=WDQS_ENUM_TIMEOUT_S, session=session,
        ))
    qids = {
        qid
        for row in bare
        for i in range(spec.n_entity_nodes)
        if (qid := _qid_from_uri(_val(row, f"n{i}") or ""))
    }
    titles = _titles_map_qlever(qids, session)
    aliases = _alias_map_qlever(qids, session)
    rows: list[dict] = []
    for row in bare:
        # The single-query build inner-joins every node's sitelink, so a chain missing even one
        # node's title is dropped here rather than reaching `items_from_rows` half-named.
        named = [
            q
            for i in range(spec.n_entity_nodes)
            if (q := _qid_from_uri(_val(row, f"n{i}") or "")) and q in titles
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
) -> list[dict]:
    """Enumerate a spec's chains on QLever and restitch aliases into WDQS's row shape."""
    if spec.n_entity_nodes > STAGED_FETCH_ENTITY_NODES:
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
        if (qid := _qid_from_uri(_val(row, f"n{i}") or ""))
    }
    aliases = _alias_map_qlever(qids, session)
    for row in rows:
        for i in range(spec.n_entity_nodes):
            qid = _qid_from_uri(_val(row, f"n{i}") or "")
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
    """One construction screen's effect on a pool, as the counts plus the one sentence both the CLI
    and the webapp report it with.
    """

    name: str
    removed: int
    kept: int
    note: str


@dataclass
class PoolBuild:
    """A built pool together with what every screen removed, so one build reads the same whether it
    was run from the CLI or from the webapp.
    """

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
) -> PoolBuild:
    """Enumerate a spec's chains and run every construction screen, which is the whole build bar
    writing the file.
    """
    keeping = frozenset(keep)
    if unknown := sorted(keeping - KEEPABLE):
        raise ValueError(f"{spec.key}: unknown screen(s) to keep {unknown}")
    rows = fetch_rows(spec, limit=limit, session=session)
    heads = {_qid_from_uri(_val(r, "n0") or "") for r in rows}
    items = items_from_rows(rows, spec)
    build = PoolBuild(spec=spec, items=items, n_rows=len(rows), n_heads=len(heads),
                      n_gold=len(items))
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
