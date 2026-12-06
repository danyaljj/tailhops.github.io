"""A split-level audit of every built linear pool, one row per split with one column per check and
the flags those checks raised, so a deletion round is decided off a table rather than a hunch.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import multiprocessing
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from comptail.config import DATA_DIR, PAGEVIEWS_AGENT, WDQS_ENUM_URL
from comptail.data import relgraph, validate
from comptail.data.band import _repeated_phrase
from comptail.data.chains import CHAIN_SPECS
from comptail.data.naming import hop_dir
from comptail.data.paths import audit_dir, freq_table_path
from comptail.data.screen import MAX_TOP1_ANSWER_SHARE, MIN_ANSWER_ENTROPY
from comptail.data.sparql import run_sparql
from comptail.data.split import sniff_item_kind
from comptail.data.templated import SCHEMAS

# --- thresholds, each recorded in the run's meta so a flag can be re-read against its own bar ---
# A chain whose suffix from some node on takes at most this many distinct values is one fixed fact
# chain glued onto many heads, which is how the retired 12-hop painting pool looked.
FROZEN_MAX_SUFFIXES = 3
# Below this many items a distinct-suffix count is noise rather than a frozen tail.
FROZEN_MIN_ITEMS = 50
# Distinct continuations after the first hop below which the chain is a few fact chains reused.
NARROW_TAIL_MAX = 25
# Share of items failing a hard `validate` check above which the split itself is malformed.
MAX_ITEM_ERROR_FRAC = 0.01
# Share of items revisiting an earlier node above which a split is a loop rather than a chain.
MAX_REVISIT_FRAC = 0.5
# Share of items whose composed question also reads, verbatim, with another gold.
MAX_SURFACE_CONFLICT_FRAC = 0.01
# Share of items another split already poses with the same gold, i.e. one chain built twice.
MAX_DUPLICATE_FRAC = 0.5
# Share of items naming a node the question is meant to hide.
MAX_LEAK_FRAC = 0.01
# Share of sampled items whose stored question differs from the current phrasing table's.
MAX_TEMPLATE_DIFF_FRAC = 0.05
# Share of sampled items with a direct edge across a two-hop span, above which it is skippable.
SHORTCUT_SPAN_RATE = 0.5
# Share of a chain's two-hop spans that are skippable, above which its stated depth overstates it.
MAX_SHORTCUT_SHARE = 0.5
# Top-answer share at which guessing the commonest answer beats knowing the chain.
MAX_GUESSABLE_TOP1 = 0.5
# Share of items with a single-hop control naming its own answer, which inflates the hop product.
MAX_SUB_LEAK_FRAC = 0.25
# Share of items whose composed question repeats another item's in the same split.
MAX_WITHIN_DUP_FRAC = 0.05
# Target-to-redirect pageview ratio at which a redirect-titled node is genuinely undercounted.
REDIRECT_UNDERCOUNT_RATIO = 10.0
# Share of sampled items whose answer is one direct edge from the head.
MAX_HEAD_ANSWER_DIRECT_FRAC = 0.5
# Share of items with at least one genuinely undercounted redirect-titled node.
MAX_REDIRECT_ITEM_FRAC = 0.05
# Share of titles the pageview cache never counted, above which the axis is mostly imputed zeros.
MAX_UNCOUNTED_FRAC = 0.1
# Items read per split for the graph checks and the template re-render.
SAMPLE_ITEMS = 200
# Items of that sample whose node edges are asked of the graph.
GRAPH_SAMPLE = 30
# Items of that sample used to read each hop's relation off the graph.
RELATION_SAMPLE = 8
# The item floor the prefix census and the eval designs apply, so the summary reads their scope.
CENSUS_MIN_ITEMS = 100
# Concurrent graph queries, under the ~32 the local index answers before it 429s.
GRAPH_WORKERS = 16
# Seconds one audit query may take before it is recorded as unanswered.
GRAPH_TIMEOUT_S = 60.0

# Relations ~100% multi-valued by definition, which the true-out-degree check found ill-posed.
VAGUE_PIDS: frozenset[str] = frozenset({"P527", "P1038", "P166", "P737", "P3342"})
# Relations whose current value changes over time while the question names no date.
TIME_VARYING_PIDS: frozenset[str] = frozenset({
    "P35", "P6", "P1308", "P488", "P26", "P451", "P39", "P102", "P108", "P54", "P169",
    "P1037", "P286", "P551",
})
# A check whose failure makes a split malformed, as against one that only asks for a look.
HARD_FLAGS: frozenset[str] = frozenset({
    "item_errors", "frozen_tail", "revisit", "surface_conflict", "duplicate_split",
    "vague_relation", "unaskable_relation", "no_freq_table", "freq_item_mismatch",
    "answer_collapsed",
})
# A check that records provenance nothing in the data can measure, so it never counts as a defect.
INFO_FLAGS: frozenset[str] = frozenset({
    "time_varying", "unphrased_relation", "no_freq_meta", "item_errors_minor",
})
WDT = "http://www.wikidata.org/prop/direct/"
ENTITY = "http://www.wikidata.org/entity/"
AUDIT_CSV = "audit.csv"
PAIRS_CSV = "audit_pairs.csv"
REDIRECTS_PARQUET = "redirects.parquet"


# --- pure per-item arithmetic, all of it offline -------------------------------------------------
def item_nodes(raw: dict) -> list[dict]:
    """An item's nodes in chain order, reading a legacy `TwoHopItem`'s head/bridge/answer too."""
    return raw.get("nodes") or [raw.get(k) or {} for k in ("head", "bridge", "answer")]


def node_key(node: dict) -> str:
    """A node's identity, its QID where it has one and its rendered literal otherwise."""
    return node.get("qid") or f"literal:{node.get('name') or ''}"


def first_revisit(qids: Sequence[str | None]) -> int:
    """The first node index repeating an earlier entity node, -1 when no node repeats."""
    seen: set[str] = set()
    for i, q in enumerate(qids):
        if q is None:
            continue
        if q in seen:
            return i
        seen.add(q)
    return -1


def suffix_images(chains: Sequence[Sequence[str]]) -> list[int]:
    """Distinct values of the suffix starting at each node, index k counting nodes k..N."""
    n = len(chains[0]) if chains else 0
    return [len({tuple(c[k:]) for c in chains}) for k in range(n)]


def frozen_from(suffixes: Sequence[int], n_items: int,
                max_suffixes: int = FROZEN_MAX_SUFFIXES,
                min_items: int = FROZEN_MIN_ITEMS) -> int:
    """The first non-head node whose suffix is frozen, -1 when none is or the pool is too small to
    tell, and never the answer node alone, which is answer concentration rather than a frozen tail.
    """
    if n_items < min_items:
        return -1
    for k in range(1, len(suffixes) - 1):
        if suffixes[k] <= max_suffixes:
            return k
    return -1


def concentration(values: Iterable[str]) -> tuple[int, float, float]:
    """(distinct values, top-1 share, entropy in bits) of one answer column."""
    counts = np.array(list(Counter(values).values()), dtype=float)
    if not counts.size:
        return 0, math.nan, math.nan
    p = counts / counts.sum()
    return int(counts.size), float(p.max()), float(-(p * np.log2(p)).sum())


def names_in(text: str, names: Iterable[str]) -> list[str]:
    """The names a rendered question states as whole words, ignoring ones too short to mean it."""
    return [n for n in names if len(n) >= 3 and re.search(rf"(?<!\w){re.escape(n)}(?!\w)", text)]


def leaks(raw: dict, nodes: Sequence[dict]) -> tuple[bool, bool, bool, bool]:
    """(bridge named in the composed question, entity answer named in it, a prefix naming a node it
    hides, a single-hop sub-question naming its own answer).
    """
    names = [n.get("name") or "" for n in nodes]
    question = raw.get("question") or ""
    bridge = bool(names_in(question, names[1:-1]))
    answer = bool(nodes[-1].get("qid")) and bool(names_in(question, names[-1:]))
    prefix = sub = False
    for d, text in enumerate(raw.get("prefix_questions") or [], start=2):
        hidden = [names[j] for j in range(1, d + 1) if nodes[j].get("qid")]
        prefix = prefix or bool(names_in(text, hidden))
    subs = raw.get("sub_questions") or [raw.get("sub_q_a"), raw.get("sub_q_b")]
    for i, text in enumerate(subs):
        if text and i + 1 < len(nodes) and nodes[i + 1].get("qid"):
            sub = sub or bool(names_in(text, [names[i + 1]]))
    return bridge, answer, prefix, sub


def question_hash(text: str) -> int:
    """A rendered question's identity, the same hash `prefixcensus` dedups on."""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


# --- the per-split scan, run in worker processes ------------------------------------------------
@dataclass
class Scan:
    """One pass over a split's items: its row, plus what the corpus-level checks need."""

    row: dict
    questions: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype="uint64"))
    golds: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype="uint64"))
    sample: list[dict] = field(default_factory=list)
    two_hop_returns: list[float] = field(default_factory=list)
    redirected: list[str] = field(default_factory=list)


# Each enwiki redirect title's target, loaded once in the parent so forked workers share it.
_REDIRECTS: dict[str, str] = {}
# Each worker's own cache-only pageview client, opened after the fork.
_VIEWS: list = []


def undercounted(title: str, memo: dict[str, bool]) -> bool:
    """Whether a redirect title's target holds `REDIRECT_UNDERCOUNT_RATIO` times its views."""
    if title not in memo:
        if not _VIEWS:
            from comptail.freq.pageviews import ZeroOnMiss

            _VIEWS.append(ZeroOnMiss(offline=True))
        views = _VIEWS[0].views
        ratio = (views(_REDIRECTS[title]) + 1) / (views(title) + 1)
        memo[title] = ratio >= REDIRECT_UNDERCOUNT_RATIO
    return memo[title]


def _freq_ids(split: str) -> set[str] | None:
    """The item ids a split's pageview table holds, None when it has no table."""
    pq, csv = freq_table_path(split, "parquet"), freq_table_path(split)
    if pq.exists():
        return set(pd.read_parquet(pq, columns=["item_id"]).item_id)
    if csv.exists():
        return set(pd.read_csv(csv, usecols=["item_id"]).item_id)
    return None


def _freq_meta(split: str) -> dict:
    """The sidecar naming the instrument a split's pageview table was built with, or empty."""
    path = freq_table_path(split).with_suffix(".meta.json")
    return json.loads(path.read_text()) if path.exists() else {}


def scan_split(task: tuple[int, str, str]) -> Scan:
    """Every per-split check that needs only the split's own files."""
    hops, split, path = task
    kind = sniff_item_kind(path)
    row: dict = {"split": split, "hops": hops, "kind": kind,
                 "registered": split in CHAIN_SPECS or split in SCHEMAS,
                 "hop_dir_ok": hop_dir(split) == f"{hops}-hop"}
    if kind not in ("chain", "twohop"):
        row["n_items"] = 0
        return Scan(row)
    raws = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    row["n_items"] = n = len(raws)
    if not n:
        return Scan(row)

    errors: Counter[str] = Counter()
    bad_items = warn_items = 0
    spec_key = split if split in CHAIN_SPECS else ""
    chains, golds_txt, questions_txt = [], [], []
    first_rev, answer_rev = [], 0
    bridge_leak = answer_leak = prefix_leak = sub_leak = 0
    redirected_items, undercount_items, redirect_slots, entity_slots = 0, 0, 0, 0
    redirected: set[str] = set()
    memo: dict[str, bool] = {}
    two_hop = np.zeros(max(hops - 1, 0))
    for raw in raws:
        found = (validate.check_multihop_item(raw, spec_key) if kind == "chain"
                 else validate.check_item(raw, validate.schema_key_for(path, raws[:1])))
        names = {name for name, _ in found}
        bad_items += bool(names & validate.HARD_ERRORS)
        warn_items += bool(names - validate.HARD_ERRORS)
        errors.update(names)
        nodes = item_nodes(raw)
        keys = [node_key(nd) for nd in nodes]
        qids = [nd.get("qid") for nd in nodes]
        chains.append(keys)
        golds_txt.append(keys[-1])
        questions_txt.append(raw.get("question") or "")
        first_rev.append(first_revisit(qids))
        answer_rev += bool(qids[-1]) and qids[-1] in qids[:-1]
        for i in range(len(qids) - 2):
            two_hop[i] += bool(qids[i]) and qids[i] == qids[i + 2]
        b, a, pl, sl = leaks(raw, nodes)
        bridge_leak += b
        answer_leak += a
        prefix_leak += pl
        sub_leak += sl
        if _REDIRECTS:
            hit = under = False
            for nd in nodes:
                title = nd.get("wiki_title")
                if title and nd.get("qid"):
                    entity_slots += 1
                    if title in _REDIRECTS:
                        redirect_slots += 1
                        redirected.add(title)
                        hit = True
                        under = under or undercounted(title, memo)
            redirected_items += hit
            undercount_items += under

    rev = np.array(first_rev)
    lengths = Counter(len(c) for c in chains)
    row.update(
        item_errors=bad_items, item_error_frac=bad_items / n, item_warnings=warn_items,
        error_kinds=";".join(f"{k}:{v}" for k, v in errors.most_common(6)),
        revisit_frac=float((rev >= 0).mean()), answer_revisit_frac=answer_rev / n,
        revisit_first_node=int(np.median(rev[rev >= 0])) if (rev >= 0).any() else -1,
        bridge_leak_frac=bridge_leak / n, answer_leak_frac=answer_leak / n,
        prefix_leak_frac=prefix_leak / n, sub_leak_frac=sub_leak / n,
        within_dup_questions=int(n - len(set(questions_txt))),
    )
    if len(lengths) == 1:
        images = [len({c[k] for c in chains}) for k in range(len(chains[0]))]
        suffixes = suffix_images(chains)
        frozen = frozen_from(suffixes, n)
        row.update(node_images="/".join(map(str, images)),
                   suffix_images="/".join(map(str, suffixes)),
                   min_image=min(images[1:]), frozen_from=frozen,
                   tail_continuations=suffixes[1] if len(suffixes) > 2 else -1,
                   effective_hops=frozen if frozen > 0 else hops)
    else:
        row.update(node_images="", suffix_images="", min_image=-1, frozen_from=-1,
                   tail_continuations=-1,
                   effective_hops=hops, ragged_lengths=str(dict(lengths)))
    answers, top1, entropy = concentration(golds_txt)
    row.update(n_answers=answers, top1_share=top1, entropy_bits=entropy,
               eff_answers=2 ** entropy if not math.isnan(entropy) else math.nan)
    worst, worst_d = math.nan, -1
    for d in range(2, hops):
        _, t1, _ = concentration(c[d] for c in chains if len(c) > d)
        if not (t1 <= worst):
            worst, worst_d = t1, d
    row.update(worst_prefix_top1=worst, worst_prefix_depth=worst_d)

    ids = {raw["item_id"] for raw in raws}
    freq = _freq_ids(split)
    meta = _freq_meta(split)
    row.update(
        freq_exists=freq is not None,
        freq_rows=len(freq) if freq is not None else 0,
        freq_item_mismatch=len(ids ^ freq) if freq is not None else -1,
        meta_exists=bool(meta), meta_agent=meta.get("agent", ""),
        meta_fallback_hits=meta.get("fallback_hits", -1),
        uncounted_frac=(meta["uncounted_titles"] / meta["titles"]
                        if meta.get("titles") else math.nan),
    )
    if _REDIRECTS:
        row.update(redirect_node_frac=redirect_slots / entity_slots if entity_slots else 0.0,
                   redirect_item_frac=redirected_items / n,
                   redirect_undercount_frac=undercount_items / n)

    rng = random.Random(split)
    picks = rng.sample(range(n), min(SAMPLE_ITEMS, n))
    sample = [{"qids": [nd.get("qid") for nd in item_nodes(raws[i])],
               "names": [nd.get("name") or "" for nd in item_nodes(raws[i])],
               "question": raws[i].get("question") or "",
               "qualifier": raws[i].get("head_qualifier")} for i in picks]
    return Scan(
        row=row,
        questions=np.array([question_hash(q) for q in questions_txt], dtype="uint64"),
        golds=np.array([question_hash(g) for g in golds_txt], dtype="uint64"),
        sample=sample, two_hop_returns=list(two_hop / n), redirected=sorted(redirected),
    )


# --- relations: registered, recorded, read off the graph, or inferred from the slug -------------
def recorded_relations(keys: set[str], root: Path) -> dict[str, set[str]]:
    """Every relation chain a csv under `data/relgraph/` records for one of `keys`."""
    import csv

    csv.field_size_limit(sys.maxsize)
    out: dict[str, set[str]] = defaultdict(set)
    for path in sorted(root.glob("**/*.csv")):
        try:
            with path.open(newline="", encoding="utf-8") as fh:
                reader = csv.reader(fh)
                header = next(reader, [])
                if "key" not in header or "relations" not in header:
                    continue
                ki, ri = header.index("key"), header.index("relations")
                for rec in reader:
                    if len(rec) > max(ki, ri) and rec[ki] in keys and rec[ri]:
                        out[rec[ki]].add(rec[ri])
        except (OSError, UnicodeDecodeError, csv.Error):
            continue
    return out


def token_relations(recorded: dict[str, set[str]], purity: float = 0.9) -> dict[str, str]:
    """A node name's relation wherever one relation accounts for `purity` of its recorded uses."""
    uses: dict[str, Counter[str]] = defaultdict(Counter)
    for key, chains in recorded.items():
        tokens = [re.sub(r"\d+$", "", t) for t in key.split("_")]
        for chain in chains:
            pids = chain.split(">")
            if len(pids) == len(tokens) - 1:
                for t, p in zip(tokens[1:], pids, strict=True):
                    uses[t][p] += 1
    out = {}
    for t, c in uses.items():
        pid, top = c.most_common(1)[0]
        if top / sum(c.values()) >= purity:
            out[t] = pid
    return out


def _iris(qids: Iterable[str]) -> str:
    """A `VALUES` body over entity IRIs."""
    return " ".join(f"<{ENTITY}{q}>" for q in sorted(set(qids)))


def _ask(query: str, session: requests.Session) -> list[dict]:
    """One audit query against the local index, on the audit's own short deadline."""
    return run_sparql(query, url=WDQS_ENUM_URL, timeout_s=GRAPH_TIMEOUT_S, session=session,
                      retries=1)


def edges_between(pairs: Iterable[tuple[str, str]],
                  session: requests.Session) -> dict[tuple[str, str], set[str]]:
    """The `wdt:` relations linking each QID pair, asked as two one-column `VALUES` blocks because
    QLever plans a two-column one as a scan of the whole index (38 s against 0.17 s).
    """
    wanted = set(pairs)
    out: dict[tuple[str, str], set[str]] = defaultdict(set)
    heads = sorted({a for a, _ in wanted})
    for i in range(0, len(heads), 200):
        chunk = set(heads[i:i + 200])
        tails = {b for a, b in wanted if a in chunk}
        query = (f"SELECT ?a ?p ?b WHERE {{ VALUES ?a {{ {_iris(chunk)} }} "
                 f"VALUES ?b {{ {_iris(tails)} }} ?a ?p ?b }}")
        for row in _ask(query, session):
            pid = row["p"]["value"]
            key = (row["a"]["value"].removeprefix(ENTITY), row["b"]["value"].removeprefix(ENTITY))
            if pid.startswith(WDT) and key in wanted:
                out[key].add(pid.removeprefix(WDT))
    return out


def literal_relations(lits: Iterable[tuple[str, str]],
                      session: requests.Session) -> dict[tuple[str, str], set[str]]:
    """The `wdt:` relations from each QID to a literal starting with its paired text."""
    wanted = set(lits)
    out: dict[tuple[str, str], set[str]] = defaultdict(set)
    query = (f"SELECT ?a ?p ?o WHERE {{ VALUES ?a {{ {_iris(a for a, _ in wanted)} }} "
             f"?a ?p ?o . FILTER(isLiteral(?o)) }}")
    for row in _ask(query, session):
        pid, a, o = row["p"]["value"], row["a"]["value"].removeprefix(ENTITY), row["o"]["value"]
        if pid.startswith(WDT):
            for qa, text in wanted:
                if qa == a and o.startswith(text):
                    out[(qa, text)].add(pid.removeprefix(WDT))
    return out


def unanimous(links: dict[tuple[str, str], set[str]], keys: Sequence[tuple[str, str]]) -> list[str]:
    """The relations every one of `keys` is linked by."""
    sets = [links.get(k, set()) for k in set(keys)]
    return sorted(set.intersection(*sets)) if sets else []


def graph_hop(sample: Sequence[dict], hop: int, session: requests.Session) -> list[str]:
    """Every `wdt:` relation that links all of the sampled items across one hop."""
    pairs = [(s["qids"][hop], s["qids"][hop + 1]) for s in sample
             if s["qids"][hop] and s["qids"][hop + 1]]
    if pairs:
        return unanimous(edges_between(pairs, session), pairs)
    lits = [(s["qids"][hop], s["names"][hop + 1]) for s in sample
            if s["qids"][hop] and s["names"][hop + 1] and not s["qids"][hop + 1]]
    return unanimous(literal_relations(lits, session), lits) if lits else []


def shortcuts(sample: Sequence[dict], session: requests.Session) -> tuple[list[float], float]:
    """(share of sampled items with a direct edge across each two-hop span, share whose answer is
    one direct edge from the head).
    """
    sample = [s for s in sample if s["qids"]][:GRAPH_SAMPLE]
    if not sample:
        return [], math.nan
    n = len(sample[0]["qids"])
    pairs = {(s["qids"][i], s["qids"][i + 2]) for s in sample for i in range(n - 2)
             if s["qids"][i] and s["qids"][i + 2] and s["qids"][i] != s["qids"][i + 2]}
    heads = {(s["qids"][0], s["qids"][-1]) for s in sample if s["qids"][0] and s["qids"][-1]}
    linked = edges_between(pairs | heads, session)
    spans = []
    for i in range(n - 2):
        ok = [s for s in sample if s["qids"][i] and s["qids"][i + 2]]
        spans.append(sum((s["qids"][i], s["qids"][i + 2]) in linked for s in ok) / len(ok)
                     if ok else math.nan)
    direct = [s for s in sample if s["qids"][0] and s["qids"][-1]]
    head_answer = (sum((s["qids"][0], s["qids"][-1]) in linked for s in direct) / len(direct)
                   if direct else math.nan)
    return spans, head_answer


def graph_checks(scans: Sequence[Scan], workers: int = GRAPH_WORKERS) -> dict[str, dict]:
    """Each unregistered split's relations read off the graph, and every split's shortcut rates."""

    def one(scan: Scan) -> tuple[str, dict]:
        session = requests.Session()
        split, hops = scan.row["split"], scan.row["hops"]
        out: dict = {}
        try:
            if split not in CHAIN_SPECS:
                rels = [graph_hop(scan.sample[:RELATION_SAMPLE], h, session) for h in range(hops)]
                out["graph_relations"] = rels
            spans, head_answer = shortcuts(scan.sample, session)
            out.update(spans=spans, head_answer=head_answer)
        except (requests.RequestException, RuntimeError, ValueError, KeyError) as exc:
            out["graph_error"] = f"{type(exc).__name__}: {exc}"[:200]
        return split, out

    todo = [s for s in scans if s.sample]
    results: dict[str, dict] = {}
    with ThreadPoolExecutor(workers) as pool:
        for i, (split, out) in enumerate(pool.map(one, todo), 1):
            results[split] = out
            if i % 100 == 0:
                print(f"  graph: {i}/{len(todo)} splits", flush=True)
    return results


def resolve_relations(split: str, hops: int, graph: Sequence[Sequence[str]], recorded: set[str],
                      tokens: dict[str, str]) -> tuple[list[str], str]:
    """A split's relation per hop and where it came from, preferring the registry, then the graph
    hop by hop (the recorded or slug relation breaking a tie), then a recorded chain, then the slug.
    """
    if split in CHAIN_SPECS:
        return list(CHAIN_SPECS[split].relations), "registered"
    record = next(iter(recorded)).split(">") if len(recorded) == 1 else []
    record = record if len(record) == hops else []
    names = [re.sub(r"\d+$", "", t) for t in split.split("_")[1:]]
    out, sources = [], set()
    for h in range(hops):
        found = list(graph[h]) if h < len(graph) else []
        hint = record[h] if record else tokens.get(names[h], "") if h < len(names) else ""
        if len(found) == 1 or (found and hint in found):
            out.append(found[0] if len(found) == 1 else hint)
            sources.add("graph")
        elif found:
            out.append(found[0])
            sources.add("graph_tie")
        elif record:
            out.append(record[h])
            sources.add("recorded")
        elif h < len(names) and names[h] in tokens:
            out.append(tokens[names[h]])
            sources.add("tokens")
        else:
            out.append("?")
            sources.add("unknown")
    return out, "+".join(sorted(sources))


def template_differs(sample: Sequence[dict], pids: Sequence[str],
                     props: dict[str, relgraph.Property], sigs: relgraph.Signature) -> float:
    """Share of sampled items whose stored question is not what the current phrasing table renders
    for the same relations, NaN where a relation is unknown or the item names a qualifier.
    """
    if "?" in pids or any("/" in p or p not in props for p in pids) or not sample:
        return math.nan
    skel = relgraph.Skeleton(relations=">".join(pids), labels="", n_hops=len(pids), est_rows=0.0,
                             est_pool=0.0, reach_min=0.0, single_min=0.0, sitelink_min=0.0,
                             head_rows=0, head_class="", min_objects=0,
                             terminal_literal=False, reject="")
    spec = relgraph.spec_from_skeleton(skel, props, {}, sigs)
    usable = [s for s in sample if not s["qualifier"] and len(s["names"]) == len(pids) + 1]
    if not usable:
        return math.nan
    return sum(spec.question(s["names"]) != s["question"] for s in usable) / len(usable)


# --- the redirect table, built once from the enwiki page and redirect dumps ---------------------
_CREATE = r"CREATE TABLE `{table}`\s*\((.*?)\n\)"
_COL = re.compile(r"^\s*`(\w+)`", re.M)
_SQL_STR = r"'((?:[^'\\]|\\.)*)'"


def sql_columns(header: str, table: str) -> list[str]:
    """A dump table's column order read off its own `CREATE TABLE`."""
    m = re.search(_CREATE.format(table=table), header, re.S)
    if not m:
        raise ValueError(f"no CREATE TABLE `{table}` in the dump header")
    return _COL.findall(m.group(1))


def sql_unescape(text: str) -> str:
    """A MySQL-escaped string as the title it spells."""
    return re.sub(r"\\(.)", r"\1", text)


def _dump_lines(path: Path) -> Iterator[str]:
    """A gzipped SQL dump's lines, undecodable bytes replaced rather than raised on."""
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        yield from fh


def header_and_rows(lines: Iterable[str], table: str,
                    pattern: re.Pattern) -> Iterator[tuple[str, ...]]:
    """The table's column order as one leading `__columns__` row, then the leading tuple fields of
    every row, whether a dump puts its tuples on the INSERT line or on the lines after it.
    """
    header: list[str] = []
    rows = False
    for line in lines:
        if not rows:
            if not line.startswith("INSERT INTO"):
                header.append(line)
                continue
            rows = True
            yield ("__columns__", *sql_columns("".join(header), table))
        for m in pattern.finditer(line):
            yield m.groups()


PAGE_ROW = re.compile(r"\((\d+),(-?\d+)," + _SQL_STR + r",(\d+),")
REDIRECT_ROW = re.compile(r"\((\d+),(-?\d+)," + _SQL_STR)


def parse_pages(rows: Iterable[tuple[str, ...]]) -> dict[int, str]:
    """Each article-namespace redirect page's id and its title, spaces for underscores."""
    out = {}
    for row in rows:
        if row[0] == "__columns__":
            if list(row[1:5]) != ["page_id", "page_namespace", "page_title", "page_is_redirect"]:
                raise ValueError(f"unexpected page columns {row[1:5]}")
            continue
        page_id, ns, title, is_redirect = row
        if ns == "0" and is_redirect == "1":
            out[int(page_id)] = sql_unescape(title).replace("_", " ")
    return out


def parse_redirects(rows: Iterable[tuple[str, ...]], pages: dict[int, str]) -> dict[str, str]:
    """Each redirect title and the article-namespace title it points to."""
    out = {}
    for row in rows:
        if row[0] == "__columns__":
            if list(row[1:4]) != ["rd_from", "rd_namespace", "rd_title"]:
                raise ValueError(f"unexpected redirect columns {row[1:4]}")
            continue
        rd_from, ns, target = row
        if ns == "0" and int(rd_from) in pages:
            out[pages[int(rd_from)]] = sql_unescape(target).replace("_", " ")
    return out


def build_redirects(dump_dir: Path, out: Path) -> int:
    """Write the redirect table the audit's redirect check reads."""
    pages = parse_pages(header_and_rows(
        _dump_lines(dump_dir / "enwiki-latest-page.sql.gz"), "page", PAGE_ROW))
    print(f"{len(pages):,} article-namespace redirect pages", flush=True)
    redirects = parse_redirects(
        header_and_rows(_dump_lines(dump_dir / "enwiki-latest-redirect.sql.gz"), "redirect",
                        REDIRECT_ROW), pages)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"title": list(redirects), "target": list(redirects.values())}).to_parquet(
        out, index=False)
    print(f"wrote {len(redirects):,} redirects to {out}", flush=True)
    return len(redirects)


def redirect_pv_ratio(titles: Sequence[str], targets: dict[str, str]) -> float:
    """Median ratio of a redirect target's pageviews to the redirect's own, over `titles`."""
    from comptail.freq.pageviews import ZeroOnMiss

    client = ZeroOnMiss(offline=True)
    ratios = [(client.views(targets[t]) + 1) / (client.views(t) + 1)
              for t in titles if t in targets]
    return float(np.median(ratios)) if ratios else math.nan


# --- flags and the corpus-level joins -------------------------------------------------------------
def _num(x: object) -> float:
    """A row cell as a float, NaN for anything missing or unparseable."""
    try:
        return float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return math.nan


def _text(x: object) -> str:
    """A row cell as text, empty for a missing one, which a csv round trip reads back as NaN."""
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x)


def _flag(x: object) -> bool | None:
    """A boolean row cell, None when unrecorded, read the same off a dict or a csv round trip."""
    if isinstance(x, str):
        return {"true": True, "false": False}.get(x.lower())
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return bool(x)


def flags(row: dict) -> list[str]:
    """Every check a split's row fails, by name, read off its cells so a stored audit can be
    re-flagged under new thresholds without being re-run.
    """
    out: list[str] = []
    num = {k: _num(v) for k, v in row.items()}

    def over(key: str, bar: float) -> bool:
        return not math.isnan(num.get(key, math.nan)) and num[key] > bar

    def bad(name: str, cond: bool) -> None:
        if cond:
            out.append(name)

    n_items = num.get("n_items", 0.0)
    errors = num.get("item_errors", 0.0)
    frozen = num.get("frozen_from", -1.0)
    tail = num.get("tail_continuations", -1.0)
    answers = num.get("n_answers", 0.0)
    bad("item_errors", over("item_error_frac", MAX_ITEM_ERROR_FRAC))
    bad("item_errors_minor", errors > 0 and not over("item_error_frac", MAX_ITEM_ERROR_FRAC))
    bad("frozen_tail", frozen > 0)
    bad("narrow_tail", not frozen > 0 and 0 < tail < NARROW_TAIL_MAX
        and n_items >= FROZEN_MIN_ITEMS)
    bad("revisit", over("revisit_frac", MAX_REVISIT_FRAC))
    bad("answer_collapsed", 0 < answers <= 2)
    bad("answer_guessable", not 0 < answers <= 2 and over("top1_share", MAX_GUESSABLE_TOP1 - 1e-12))
    bad("prefix_guessable", over("worst_prefix_top1", MAX_GUESSABLE_TOP1 - 1e-12))
    bad("surface_conflict", over("surface_conflict_frac", MAX_SURFACE_CONFLICT_FRAC))
    bad("duplicate_split", over("duplicate_frac", MAX_DUPLICATE_FRAC))
    bad("within_dup_questions", n_items > 0
        and num.get("within_dup_questions", 0.0) / n_items > MAX_WITHIN_DUP_FRAC)
    bad("bridge_leak", over("bridge_leak_frac", MAX_LEAK_FRAC))
    bad("answer_leak", over("answer_leak_frac", MAX_LEAK_FRAC))
    bad("prefix_leak", over("prefix_leak_frac", MAX_LEAK_FRAC))
    bad("sub_question_leak", over("sub_leak_frac", MAX_SUB_LEAK_FRAC))
    bad("repeated_phrase", bool(_text(row.get("repeated_phrase"))))
    bad("template_stale", over("template_differs_frac", MAX_TEMPLATE_DIFF_FRAC))
    bad("unphrased_relation", bool(_text(row.get("unphrased_pids"))))
    bad("vague_relation", bool(_text(row.get("vague_pids"))))
    bad("unaskable_relation", bool(_text(row.get("unaskable_pids"))))
    bad("time_varying", bool(_text(row.get("time_varying_pids"))))
    bad("relation_unknown", "unknown" in _text(row.get("relations_source")))
    bad("shortcut", over("shortcut_share", MAX_SHORTCUT_SHARE - 1e-12))
    bad("head_answer_direct", over("head_answer_direct_frac", MAX_HEAD_ANSWER_DIRECT_FRAC))
    bad("redirect_undercount", over("redirect_undercount_frac", MAX_REDIRECT_ITEM_FRAC))
    has_freq = _flag(row.get("freq_exists"))
    bad("no_freq_table", has_freq is False)
    bad("freq_item_mismatch", num.get("freq_item_mismatch", 0.0) > 0)
    bad("no_freq_meta", has_freq is True and _flag(row.get("meta_exists")) is False)
    agent = _text(row.get("meta_agent"))
    bad("freq_agent", bool(agent) and agent != PAGEVIEWS_AGENT)
    bad("freq_fallback", num.get("meta_fallback_hits", 0.0) > 0)
    bad("uncounted_titles", over("uncounted_frac", MAX_UNCOUNTED_FRAC))
    bad("hop_dir_mismatch", _flag(row.get("hop_dir_ok")) is False)
    return out


def tier(name: str) -> str:
    """Whether a flag marks a split malformed, asks for a look, or only records provenance."""
    return "hard" if name in HARD_FLAGS else "info" if name in INFO_FLAGS else "review"


def reflag(frame: pd.DataFrame) -> pd.DataFrame:
    """A stored audit with its flag columns recomputed under the current thresholds."""
    frame = frame.copy()
    rows = frame.to_dict("records")
    names = [flags(r) if _num(r.get("n_items")) > 0 else ["empty_or_parallel"] for r in rows]
    frame["flags"] = [";".join(f) for f in names]
    frame["hard_flags"] = [";".join(x for x in f if tier(x) == "hard") for f in names]
    frame["review_flags"] = [";".join(x for x in f if tier(x) == "review") for f in names]
    return frame


def cross_split(scans: Sequence[Scan]) -> dict[str, dict]:
    """Per split, the share of its composed questions reading verbatim with another gold anywhere in
    the corpus, the share another split poses with the same gold, and which split shares most.
    """
    live = [s for s in scans if s.questions.size]
    codes = np.concatenate([np.full(s.questions.size, i, dtype="int32")
                            for i, s in enumerate(live)])
    frame = pd.DataFrame({"q": np.concatenate([s.questions for s in live]),
                          "g": np.concatenate([s.golds for s in live]), "split": codes})
    golds = frame.groupby("q").g.nunique()
    frame["conflict"] = frame.q.map(golds).gt(1).to_numpy()
    pairs = frame.drop_duplicates(["q", "g", "split"])
    multi = pairs[pairs.duplicated(["q", "g"], keep=False)]
    dup = multi.groupby("split").size()
    shared = multi.merge(multi, on=["q", "g"])
    shared = shared[shared.split_x != shared.split_y]
    partner = (shared.groupby(["split_x", "split_y"]).size().reset_index(name="n")
               .sort_values("n", ascending=False).drop_duplicates("split_x"))
    partner = partner.set_index("split_x")
    conflict = frame.groupby("split").conflict.mean()
    out = {}
    for i, s in enumerate(live):
        name = s.row["split"]
        out[name] = {"surface_conflict_frac": float(conflict.get(i, 0.0)),
                     "duplicate_frac": float(dup.get(i, 0)) / s.questions.size,
                     "duplicate_of": (live[int(partner.loc[i, "split_y"])].row["split"]
                                      if i in partner.index else "")}
    return out


def pair_table(scans: Sequence[Scan], relations: dict[str, list[str]]) -> pd.DataFrame:
    """Every adjacent relation pair's corpus-wide rate of landing back on the node it left."""
    acc: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
    for s in scans:
        rels = relations.get(s.row["split"], [])
        n = s.row.get("n_items", 0)
        for i, rate in enumerate(s.two_hop_returns):
            if i + 1 < len(rels) and "?" not in (rels[i], rels[i + 1]):
                acc[(rels[i], rels[i + 1])][0] += rate * n
                acc[(rels[i], rels[i + 1])][1] += n
    rows = [{"pair": f"{a}>{b}", "items": int(w), "return_rate": r / w}
            for (a, b), (r, w) in acc.items() if w]
    return pd.DataFrame(rows).sort_values("return_rate", ascending=False)


def discover() -> list[tuple[int, str, str]]:
    """Every whole-pool item file under the hop directories."""
    out = []
    for path in sorted(Path(DATA_DIR).glob("*-hop/*/items.jsonl")):
        hops = int(path.parent.parent.name.removesuffix("-hop"))
        out.append((hops, path.parent.name, str(path)))
    return out


def run(out_dir: Path, workers: int, graph: bool, redirects: Path | None,
        limit: int = 0) -> pd.DataFrame:
    """Scan every split, join the corpus-level checks, flag, and write the audit."""
    global _REDIRECTS
    targets: dict[str, str] = {}
    if redirects is not None:
        table = pd.read_parquet(redirects)
        targets = dict(zip(table.title, table.target, strict=True))
        _REDIRECTS = targets
        print(f"loaded {len(targets):,} redirects", flush=True)
    tasks = discover()
    tasks = tasks[:limit] if limit else tasks
    print(f"scanning {len(tasks)} item files with {workers} workers", flush=True)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        scans = pool.map(scan_split, tasks, chunksize=1)

    live = [s for s in scans if s.row.get("n_items")]
    for split, extra in cross_split(live).items():
        next(s for s in live if s.row["split"] == split).row.update(extra)

    props = relgraph.load_properties()
    _, obj_sigs = relgraph.load_signatures()
    keys = {s.row["split"] for s in live}
    recorded = recorded_relations(keys, Path(DATA_DIR) / "relgraph")
    tokens = token_relations(recorded)
    found = graph_checks(live) if graph else {}
    relations: dict[str, list[str]] = {}
    by_rel: dict[str, list[str]] = defaultdict(list)
    for s in live:
        row, g = s.row, found.get(s.row["split"], {})
        rels, source = resolve_relations(row["split"], row["hops"], g.get("graph_relations", []),
                                         recorded.get(row["split"], set()), tokens)
        relations[row["split"]] = rels
        by_rel[">".join(rels)].append(row["split"])
        flat = [p for r in rels for p in r.split("/")]
        recorded_one = (next(iter(recorded[row["split"]]))
                        if len(recorded.get(row["split"], ())) == 1 else "")
        ladder = any(a == b for a, b in zip(rels, rels[1:], strict=False))
        phrase = "" if ladder else _repeated_phrase(s.sample[0]["question"]) if s.sample else ""
        spans = g.get("spans", [])
        row.update(
            relations=">".join(rels), relations_source=source,
            relations_disagree=bool(recorded_one) and recorded_one != ">".join(rels),
            unaskable_pids=",".join(p for p in flat if relgraph.unaskable((p,))),
            vague_pids=",".join(p for p in flat if p in VAGUE_PIDS),
            time_varying_pids=",".join(sorted({p for p in flat if p in TIME_VARYING_PIDS})),
            unphrased_pids=("" if row["registered"] else
                            ",".join(sorted({p for p in flat
                                             if p != "?" and p not in relgraph.PHRASINGS}))),
            repeated_phrase=phrase,
            template_differs_frac=(math.nan if row["registered"] else
                                   template_differs(s.sample, rels, props, obj_sigs)),
            shortcut_max=float(np.nanmax(spans)) if spans and not all(map(math.isnan, spans))
            else math.nan,
            shortcut_spans=sum(x > SHORTCUT_SPAN_RATE for x in spans if not math.isnan(x)),
            shortcut_share=(sum(x > SHORTCUT_SPAN_RATE for x in spans if not math.isnan(x))
                            / max(1, sum(not math.isnan(x) for x in spans))),
            shortcut_rates="/".join(f"{x:.2f}" for x in spans),
            head_answer_direct_frac=g.get("head_answer", math.nan),
            graph_error=g.get("graph_error", ""),
        )
        if row["registered"]:
            kinds = dict(k.split(":") for k in row["error_kinds"].split(";") if k)
            row["template_differs_frac"] = int(kinds.get("template_mismatch", 0)) / row["n_items"]
        if targets and s.redirected:
            row["redirect_pv_ratio"] = redirect_pv_ratio(s.redirected[:200], targets)
    for s in live:
        twins = [k for k in by_rel[s.row["relations"]] if k != s.row["split"]]
        s.row["same_relations_as"] = ",".join(twins) if "?" not in s.row["relations"] else ""

    pairs = pair_table(live, relations)
    worst = dict(zip(pairs.pair, pairs.return_rate, strict=True))
    for s in live:
        rels = relations[s.row["split"]]
        rates = [(worst.get(f"{a}>{b}", math.nan), f"{a}>{b}")
                 for a, b in zip(rels, rels[1:], strict=False)]
        rates = [r for r in rates if not math.isnan(r[0])]
        s.row["worst_pair"], s.row["worst_pair_return"] = (
            (max(rates)[1], max(rates)[0]) if rates else ("", math.nan))

    frame = reflag(pd.DataFrame([s.row for s in scans]).sort_values(["hops", "split"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / AUDIT_CSV, index=False)
    pairs.to_csv(out_dir / PAIRS_CSV, index=False)
    thresholds = {k: v for k, v in globals().items()
                  if k.isupper() and isinstance(v, (int, float)) and not isinstance(v, bool)}
    (out_dir / "audit.meta.json").write_text(json.dumps({
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "item_files": len(tasks), "graph": graph, "endpoint": WDQS_ENUM_URL if graph else "",
        "redirects": str(redirects or ""), "thresholds": thresholds,
        "max_top1_answer_share": MAX_TOP1_ANSWER_SHARE, "min_answer_entropy": MIN_ANSWER_ENTROPY,
        "vague_pids": sorted(VAGUE_PIDS), "time_varying_pids": sorted(TIME_VARYING_PIDS),
        "hard_flags": sorted(HARD_FLAGS), "info_flags": sorted(INFO_FLAGS),
        "pageview_agent": PAGEVIEWS_AGENT,
    }, indent=2), encoding="utf-8")
    print(f"wrote {out_dir / AUDIT_CSV} ({len(frame)} rows) and {out_dir / PAIRS_CSV}", flush=True)
    return frame


def census_scope(frame: pd.DataFrame, min_items: int = CENSUS_MIN_ITEMS) -> pd.DataFrame:
    """The splits the prefix census and the eval designs draw from, with a freq table."""
    has_freq = frame.freq_exists.map(lambda x: _flag(x) is True)
    return frame[(frame.n_items >= min_items) & has_freq]


def summarize(frame: pd.DataFrame) -> str:
    """How many splits and items each check flags, per hop, over the census scope."""
    live = census_scope(frame)
    hard = live.hard_flags.fillna("").ne("")
    names = sorted({f for fl in live["flags"].fillna("") for f in fl.split(";") if f},
                   key=lambda n: ("hard review info".split().index(tier(n)), n))
    lines = [f"{len(live)} census splits, {int(live.n_items.sum()):,} items; "
             f"{int(hard.sum())} carry a hard flag ({int(live[hard].n_items.sum()):,} items)", "",
             f"{'flag':24s} {'tier':6s} {'splits':>7s} {'items':>11s}  per hop 2..12"]
    for name in names:
        hit = live[live["flags"].fillna("").str.split(";").map(lambda fl, n=name: n in fl)]
        per_hop = "/".join(str(int((hit.hops == h).sum())) for h in range(2, 13))
        lines.append(f"{name:24s} {tier(name):6s} {len(hit):7d} {int(hit.n_items.sum()):11,d}  "
                     f"{per_hop}")
    return "\n".join(lines)


# --- the deletion plan: what each flagged split would have done to it, never done here --------
# Hard flags a split cannot be repaired from, so the plan deletes it whole.
DELETE_FLAGS: frozenset[str] = frozenset({
    "frozen_tail", "answer_collapsed", "vague_relation", "unaskable_relation", "item_errors",
})
PLAN_CSV = "deletion_plan.csv"


def plan_actions(frame: pd.DataFrame) -> pd.DataFrame:
    """One proposed action per split with items — `delete`, `drop_items`, `rebuild_freq`,
    `decide` or `keep` — with the flags behind it, keeping the larger of each duplicate pair.
    """
    live = frame[frame.n_items > 0].copy()
    hard = live.hard_flags.fillna("").str.split(";").map(lambda fl: {f for f in fl if f})
    action, reasons = {}, {}
    for split, fl in zip(live.split, hard, strict=True):
        reasons[split] = ";".join(sorted(fl))
        if fl & DELETE_FLAGS:
            action[split] = "delete"
        elif "surface_conflict" in fl:
            action[split] = "drop_items"
        elif fl & {"no_freq_table", "freq_item_mismatch"}:
            action[split] = "rebuild_freq"
        elif "revisit" in fl:
            action[split] = "decide"
        else:
            action[split] = "keep"
    size = dict(zip(live.split, live.n_items, strict=True))
    twin = dict(zip(live.split, live.duplicate_of.fillna(""), strict=True))
    for split, fl in zip(live.split, hard, strict=True):
        other = twin[split]
        if "duplicate_split" not in fl or not other or action[split] == "delete":
            continue
        # The smaller twin goes, a tie broken by name so exactly one of the pair is removed.
        if action.get(other) != "delete" and (size[split], split) < (size.get(other, 0), other):
            action[split] = "delete"
            reasons[split] += f";twin_of:{other}"
    live["action"] = live.split.map(action)
    live["reasons"] = live.split.map(reasons)
    live["census"] = live.index.isin(census_scope(live).index)
    cols = ["split", "hops", "n_items", "census", "action", "reasons", "revisit_frac",
            "n_answers", "top1_share", "suffix_images", "duplicate_of", "relations"]
    return live[[c for c in cols if c in live]].sort_values(["action", "hops", "split"])


def designs_touching(splits: set[str], root: Path) -> pd.DataFrame:
    """How many items of each live eval design come from one of `splits`, archives excluded."""
    rows = []
    for path in sorted(root.glob("**/items.csv")):
        if any(part.startswith("archive") for part in path.parts):
            continue
        cols = [c for c in pd.read_csv(path, nrows=0).columns if c in ("split", "source_split")]
        if not cols:
            continue
        frame = pd.read_csv(path, usecols=cols)
        hit = frame[cols].isin(splits).any(axis=1)
        if hit.any():
            rows.append({"design": str(path.parent.relative_to(root)), "items": len(frame),
                         "affected": int(hit.sum())})
    return pd.DataFrame(rows, columns=["design", "items", "affected"])


def summarize_plan(plan: pd.DataFrame, designs: pd.DataFrame) -> str:
    """The plan's actions per hop over the census scope, and the eval designs they would touch."""
    census = plan[plan.census]
    lines = [f"{'action':14s} {'splits':>7s} {'items':>11s}   census splits per hop 2..12"]
    for act in ["delete", "drop_items", "rebuild_freq", "decide", "keep"]:
        part = census[census.action == act]
        per_hop = "/".join(str(int((part.hops == h).sum())) for h in range(2, 13))
        lines.append(f"{act:14s} {len(part):7d} {int(part.n_items.sum()):11,d}   {per_hop}")
    small = plan[~plan.census & (plan.action == "delete")]
    lines.append(f"\noutside the census scope: {len(small)} more splits to delete "
                 f"({int(small.n_items.sum()):,} items)")
    if len(designs):
        lines.append("\neval designs with items from a split the plan deletes:")
        lines += [f"  {r.design}: {r.affected} of {r.items}" for r in designs.itertuples()]
    return "\n".join(lines)


# --- applying a signed-off plan: archive, never remove -----------------------------------------
# A file written this recently may still be mid-build by another job, so it is left alone.
FRESH_S = 600


def removed_root(stamp: str, root: Path | None = None) -> Path:
    """Where a deleted split's whole directory is moved, out of reach of every `*-hop/*` glob."""
    return audit_dir(root=root) / f"removed-{stamp}"


def archive_file(path: Path, stamp: str) -> None:
    """A gzipped copy beside a file about to be rewritten, the `.pre-zerodrop-*` precedent."""
    if path.exists():
        with path.open("rb") as src, gzip.open(f"{path}.pre-audit-{stamp}.gz", "wb") as dst:
            dst.write(src.read())


def conflicting_items(splits: set[str], tasks: Sequence[tuple[int, str, str]]) -> dict[str, set]:
    """Per split in `splits`, the items whose composed question reads with another gold anywhere."""
    golds: dict[int, set[int]] = defaultdict(set)
    mine: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for _, split, path in tasks:
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            raw = json.loads(line)
            q = question_hash(raw.get("question") or "")
            golds[q].add(question_hash(node_key(item_nodes(raw)[-1])))
            if split in splits:
                mine[split].append((raw["item_id"], q))
    return {s: {iid for iid, q in rows if len(golds[q]) > 1} for s, rows in mine.items()}


def revisiting_items(path: Path) -> set[str]:
    """The items of one item file whose chain returns to a node it already visited."""
    out = set()
    for line in open(path, encoding="utf-8"):
        if line.strip():
            raw = json.loads(line)
            if first_revisit([nd.get("qid") for nd in item_nodes(raw)]) >= 0:
                out.add(raw["item_id"])
    return out


def rewrite_pool(pool: Path, gone: set[str], stamp: str) -> tuple[int, int]:
    """Drop `gone` from every item file and freq table in one pool directory, archiving first, and
    return (items before, items after) of the whole-pool file.
    """
    before = after = 0
    for items in sorted(pool.glob("items*.jsonl")):
        lines = [ln for ln in open(items, encoding="utf-8") if ln.strip()]
        kept = [ln for ln in lines if json.loads(ln)["item_id"] not in gone]
        if items.name == "items.jsonl":
            before, after = len(lines), len(kept)
        if len(kept) == len(lines):
            continue
        archive_file(items, stamp)
        tmp = items.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(kept), encoding="utf-8")
        tmp.replace(items)
    for table in sorted(pool.glob("freq_table*.csv")) + sorted(pool.glob("freq_table*.parquet")):
        if ".pre-" in table.name or ".stale" in table.name:
            continue
        frame = (pd.read_csv(table, dtype=str, keep_default_na=False) if table.suffix == ".csv"
                 else pd.read_parquet(table))
        keep = ~frame.item_id.isin(gone)
        if keep.all():
            continue
        archive_file(table, stamp)
        if table.suffix == ".csv":
            frame[keep].to_csv(table, index=False)
        else:
            frame[keep].to_parquet(table)
        meta = table.with_suffix(".meta.json")
        if table.suffix == ".csv" and meta.exists():
            archive_file(meta, stamp)
            info = json.loads(meta.read_text())
            info["rows"] = int(keep.sum())
            info["dropped_audit_rows"] = info.get("dropped_audit_rows", 0) + int((~keep).sum())
            info["audit_drop"] = stamp
            meta.write_text(json.dumps(info, indent=2) + "\n")
    return before, after


def apply_plan(plan: pd.DataFrame, stamp: str, dry: bool, root: Path | None = None) -> pd.DataFrame:
    """Archive every `delete` split, drop every revisiting item corpus-wide and every conflicting
    item of a `drop_items` split, then archive any split left empty, logging one row per split.
    """
    import time

    tasks = {split: (hops, split, path) for hops, split, path in discover()}
    action = dict(zip(plan.split, plan.action, strict=True))
    conflicts = conflicting_items({s for s, a in action.items() if a == "drop_items"},
                                  list(tasks.values()))
    log = []
    for split, (hops, _, path) in sorted(tasks.items()):
        pool = Path(path).parent
        act = action.get(split)
        if act is None:
            continue
        if time.time() - Path(path).stat().st_mtime < FRESH_S:
            log.append({"split": split, "hops": hops, "action": "skipped_fresh"})
            continue
        if act == "delete":
            log.append({"split": split, "hops": hops, "action": "archived_dir"})
            if not dry:
                dest = removed_root(stamp, root) / pool.parent.name / pool.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                pool.rename(dest)
            continue
        gone = revisiting_items(Path(path)) | conflicts.get(split, set())
        if not gone:
            continue
        n = sum(1 for ln in open(path, encoding="utf-8") if ln.strip())
        row = {"split": split, "hops": hops, "action": "dropped_items", "before": n,
               "dropped": len(gone & {json.loads(ln)["item_id"]
                                      for ln in open(path, encoding="utf-8") if ln.strip()}),
               "conflicts": len(conflicts.get(split, set()))}
        if not dry:
            before, after = rewrite_pool(pool, gone, stamp)
            row.update(before=before, dropped=before - after)
            if after == 0:
                dest = removed_root(stamp, root) / pool.parent.name / pool.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                pool.rename(dest)
                row["action"] = "dropped_items+archived_empty"
        elif row["dropped"] == n:
            row["action"] = "dropped_items+archived_empty"
        log.append(row)
    return pd.DataFrame(log)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="audit every built split and write audit.csv")
    r.add_argument("--out", type=Path, default=None)
    r.add_argument("--workers", type=int, default=32)
    r.add_argument("--no-graph", action="store_true", help="skip the checks that query QLever")
    r.add_argument("--redirects", type=Path, default=None,
                   help="redirect table from `redirects` (default: <out>/redirects.parquet if any)")
    r.add_argument("--limit", type=int, default=0, help="audit only the first N item files")
    b = sub.add_parser("redirects", help="build the enwiki redirect table from the page dumps")
    b.add_argument("--dump-dir", type=Path, required=True)
    b.add_argument("--out", type=Path, default=None)
    s = sub.add_parser("summary", help="print what a finished audit flags")
    s.add_argument("--out", type=Path, default=None)
    pl = sub.add_parser("plan", help="write the proposed action per split; deletes nothing")
    pl.add_argument("--out", type=Path, default=None)
    ap_ = sub.add_parser("apply", help="carry out a signed-off plan; a dry run unless --apply")
    ap_.add_argument("--out", type=Path, default=None)
    ap_.add_argument("--apply", action="store_true", help="actually archive and rewrite files")
    args = ap.parse_args()
    out = args.out or audit_dir(create=True)
    if args.cmd == "apply":
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        log = apply_plan(pd.read_csv(out / PLAN_CSV), stamp, dry=not args.apply)
        name = f"apply-{stamp}{'' if args.apply else '-dry'}.csv"
        log.to_csv(out / name, index=False)
        counts = log.action.value_counts().to_dict()
        dropped = int(log.get("dropped", pd.Series(dtype=float)).fillna(0).sum())
        verb = "applied" if args.apply else "dry run, nothing changed"
        print(f"{verb}: {counts}; {dropped:,} items dropped; log {out / name}")
        return
    if args.cmd == "plan":
        plan = plan_actions(reflag(pd.read_csv(out / AUDIT_CSV)))
        plan.to_csv(out / PLAN_CSV, index=False)
        gone = set(plan[plan.action == "delete"].split)
        designs = designs_touching(gone, Path(DATA_DIR) / "eval_runs" / "designs")
        print(summarize_plan(plan, designs))
        print(f"\nwrote {out / PLAN_CSV}; nothing was deleted")
        return
    if args.cmd == "redirects":
        build_redirects(args.dump_dir, args.out or audit_dir(create=True) / REDIRECTS_PARQUET)
        return
    if args.cmd == "run":
        table = args.redirects or (out / REDIRECTS_PARQUET)
        frame = run(out, args.workers, not args.no_graph, table if table.exists() else None,
                    args.limit)
    else:
        frame = reflag(pd.read_csv(out / AUDIT_CSV))
    print(summarize(frame))


if __name__ == "__main__":
    main()
