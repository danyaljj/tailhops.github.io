"""The other names each evaluated answer may be given by, vetted per question (see CLAUDE.md)."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pandas as pd

from comptail.analysis.evalset import DESIGN, FILL
from comptail.config import DATA_DIR
from comptail.data.sparql import wikidata_names
from comptail.eval.scoring import is_correct, names, normalize_answer

ALIAS_DIR = DATA_DIR / "aliases"
NAMES = ALIAS_DIR / "wikidata_names.json"
ACCEPTED = ALIAS_DIR / "accepted.json"
REDIRECTS = DATA_DIR / "audit/redirects.parquet"
LADDER = DATA_DIR / "eval_runs/designs/comparison250/prefix/seed0"
LADDER_RUNS = ("native_hop10_ladder", "native_hop10_ladder_fill")
SINGLE_HOPS = LADDER / "native_hop10_ladder_hops"
# Shorter names, once normalized, are initials and abbreviations too easily matched by chance.
MIN_CHARS = 3
# Entities whose English label was wrong in the dump the chains were built from (see CLAUDE.md).
LABEL_FIXES = {"Q165983": "Bayezid II", "Q2618516": "George VI of Imereti"}
# Vandalism in the live Wikidata names fetched on 2026-12-11, never a name of the entity.
VANDALISM = {"Sophie Rain", "Padre y esposo Coughlan", "Señor Coughlan"}


@dataclass(frozen=True)
class Question:
    """One asked question, with its answer's entity and the names of every other chain node."""

    id: str
    text: str
    golds: tuple[str, ...]
    answer_qid: str | None
    answer_title: str | None
    others: tuple[str, ...]


def items_under(root: Path) -> dict[str, dict]:
    """Every item stored under a design's `data/` tree, by item id."""
    items = {}
    for path in root.glob("data/*-hop/*/items.jsonl"):
        for line in path.open(encoding="utf-8"):
            if line.strip():
                item = json.loads(line)
                # A legacy two-hop item names its nodes head, bridge and answer.
                if "nodes" not in item:
                    item["nodes"] = [item["head"], item["bridge"], item["answer"]]
                items[item["item_id"]] = item
    return items


def ask(p: dict, chain: list[dict], depth: int) -> Question:
    """The prompt's question, whose answer is node `depth` of `chain`, checked against its gold."""
    answer = chain[depth]
    gold = normalize_answer(p["golds"][0])
    assert gold == normalize_answer(answer["name"]), (p["item_id"], gold, answer["name"])
    fixed = LABEL_FIXES.get(answer.get("qid") or "")
    return Question(p["item_id"], p["question"], (fixed,) if fixed else tuple(p["golds"]),
                    answer.get("qid"),
                    answer.get("wiki_title"),
                    tuple(n["name"] for i, n in enumerate(chain) if i != depth))


def questions() -> Iterator[Question]:
    """Every question the paper scores: the evaluation set, and the ladder's prefixes and hops."""
    for design in (DESIGN, FILL):
        items = items_under(design)
        for line in (design / "native/prompts.jsonl").open(encoding="utf-8"):
            p = json.loads(line)
            nodes = items[p["item_id"]]["nodes"]
            yield ask(p, nodes, len(nodes) - 1)
    parents = items_under(LADDER) | {k: v for run in LADDER_RUNS
                                     for k, v in items_under(LADDER / run).items()}
    for run in LADDER_RUNS:
        for line in (LADDER / run / "prompts.jsonl").open(encoding="utf-8"):
            p = json.loads(line)
            nodes = parents[p["parent_item_id"]]["nodes"]
            yield ask(p, nodes, p["hops"])
    hop_of = pd.read_csv(SINGLE_HOPS / "hop_map.csv").drop_duplicates("question_id")
    hop_of = hop_of.set_index("question_id")
    for line in (SINGLE_HOPS / "prompts.jsonl").open(encoding="utf-8"):
        p = json.loads(line)
        h = hop_of.loc[p["item_id"]]
        nodes = parents[h.parent_item_id]["nodes"]
        yield ask(p, nodes, int(h.hop))


def words_in(name: str, text: str) -> bool:
    """Whether a name appears in a text as whole words, once both are normalized."""
    return re.search(rf"(?<!\w){re.escape(normalize_answer(name))}(?!\w)",
                     normalize_answer(text)) is not None


def usable(alias: str, q: Question) -> bool:
    """A proper name that is long enough, absent from the question, and no other node's name."""
    if not alias or len(normalize_answer(alias)) < MIN_CHARS or not alias[0].isupper():
        return False
    if words_in(alias, q.text):
        return False
    return normalize_answer(alias) not in {normalize_answer(n) for n in q.others}


def load_names() -> dict[str, dict]:
    """The fetched Wikidata names per entity, with known vandalism removed."""
    names = json.loads(NAMES.read_text())
    for entry in names.values():
        if entry.get("label") in VANDALISM:
            entry["label"] = None
        entry["aliases"] = [a for a in entry.get("aliases", []) if a not in VANDALISM]
    return names


def vetted(q: Question, names: dict[str, dict], redirects: dict[str, list[str]]) -> list[str]:
    """The answer's Wikidata label, aliases and enwiki redirects that this question allows."""
    found = names.get(q.answer_qid or "", {})
    candidates = [found.get("label") or "", *found.get("aliases", []),
                  *redirects.get(q.answer_title or "", [])]
    seen = {normalize_answer(g) for g in q.golds}
    out = []
    for alias in candidates:
        key = normalize_answer(alias)
        if key not in seen and usable(alias, q):
            seen.add(key)
            out.append(alias)
    return out


def build(fetch: bool) -> None:
    """Write every question's vetted aliases, fetching any answer entity not yet cached."""
    qs = list(questions())
    qids = {q.answer_qid for q in qs if q.answer_qid}
    if fetch:
        wikidata_names(qids, cache=NAMES)
    names = load_names()
    missing = qids - set(names)
    if missing:
        raise SystemExit(f"{len(missing)} answer entities have no fetched names")
    titles = {q.answer_title for q in qs if q.answer_title}
    table = pd.read_parquet(REDIRECTS, columns=["title", "target"])
    redirects = table[table.target.isin(titles)].groupby("target").title.apply(list).to_dict()
    table_out: dict[str, dict] = {}
    for q in qs:
        entry = {"golds": list(q.golds), "aliases": vetted(q, names, redirects)}
        if table_out.setdefault(q.id, entry) != entry:
            raise SystemExit(f"{q.id} is asked twice with different answers")
    ACCEPTED.write_text(json.dumps(table_out, ensure_ascii=False, indent=0, sort_keys=True))
    with_alias = sum(bool(e["aliases"]) for e in table_out.values())
    print(f"{len(table_out):,} questions, {with_alias:,} with an alias,"
          f" {len(qids):,} answer entities -> {ACCEPTED}")


@cache
def accepted() -> dict[str, dict]:
    """Each scored question's gold labels and vetted aliases, by item id."""
    return json.loads(ACCEPTED.read_text())


def score(item_id: str, answer: str | None) -> bool:
    """Whether an answer is right by the paper's rule, failing for a question the table lacks."""
    entry = accepted()[item_id]
    return answer is not None and is_correct(answer, entry["golds"], entry["aliases"])


def seen_in(item_id: str, text: str) -> bool:
    """Whether a text, such as search snippets, names the gold or a vetted alias at any length."""
    entry = accepted()[item_id]
    return names(text, [*entry["golds"], *entry["aliases"]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--no-fetch", action="store_true",
                        help="use only the names already cached, without the Wikidata API")
    args = parser.parse_args()
    build(fetch=not args.no_fetch)


if __name__ == "__main__":
    main()

