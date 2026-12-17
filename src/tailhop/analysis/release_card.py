"""The TailHop dataset card, rendered from a release build's stats."""

from __future__ import annotations


def _configs(stats: dict) -> str:
    """The card's YAML `configs` block, one corpus split per question depth."""
    lines = ["configs:", "- config_name: eval", "  default: true", "  data_files:",
             "  - split: test", "    path: eval/test.parquet", "- config_name: corpus",
             "  data_files:"]
    for d in sorted(int(k) for k in stats["corpus_by_depth"]):
        lines += [f"  - split: depth{d}", f"    path: corpus/depth{d:02d}-*.parquet"]
    return "\n".join(lines)


def _table(counts: dict, label: str) -> str:
    """A two-column markdown table of counts keyed by hop or depth."""
    rows = [f"| {label} | rows |", "|---:|---:|"]
    rows += [f"| {k} | {int(v):,} |" for k, v in sorted(counts.items(), key=lambda kv: int(kv[0]))]
    return "\n".join(rows)


def _grid(cells: dict) -> str:
    """The eval set's hops x decade question counts as a markdown grid."""
    parsed = {tuple(map(int, k.split("x"))): v for k, v in cells.items()}
    hops = sorted({h for h, _ in parsed})
    decades = sorted({d for _, d in parsed})
    head = "| hops | " + " | ".join(f"10^{d}–10^{d + 1}" for d in decades) + " |"
    rule = "|---:|" + "---:|" * len(decades)
    body = ["| " + str(h) + " | " + " | ".join(str(parsed.get((h, d), "–")) for d in decades)
            + " |" for h in hops]
    return "\n".join([head, rule, *body])


def _overview(stats: dict) -> str:
    """The table naming each config, its row count and what it holds."""
    rows = [("`eval` (default)", stats["eval_questions"],
             "the evaluation set: up to 250 questions per hops × popularity-decade cell"),
            ("`corpus`", stats["corpus_questions"],
             "every distinct question at every depth 2–12, truncations of deeper chains included")]
    lines = ["| config | rows | what it is |", "|---|---:|---|"]
    return "\n".join(lines + [f"| {c} | {n:,} | {w} |" for c, n, w in rows])


def card(stats: dict) -> str:
    """The full README.md for the Hub repo."""
    return f"""---
license: cc-by-4.0
language:
- en
pretty_name: TailHop
task_categories:
- question-answering
tags:
- multi-hop
- long-tail
- compositional-reasoning
- knowledge-probing
- wikidata
size_categories:
- 1M<n<10M
{_configs(stats)}
---

# TailHop

TailHop is a benchmark of **long-tail, multi-hop factual questions**: 2- to 12-hop questions
composed from Wikidata relation chains, each annotated with how popular every entity on the
chain is. It is built to separate *not knowing a fact* from *failing to compose facts one does
know*, and to measure both across five orders of magnitude of entity popularity.

Every question is templated over a chain of Wikidata relations, for example

> *In what year was the school founded where the author of Memoir of a Roadie studied?*
> (work → author → alma mater → inception = **1969**)

and every chain is also asked at every shorter depth ("Where did the author of Memoir of a
Roadie study?"). Each evaluation question also ships with its one-hop **sub-questions** ("Who
was the author of Memoir of a Roadie?", ...), the Wikidata QID of every node, and each node's
English Wikipedia pageviews.

## Configurations

{_overview(stats)}

```python
from datasets import load_dataset

test = load_dataset("jhu-clsp/tailhop", "eval", split="test")
deep = load_dataset("jhu-clsp/tailhop", "corpus", split="depth8")
```

### `eval`

The questions evaluated in the accompanying paper. Each cell of the hops (2–12) × decade grid
holds up to 250 questions drawn from `corpus`; decade `k` means `pv_geomean` lies in
`[10^k, 10^(k+1))`. The 10^7–10^8 decade is empty at 9–12 hops: no clean chain that deep keeps
every node that famous.

{_grid(stats['eval_cells'])}

| field | meaning |
|---|---|
| `question_id` | 16-hex id; the same id as the question's `corpus` row |
| `hops`, `decade`, `pv_geomean` | depth, popularity decade and whole-path popularity (see below) |
| `question` | the composed question |
| `answers` | the gold: the answer's Wikidata label (or the year, for a date) |
| `answer_aliases` | other accepted names: Wikidata aliases and Wikipedia redirects (see Scoring) |
| `answer_qid` | Wikidata QID of the answer (null for a year or other literal) |
| `chain` | the relation chain the question was asked over, named by its node types |
| `native` | false when the question is a truncation of a deeper chain's item |
| `source_item_id` | the built item the question was read from: `{{chain}}-{{head QID}}` |
| `nodes` | every node on the chain: `name`, `qid`, `wiki_title`, `aliases`, `pageviews` |
| `sub_questions` | one single-hop question per hop, in order |
| `prompt` | the exact four-shot closed-book prompt used in the paper |
| `gold_conflict` | another built item renders this exact text with a different answer |

### `corpus`

Every distinct question, one Hub split per depth (`depth2` … `depth12`). A built N-hop chain
item poses a question at every depth 2..N: its truncations to 2..N−1 hops (`native` false) and
the full composed question (`native` true). A question that several chains or items render
identically is kept once, so a shallow question shared by many deeper chains appears once.

{_table(stats['corpus_by_depth'], 'depth')}

| field | meaning |
|---|---|
| `question_id` | 16-hex id of the question text |
| `depth` | number of hops in this question |
| `question`, `answer` | the question and its gold label |
| `answer_qid` | the gold's Wikidata QID (null for a year or other literal) |
| `chain` | this question's own relation chain (a truncation has a shorter chain than its source) |
| `native` | true for a full composed question, false for a truncation of a deeper chain |
| `pv_geomean`, `decade` | popularity over this question's own nodes 0..depth (see below) |
| `source_item_id` | the built item it was read from: `{{chain}}-{{head QID}}` |
| `gold_conflict` | as in `eval` |

Built items whose head entity has zero pageviews in the window are excluded. The corpus was built
from {stats['built_items']:,} chain items over {stats['chains']:,} relation chains.

## The popularity axis

Each entity node carries its **English Wikipedia pageviews summed over {stats['window'][:4]}-01
to {stats['window'][7:11]}-{stats['window'][11:]}** (agents `user` + `automated`, from the Wikimedia
monthly `pageview_complete` dumps). A literal node (a year) has none.

`pv_geomean` is the geometric mean of a chain's node pageviews, each floored at 1:
`10 ** mean(log10(max(pv_i, 1)))`. It weights every hop equally, so it reflects how rare the
*whole* chain is rather than its single rarest node. `decade = floor(log10(pv_geomean))`.
`eval` includes per-node pageviews, so any other aggregate (minimum, any generalized mean) can be
recomputed there.

## Construction

Chains were enumerated against a full local index of the Wikidata truthy dump (August 2026),
restricted to entities with an English Wikipedia article. Pools were enumerated in full rather
than by `LIMIT` (Wikidata QID order correlates with fame, so a truncated scan samples only the
head). Construction screens, applied at build time, drop:

- heads whose true out-degree at any hop exceeds one (every hop has a single gold);
- vacuous hops and items that revisit an earlier node anywhere on the chain;
- eponymous heads that name their own bridge (*Burgers' equation* → Jan Burgers);
- rendered questions with two different golds (e.g. two same-titled films; heads are
  disambiguated with a release year where needed);
- relations that are multi-valued by definition (has part, relative, award received) or cannot
  be asked in English;
- chains whose answers collapse onto a handful of values or whose tail is frozen.

A corpus-wide audit then removed splits failing any of these checks across splits (duplicates,
surface conflicts between splits).

## Scoring

The paper scores a response as correct when, after NFKC normalization, lower-casing and
stripping punctuation and the articles *a/an/the* (SQuAD-style), an `answers` string appears
in the model's final answer line as whole words (a trailing plural *s* allowed; a second pass
also splits hyphenated and possessive forms into words). An `answer_aliases` string counts the
same way, but only when the answer is at most three words longer than the alias, so that a
long answer that merely mentions a common alias ("the US dollar, not the euro") is not
credited. Aliases the question itself or another node on the chain uses are left out, as are
lower-case and two-letter ones. `tailhop.eval.scoring.is_correct(answer, answers,
answer_aliases)` is the reference implementation. Report accuracy per hops × decade cell;
pooled numbers mix depth and popularity.

The **compositional penalty** for an item is `acc(composed) − ∏_k acc(sub_question_k)`: it
separates failing to compose from not knowing the hops. `eval` carries the sub-questions
needed to compute it.

## Caveats

- **Conflicting golds.** {stats['question_texts_with_conflicting_golds']:,} rendered question
  texts are answered differently by two items in different chains: two entities share a label
  (*The Tortured Poets Department*), or a relation that is single-valued inside one chain is not
  across chains (a person with two children). They are flagged `gold_conflict` rather than
  removed: {stats['corpus_gold_conflicts']:,} corpus questions and
  {stats['eval_gold_conflicts']} eval questions. The eval questions keep the gold they were
  scored against; exclude flagged rows for a strict evaluation.
- Aliases come from Wikidata and enwiki redirects and occasionally name something broader
  (`County Dublin` lists `Dublin`); a strict scorer may want `answers` only.
- **Corrected labels.** Two entities carried a wrong English label in the Wikidata dump the
  chains were built from: Q165983 is *Bayezid II* (labelled "Selim i") and Q2618516 is
  *George VI of Imereti* (labelled "George VII of Imereti"). Answers and node names use the
  correct labels, but question texts keep the wording they were rendered and evaluated with, so
  a few questions and sub-questions still name these heads by the wrong label (3 in `eval`).
- Some answer spaces are concentrated (a capital or a country recurs often), so a small cell can
  have a non-trivial guessing floor; compare against the per-cell answer distribution.
- Pageviews measure English Wikipedia attention over a fixed window, not pretraining frequency.
  Automated traffic rose on rare pages in 2025, which compresses the extreme tail slightly.
- Questions are templated: surfaces are uniform within a chain by design, so phrasing does not
  vary with popularity.

## License

CC BY 4.0. Built from Wikidata (CC0) and Wikimedia pageview dumps (CC0).

## Citation

```bibtex
@misc{{brownrigg2026tailhop,
  title  = {{Can More Reasoning Overcome Long-Tail Knowledge Gaps?}},
  author = {{Brownrigg, Matthew and Uzuno{{\\u{{g}}}}lu, Arda and Khashabi, Daniel}},
  year   = {{2026}},
  url    = {{https://huggingface.co/datasets/jhu-clsp/tailhop}}
}}
```
"""
