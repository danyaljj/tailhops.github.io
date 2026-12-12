"""Build the JSON data the TailHop project page in `site/` reads, from the release and the runs."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from comptail.analysis.evalset import DESIGN, FILL, run_files
from comptail.analysis.golds import seen_in
from comptail.config import ROOT
from comptail.figures.effort import answer_after_examples
from comptail.figures.ladder import FILL as LADDER_FILL
from comptail.figures.ladder import FIRST as LADDER_FIRST
from comptail.figures.ladder import SINGLE_HOPS
from comptail.figures.open_book import REUSED_NONE, gold_seen, open_book
from comptail.figures.open_book import RUNS as OPEN_RUNS
from comptail.figures.runs import read_jsonl, rescored

RELEASE = Path("/archive/mbrownr1/comptail/tailhop")
SITE = ROOT / "site"

# Each entry is (key, label, run directories under a design, effort levels in order).
MODELS = [
    ("qwen", "Qwen3.8-27B", ["native"], ["none", "low", "medium", "xhigh"]),
    ("gptoss", "gpt-oss-20b", ["native_openai-gpt-oss-20b", "native_openai-gpt-oss-20b/none"],
     ["none", "low", "medium", "high"]),
    ("glimmer", "Muse-Glimmer-30B",
     ["native_meta-models-muse-glimmer-30b", "native_meta-models-muse-glimmer-30b/none"],
     ["none", "low", "medium", "high", "xhigh"]),
    ("astra", "GPT-6-Astra", ["gateway_gpt-6-astra", "gateway_gpt-6-astra_max"],
     ["low", "medium", "high", "max"]),
]
OPEN_KEY = "qwen_open"
ANSWER_CHARS = 140
QUOTE_CHARS = 420
OUTCOMES = ("right", "wrong", "declined", "none")

# A heuristic for a response that declines rather than answers, checked only on wrong answers.
DECLINE = re.compile(
    r"\b(unknown|not sure|don'?t know|do not know|unable|cannot|can'?t|no reliable|not able|"
    r"not confident|insufficient|not enough information|no (clear|known|valid|single|definitive|"
    r"widely)|does not (exist|appear)|doesn'?t (exist|appear)|not a recognized|false premise|"
    r"nonsensical|logical (error|impossibility)|no such|unclear|ambiguous|i'?m not aware|"
    r"unanswerable|cannot be determined|nothing)\b", re.I)


def release_eval() -> pd.DataFrame:
    """The released eval split, one row per question, indexed by question_id."""
    return pd.read_parquet(RELEASE / "eval/test.parquet").set_index("question_id")


def outcome(answer: str | None, correct: bool) -> str:
    """One of right, wrong, declined or none (no answer came out) for a scored response."""
    if correct:
        return "right"
    if answer is None:
        return "none"
    return "declined" if DECLINE.search(answer) else "wrong"


def closed_rows(model: str, runs: list[str], prompts: dict, keep: set[str]) -> list[dict]:
    """A model's closed-book responses on the eval set, scored as the paper scores them."""
    paths = [p for run in runs for p in run_files(run, "results*.jsonl")]
    out, seen = [], set()
    for path in paths:
        for r in read_jsonl(path):
            if r["item_id"] not in keep or (r["item_id"], r["effort"]) in seen:
                continue
            seen.add((r["item_id"], r["effort"]))
            answer = r.get("answer")
            # Glimmer and gpt-oss sometimes re-answer the few-shot examples before the real one.
            if model in ("gptoss", "glimmer") and r["answer_complete"]:
                question = prompts[r["item_id"]]["question"].lower()
                answer = answer_after_examples(r, question) or answer
            correct = rescored(r, answer)
            if not r["answer_complete"] or not (answer or "").strip():
                answer = None
            out.append({"id": r["item_id"], "effort": r["effort"], "answer": answer,
                        "correct": correct, "tokens": r.get("reasoning_tokens") or 0,
                        "text": r.get("text") or ""})
    return out


def open_rows(keep: set[str]) -> list[dict]:
    """Qwen's open-book responses on the paper's open-book subset, last attempt winning."""
    scored = open_book()
    wanted = {(r.item_id, r.effort): bool(r.correct) for r in scored.itertuples()}
    raw = {}
    paths = [run / REUSED_NONE for run in OPEN_RUNS if (run / REUSED_NONE).exists()]
    paths += sorted(p for run in OPEN_RUNS for p in run.glob("results-*.jsonl"))
    for path in paths:
        for r in read_jsonl(path):
            if (r["item_id"], r["effort"]) in wanted:
                raw[(r["item_id"], r["effort"])] = r
    out = []
    for key, r in raw.items():
        text = (r.get("answer") or "").strip()
        answer = r["answer"] if r["answer_complete"] and text else None
        out.append({"id": key[0], "effort": key[1], "answer": answer, "correct": wanted[key],
                    "tokens": r.get("reasoning_tokens") or 0, "searches": r.get("searches") or [],
                    "gold_seen": gold_seen(r), "text": r.get("text") or ""})
    assert len(out) == len(wanted)
    return out


def short(answer: str | None) -> str | None:
    """An answer cut to one line of at most ANSWER_CHARS characters."""
    if answer is None:
        return None
    a = " ".join(answer.replace("*", "").split())
    return a if len(a) <= ANSWER_CHARS else a[: ANSWER_CHARS - 1].rstrip() + "…"


def grid(rows: list[dict], ev: pd.DataFrame) -> dict:
    """Per effort and hops x decade cell, each outcome's count and the median reasoning tokens."""
    counts: dict[tuple, dict[str, int]] = defaultdict(lambda: dict.fromkeys(OUTCOMES, 0))
    tokens: dict[tuple, list[int]] = defaultdict(list)
    for r in rows:
        e = ev.loc[r["id"]]
        for key in ((r["effort"], int(e.hops), int(e.decade)), (r["effort"], 0, int(e.decade))):
            counts[key][outcome(r["answer"], r["correct"])] += 1
            tokens[key].append(r["tokens"])
    out: dict[str, dict[str, list[int]]] = defaultdict(dict)
    for (effort, hops, decade), c in counts.items():
        out[effort][f"{hops}x{decade}"] = [*(c[o] for o in OUTCOMES),
                                           int(np.median(tokens[(effort, hops, decade)]))]
    return out


def node_views(e: pd.Series) -> list[list]:
    """The chain's nodes as [name, pageviews or None, qid]."""
    return [[n["name"], None if n["pageviews"] is None or np.isnan(n["pageviews"])
             else int(n["pageviews"]), n["qid"]] for n in e.nodes]


def question_record(qid: str, e: pd.Series, answers: dict) -> dict:
    """The compact record the explorer shows for one eval question."""
    return {"id": qid, "h": int(e.hops), "d": int(e.decade), "pv": round(float(e.pv_geomean), 1),
            "q": e.question, "a": list(e.answers), "c": e.chain, "n": node_views(e),
            "s": list(e.sub_questions), "g": bool(e.gold_conflict), "r": answers.get(qid, {})}


def quote(text: str, phrase: str) -> str:
    """The stretch of a reasoning trace around the first occurrence of `phrase`."""
    at = text.find(phrase)
    if at < 0:
        raise SystemExit(f"quote not in trace: {phrase!r}")
    lo = max(0, at - QUOTE_CHARS // 2)
    lo = text.rfind(" ", 0, lo) + 1 if lo else 0
    hi = min(len(text), at + len(phrase) + QUOTE_CHARS // 2)
    hi = text.find(" ", hi) if text.find(" ", hi) > 0 else len(text)
    return ("…" if lo else "") + " ".join(text[lo:hi].split()) + ("…" if hi < len(text) else "")


def visible_trace(text: str) -> str:
    """A response's reasoning, the part before any closing think tag."""
    return text.split("</think>", 1)[0]


def ladder_example(entry: dict) -> dict:
    """A prefix-ladder chain at one depth and effort: each hop alone against the composed prefix."""
    prompts = {r["item_id"]: r for d in (LADDER_FIRST, LADDER_FILL, SINGLE_HOPS)
               for r in read_jsonl(d / "prompts.jsonl")}
    pid, depth, effort = entry["pid"], entry["depth"], entry["effort"]
    prefix = {}
    for d in (LADDER_FIRST, LADDER_FILL):
        for path in sorted(d.glob("results-*.jsonl")):
            for r in read_jsonl(path):
                if r["parent_item_id"] == pid and r["effort"] == effort:
                    prefix[r["depth"]] = r
    hop_map = pd.read_csv(SINGLE_HOPS / "hop_map.csv")
    hop_ids = dict(hop_map[hop_map.parent_item_id == pid][["hop", "question_id"]].values)
    singles = {r["item_id"]: r for path in sorted(SINGLE_HOPS.glob("results-*.jsonl"))
               for r in read_jsonl(path) if r["item_id"] in hop_ids.values()
               and r["effort"] == effort}
    hops = [[prompts[prefix[1]["item_id"]]["question"], prompts[prefix[1]["item_id"]]["golds"][0],
             short(prefix[1]["answer"]), rescored(prefix[1])]]
    for h in range(2, depth + 1):
        r = singles[hop_ids[h]]
        hops.append([prompts[r["item_id"]]["question"], prompts[r["item_id"]]["golds"][0],
                     short(r["answer"]), rescored(r)])
    composed = prefix[depth]
    p = prompts[composed["item_id"]]
    assert all(h[3] for h in hops) and not rescored(composed), pid
    return {"question": p["question"], "gold": p["golds"], "answer": short(composed["answer"]),
            "hops": hops, "decade": p["bucket"]}


def failures(ev: pd.DataFrame, by_model: dict, opened: list[dict]) -> list[dict]:
    """The curated failure gallery, each entry filled in from the runs it names."""
    curated = json.loads((SITE / "curated.json").read_text(encoding="utf-8"))
    index = {k: {(r["id"], r["effort"]): r for r in rows} for k, rows in by_model.items()}
    open_index = {(r["id"], r["effort"]): r for r in opened}
    out = []
    for entry in curated:
        card = {k: entry[k] for k in ("kind", "title", "caption", "effort")}
        if entry["kind"] == "ladder":
            card |= {"model": "qwen", **ladder_example(entry)}
            out.append(card)
            continue
        e = ev.loc[entry["id"]]
        card |= {"id": entry["id"], "hops": int(e.hops), "decade": int(e.decade),
                 "question": e.question, "gold": list(e.answers), "nodes": node_views(e)}
        if entry["kind"] == "open":
            r = open_index[(entry["id"], entry["effort"])]
            card |= {"model": OPEN_KEY, "answer": short(r["answer"]), "searches": [
                {"query": s["query"], "hits": [
                    {"title": x["title"], "snippet": x["snippet"][:300]} for x in s["results"]
                    if seen_in(entry["id"], f"{x['title']} {x['snippet']}")][:1]}
                for s in r["searches"]]}
            out.append(card)
            continue
        model = entry["model"]
        r = index[model][(entry["id"], entry["effort"])]
        trace = visible_trace(r["text"])
        card |= {"model": model, "answer": short(r["answer"]), "tokens": r["tokens"],
                 "others": {eff: [short(x["answer"]), x["correct"]]
                            for (qid, eff), x in index[model].items() if qid == entry["id"]},
                 "quotes": [quote(trace, q) for q in entry.get("quotes", [])]}
        if "tail" in entry:
            card["tail"] = "…" + " ".join(trace[-entry["tail"]:].split())
            card["trace_chars"] = len(trace)
        out.append(card)
    return out


def build(out: Path) -> None:
    """Write summary.json, failures.json and one questions file per hop count into `out`."""
    out.mkdir(parents=True, exist_ok=True)
    ev = release_eval()
    keep = set(ev.index)
    prompts = {r["item_id"]: r for design in (DESIGN, FILL)
               for r in read_jsonl(design / "native/prompts.jsonl")}
    by_model = {key: closed_rows(key, runs, prompts, keep) for key, _, runs, _ in MODELS}
    opened = open_rows(keep)

    answers: dict[str, dict] = defaultdict(dict)
    for key, rows in [*by_model.items(), (OPEN_KEY, opened)]:
        for r in rows:
            answers[r["id"]].setdefault(key, {})[r["effort"]] = [short(r["answer"]),
                                                                 int(r["correct"])]
    for hops, group in ev.groupby("hops"):
        recs = [question_record(qid, e, answers) for qid, e in group.iterrows()]
        (out / f"q{hops}.json").write_text(json.dumps(recs, ensure_ascii=False,
                                                      separators=(",", ":")), encoding="utf-8")

    stats = json.loads((RELEASE / "stats.json").read_text())
    models = [{"key": k, "label": label, "efforts": efforts, "condition": "closed",
               "questions": len({r["id"] for r in by_model[k]})}
              for k, label, _, efforts in MODELS]
    models.append({"key": OPEN_KEY, "label": "Qwen3.8-27B + web search", "condition": "open",
                   "efforts": MODELS[0][3], "questions": len({r["id"] for r in opened})})
    grids = {k: grid(rows, ev) for k, rows in [*by_model.items(), (OPEN_KEY, opened)]}
    # The open-book subset's closed-book grid, so the page can show the gain from search.
    open_ids = {r["id"] for r in opened}
    grids["qwen_on_open"] = grid([r for r in by_model["qwen"] if r["id"] in open_ids], ev)
    summary = {"models": models, "grids": grids,
               "corpus_by_depth": stats["corpus_by_depth"],
               "corpus_questions": stats["corpus_questions"], "chains": stats["chains"],
               "eval_questions": len(ev), "window": stats["window"],
               "open_gold_seen": round(100 * np.mean([r["gold_seen"] for r in opened]), 1)}
    (out / "summary.json").write_text(json.dumps(summary, separators=(",", ":")), encoding="utf-8")
    (out / "failures.json").write_text(json.dumps(failures(ev, by_model, opened),
                                                  ensure_ascii=False, indent=1), encoding="utf-8")
    for f in sorted(out.iterdir()):
        print(f"{f.name:16s} {f.stat().st_size / 1e6:6.2f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--out", type=Path, default=SITE / "data")
    args = parser.parse_args()
    build(args.out)


if __name__ == "__main__":
    main()
