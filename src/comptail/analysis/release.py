"""Package the comptail question corpus and eval design as the TailHop Hugging Face dataset."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from comptail.analysis import evalset, golds
from comptail.analysis.prefixcensus import question_hash
from comptail.analysis.release_card import card
from comptail.config import CENSUS_DIR

WINDOW = "202201-202610"
FREQ_ROOT = CENSUS_DIR
CENSUS = evalset.CENSUS
DESIGNS = (evalset.DESIGN, evalset.FILL)
# Rows per parquet shard, which keeps every file well under the Hub viewer's size comfort zone.
SHARD_ROWS = 500_000

NODE = pa.struct([("name", pa.string()), ("qid", pa.string()), ("wiki_title", pa.string()),
                  ("aliases", pa.list_(pa.string())), ("pageviews", pa.int64())])
CORPUS_SCHEMA = pa.schema([
    ("question_id", pa.string()), ("depth", pa.int8()), ("question", pa.string()),
    ("answer", pa.string()), ("answer_qid", pa.string()), ("chain", pa.string()),
    ("native", pa.bool_()), ("pv_geomean", pa.float32()), ("decade", pa.int8()),
    ("source_item_id", pa.string()), ("gold_conflict", pa.bool_())])
EVAL_SCHEMA = pa.schema([
    ("question_id", pa.string()), ("hops", pa.int8()), ("decade", pa.int8()),
    ("pv_geomean", pa.float64()), ("question", pa.string()), ("answers", pa.list_(pa.string())),
    ("answer_aliases", pa.list_(pa.string())), ("answer_qid", pa.string()),
    ("chain", pa.string()), ("native", pa.bool_()),
    ("source_item_id", pa.string()), ("nodes", pa.list_(NODE)),
    ("sub_questions", pa.list_(pa.string())), ("prompt", pa.string()),
    ("gold_conflict", pa.bool_())])


class ShardWriter:
    """Parquet shards named `{stem}-{k:05d}.parquet`, rotated every `SHARD_ROWS` rows."""

    def __init__(self, directory: Path, stem: str, schema: pa.Schema) -> None:
        self.directory, self.stem, self.schema = directory, stem, schema
        self.writer: pq.ParquetWriter | None = None
        self.shard, self.in_shard, self.total = 0, 0, 0

    def write(self, rows: list[dict]) -> None:
        """Append rows, opening the next shard whenever the current one is full."""
        while rows:
            if self.writer is None:
                path = self.directory / f"{self.stem}-{self.shard:05d}.parquet"
                self.writer = pq.ParquetWriter(path, self.schema, compression="zstd")
            take = rows[:SHARD_ROWS - self.in_shard]
            self.writer.write_table(pa.Table.from_pylist(take, schema=self.schema))
            self.in_shard += len(take)
            self.total += len(take)
            rows = rows[len(take):]
            if self.in_shard >= SHARD_ROWS:
                self.close()
                self.shard, self.in_shard = self.shard + 1, 0

    def close(self) -> None:
        """Finish the open shard, if any."""
        if self.writer is not None:
            self.writer.close()
            self.writer = None


def split_of(item_id: str) -> str:
    """The source split of a `{split}-{qid}` item id, since a slug never holds a dash."""
    return item_id.rsplit("-", 1)[0]


def hex_id(h: int) -> str:
    """A question hash as the 16-hex-digit id the eval design files already use."""
    return f"{int(h):016x}"


def normalized_nodes(item: dict) -> list[dict]:
    """The item's nodes in chain order, reading a legacy two-hop item's head/bridge/answer."""
    raw = item["nodes"] if "nodes" in item else [item["head"], item["bridge"], item["answer"]]
    return [{"name": golds.LABEL_FIXES.get(n.get("qid") or "", n["name"]), "qid": n.get("qid"),
             "wiki_title": n.get("wiki_title"),
             "aliases": list(n.get("aliases") or []), "pageviews": None} for n in raw]


def rendered_questions(item: dict) -> tuple[list[str], list[str], list[str]]:
    """The item's sub-questions, prefix questions and depth-ordered rendered questions."""
    subs = item.get("sub_questions") or [item["sub_q_a"], item["sub_q_b"]]
    prefixes = list(item.get("prefix_questions") or [])
    return list(subs), prefixes, [*prefixes, item["question"]]


def pv_columns(freq: pd.DataFrame) -> list[str]:
    """The table's per-node pageview columns in chain order."""
    nodes = sorted((c for c in freq.columns if c.startswith("pv_node")), key=lambda c: int(c[7:]))
    return nodes or [c for c in ("pv_head", "pv_bridge", "pv_answer") if c in freq.columns]


def census_splits() -> list[tuple[int, str, Path]]:
    """Every split the window's census covers, as (hops, slug, directory), in hop order."""
    found = []
    for table in FREQ_ROOT.glob("*-hop/*/freq_table.csv"):
        found.append((int(table.parent.parent.name.split("-")[0]), table.parent.name, table.parent))
    return sorted(found)


def build_corpus(out: Path, wanted: set[str]
                 ) -> tuple[dict, dict[str, int | None], set[tuple[int, int]]]:
    """Write every distinct question by depth, returning the pageviews of every `wanted` QID and
    every (depth, question hash) that some two items answer differently.
    """
    census = pd.read_parquet(CENSUS)
    census["split"] = census.item_id.map(split_of)
    by_split = dict(tuple(census.groupby("split", sort=False)))
    (out / "corpus").mkdir(parents=True)
    writers: dict[int, ShardWriter] = {}
    stats: dict = defaultdict(int)
    chains = 0
    views_of: dict[str, int | None] = {}
    # The first answer seen for each rendered question, so a second, different one is a conflict.
    first_answer: dict[tuple[int, int], str] = {}
    conflicts: set[tuple[int, int]] = set()
    for hops, split, directory in census_splits():
        freq = pd.read_csv(directory / "freq_table.csv", dtype={"item_id": str})
        cols = pv_columns(freq)
        pv = {i: [None if pd.isna(v) else int(v) for v in row]
              for i, row in zip(freq.item_id, freq[cols].itertuples(index=False), strict=True)}
        items = {}
        with (directory / "items.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                item = json.loads(line)
                views = pv.get(item["item_id"])
                if views is None:
                    stats["items_without_pageviews"] += 1
                    continue
                nodes = normalized_nodes(item)
                _, _, rendered = rendered_questions(item)
                items[item["item_id"]] = (rendered, nodes)
                # A literal answer carries no pageview column, so `views` may be one node short.
                for node, v in zip(nodes, views, strict=False):
                    if node["qid"] in wanted:
                        views_of[node["qid"]] = v
                for depth, text in enumerate(rendered, start=2):
                    key = (depth, question_hash(text))
                    gold = nodes[depth]["qid"] or nodes[depth]["name"]
                    if first_answer.setdefault(key, gold) != gold:
                        conflicts.add(key)
        stats["pageview_rows_without_item"] += len(pv) - len(items)
        stats["built_items"] += len(items)
        chains += 1
        rows_by_depth: dict[int, list[dict]] = defaultdict(list)
        for r in by_split.get(split, pd.DataFrame()).itertuples(index=False):
            rendered, nodes = items[r.item_id]
            text = rendered[int(r.depth) - 2]
            if question_hash(text) != int(r.question):
                raise SystemExit(f"{r.item_id} depth {r.depth}: question text does not match hash")
            rows_by_depth[int(r.depth)].append({
                "question_id": hex_id(r.question), "depth": int(r.depth), "question": text,
                "answer": nodes[int(r.depth)]["name"], "answer_qid": nodes[int(r.depth)]["qid"],
                "chain": str(r.chain), "native": bool(r.native),
                "pv_geomean": float(r.pv_geomean), "decade": int(r.bucket),
                "source_item_id": r.item_id, "gold_conflict": False})
        for depth, rows in rows_by_depth.items():
            writers.setdefault(
                depth, ShardWriter(out / "corpus", f"depth{depth:02d}", CORPUS_SCHEMA)).write(rows)
        print(f"{hops:>2}-hop {split}: {len(items)} items, "
              f"{sum(map(len, rows_by_depth.values()))} questions", flush=True)
    for w in writers.values():
        w.close()
    stats["corpus_questions"] = sum(w.total for w in writers.values())
    if stats["corpus_questions"] != len(census):
        raise SystemExit(f"wrote {stats['corpus_questions']} of {len(census)} census rows")
    stats["corpus_by_depth"] = {d: w.total for d, w in sorted(writers.items())}
    stats["chains"] = chains
    stats["corpus_gold_conflicts"] = flag_conflicts(out / "corpus", conflicts)
    stats["question_texts_with_conflicting_golds"] = len(conflicts)
    return dict(stats), views_of, conflicts


def flag_conflicts(directory: Path, conflicts: set[tuple[int, int]]) -> int:
    """Rewrite each question shard's `gold_conflict` column from the corpus-wide conflict set."""
    flagged = 0
    for path in sorted(directory.glob("depth*.parquet")):
        table = pq.read_table(path)
        depths = table.column("depth").to_pylist()
        ids = table.column("question_id").to_pylist()
        flags = [(d, int(q, 16)) in conflicts for d, q in zip(depths, ids, strict=True)]
        flagged += sum(flags)
        i = table.schema.get_field_index("gold_conflict")
        table = table.set_column(i, "gold_conflict", pa.array(flags, pa.bool_()))
        pq.write_table(table, path, compression="zstd")
    return flagged


def eval_rows() -> list[dict]:
    """The capped 250-per-cell eval set the paper's closed-book results are read on."""
    kept = evalset.questions()
    prompts, items = {}, {}
    for design in DESIGNS:
        for line in (design / "native/prompts.jsonl").open(encoding="utf-8"):
            row = json.loads(line)
            prompts[row["item_id"]] = row
        for path in (design / "data").glob("*-hop/*/items.jsonl"):
            for line in path.open(encoding="utf-8"):
                if line.strip():
                    item = json.loads(line)
                    items[item["item_id"]] = item
    names = golds.load_names()
    rows = []
    for qid, cell in kept.iterrows():
        p, item = prompts[qid], items[qid]
        nodes = normalized_nodes(item)
        for node in nodes:
            if node["qid"] is not None:
                node["aliases"] = names[node["qid"]]["aliases"]
        subs, _, _ = rendered_questions(item)
        rows.append({
            "question_id": qid, "hops": int(p["hops"]), "decade": int(cell.bucket[1:]),
            "pv_geomean": float(cell.pv_geomean), "question": p["question"],
            "answers": golds.accepted()[qid]["golds"],
            "answer_aliases": golds.accepted()[qid]["aliases"],
            "answer_qid": nodes[-1]["qid"], "chain": p["split"],
            "native": bool(p["native"]), "source_item_id": p["source_item"], "nodes": nodes,
            "sub_questions": subs, "prompt": p["prompt"]})
    rows.sort(key=lambda r: (r["hops"], r["decade"], r["question_id"]))
    return rows


def write_eval(out: Path, rows: list[dict], views_of: dict[str, int | None],
               conflicts: set[tuple[int, int]]) -> dict:
    """Give each eval node its pageviews by QID, flag conflicting golds, and write the test set."""
    for r in rows:
        for node in r["nodes"]:
            if node["qid"] is not None:
                if node["qid"] not in views_of:
                    raise SystemExit(f"{r['question_id']}: no corpus pageviews for {node['qid']}")
                node["pageviews"] = views_of[node["qid"]]
        r["gold_conflict"] = (r["hops"], int(r["question_id"], 16)) in conflicts
    (out / "eval").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=EVAL_SCHEMA), out / "eval/test.parquet",
                   compression="zstd")
    cells = pd.DataFrame(rows).groupby(["hops", "decade"]).size()
    return {"eval_questions": len(rows),
            "eval_gold_conflicts": sum(r["gold_conflict"] for r in rows),
            "eval_cells": {f"{h}x{d}": int(n) for (h, d), n in cells.items()}}


def build(out: Path) -> None:
    """Build every config into a fresh directory, then write the stats and the dataset card."""
    if out.exists():
        raise SystemExit(f"{out} exists; remove it or pick another --out")
    out.mkdir(parents=True)
    stats = {"window": WINDOW, "built": datetime.now(UTC).isoformat(timespec="seconds")}
    rows = eval_rows()
    wanted = {n["qid"] for r in rows for n in r["nodes"] if n["qid"] is not None}
    corpus_stats, views_of, conflicts = build_corpus(out, wanted)
    stats |= write_eval(out, rows, views_of, conflicts)
    stats |= corpus_stats
    (out / "stats.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    (out / "README.md").write_text(card(stats), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if not isinstance(v, dict)}, indent=2))


def upload(folder: Path, repo: str, private: bool, prune: bool = False) -> None:
    """Create the dataset repo if needed, push the folder, and with `prune` delete remote files the
    folder no longer holds.
    """
    from huggingface_hub import CommitOperationDelete, HfApi
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
    # The release is a few hundred MB, which one commit carries; huggingface_hub 2.x dropped
    # upload_large_folder.
    api.upload_folder(repo_id=repo, folder_path=str(folder), repo_type="dataset",
                      commit_message="Update the TailHop release")
    if prune:
        local = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
        remote = set(api.list_repo_files(repo, repo_type="dataset"))
        stale = sorted(remote - local - {".gitattributes"})
        if stale:
            api.create_commit(repo, repo_type="dataset",
                              operations=[CommitOperationDelete(path_in_repo=f) for f in stale],
                              commit_message=f"Remove {len(stale)} files no longer in the release")
        print(f"pruned {len(stale)} remote files: {stale}")
    print(f"uploaded {folder} to https://huggingface.co/datasets/{repo}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the dataset folder")
    b.add_argument("--out", type=Path, required=True)
    u = sub.add_parser("upload", help="push a built folder to the Hub")
    u.add_argument("--folder", type=Path, required=True)
    u.add_argument("--repo", required=True, help="namespace/name, e.g. jhu-clsp/tailhop")
    u.add_argument("--public", action="store_true", help="create the repo public, not private")
    u.add_argument("--prune", action="store_true", help="delete remote files not in the folder")
    args = parser.parse_args()
    if args.cmd == "build":
        build(args.out)
    else:
        if shutil.which("hf") is None:
            print("note: the hf CLI is not on PATH; using the token huggingface_hub finds")
        upload(args.folder, args.repo, private=not args.public, prune=args.prune)


if __name__ == "__main__":
    main()
