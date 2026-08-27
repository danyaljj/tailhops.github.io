#!/usr/bin/env python3
"""Well-formedness audit for templated `TwoHopItem` jsonl datasets, exiting non-zero on any hard
error
so it can gate a build.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from collections.abc import Callable

from comptail.config import DATA_DIR
from comptail.data.chains import CHAIN_SPECS
from comptail.data.graphs import GRAPH_SPECS
from comptail.data.templated import SCHEMAS

QID_RE = re.compile(r"^Q\d+$")
QID_TOKEN_RE = re.compile(r"\bQ\d+\b")

# Checks that make an item unusable (non-zero exit); the rest are warnings.
HARD_ERRORS = {
    "parse_error",
    "missing_field",
    "qid_as_name",
    "qid_in_text",
    "empty_name",
    "degenerate_chain",
    "item_id_mismatch",
    "duplicate_item_id",
    "missing_qid",
    # A composed question naming a bridge collapses the chain to a single lookup.
    "bridge_leaked_into_question",
    # Naming an entity answer is the same defect on the last node.
    "answer_leaked_into_question",
    # Without its qualifier a head's surface cannot be reproduced, so the item is unverifiable.
    "missing_head_qualifier",
    # A parallel item whose legs are unreadable cannot be scored against its own edges.
    "degenerate_graph",
    "bad_leg_spans",
    "missing_leg_questions",
    # Two legs through one entity, or two options the matcher cannot separate, are unscorable.
    "legs_share_a_node",
    "option_collision",
}


def check_item(raw: dict, schema_key: str) -> list[tuple[str, str]]:
    """Return a list of (check_name, detail) findings for one parsed item."""
    out: list[tuple[str, str]] = []
    schema = SCHEMAS.get(schema_key)

    for field in ("item_id", "dataset", "question", "head", "bridge", "answer"):
        if field not in raw:
            out.append(("missing_field", field))
    if any(name == "missing_field" for name, _ in out):
        return out

    roles = {r: raw[r] for r in ("head", "bridge", "answer")}
    for role, ent in roles.items():
        name = (ent or {}).get("name") or ""
        qid = (ent or {}).get("qid") or ""
        if not name:
            out.append(("empty_name", role))
        elif QID_RE.match(name):
            out.append(("qid_as_name", f"{role}={name}"))
        elif qid and name == qid:
            out.append(("name_equals_qid", f"{role}={name}"))
        if qid and not QID_RE.match(qid):
            out.append(("bad_qid_format", f"{role}={qid}"))
        if not (ent or {}).get("wiki_title"):
            out.append(("missing_wiki_title", role))

    # Bare-QID token leaking into any rendered surface string.
    for field in ("question", "sub_q_a", "sub_q_b"):
        val = raw.get(field)
        if val and QID_TOKEN_RE.search(val):
            out.append(("qid_in_text", f"{field}: {val!r}"))

    # Degenerate chain: the three entities must be distinct.
    qids = [(roles[r] or {}).get("qid") for r in ("head", "bridge", "answer")]
    if qids[0] and qids[0] == qids[1]:
        out.append(("degenerate_chain", "head==bridge"))
    if qids[1] and qids[1] == qids[2]:
        out.append(("degenerate_chain", "bridge==answer"))

    # item_id must be reconstructible from dataset + head qid.
    head_qid = (roles["head"] or {}).get("qid")
    if head_qid and raw["item_id"] != f"{raw['dataset']}-{head_qid}":
        out.append(("item_id_mismatch", f"{raw['item_id']} != {raw['dataset']}-{head_qid}"))

    # Skipped when a name is already flagged as a QID, since garbage-in would falsely "match".
    clean_names = not any(n in ("qid_as_name", "empty_name") for n, _ in out)
    if schema is not None and clean_names:
        head_name = roles["head"]["name"]
        bridge_name = roles["bridge"]["name"]
        if raw["question"] != schema.question(head_name):
            out.append(("template_mismatch", "question"))
        if raw.get("sub_q_a") != schema.sub_q_a(head_name):
            out.append(("template_mismatch", "sub_q_a"))
        if raw.get("sub_q_b") != schema.sub_q_b(bridge_name):
            out.append(("template_mismatch", "sub_q_b"))
    if not raw.get("sub_q_a") or not raw.get("sub_q_b"):
        out.append(("missing_subquestions", ""))

    return out


def check_multihop_item(raw: dict, spec_key: str) -> list[tuple[str, str]]:
    """Return a list of (check_name, detail) findings for one parsed N-hop item."""
    out: list[tuple[str, str]] = []
    spec = CHAIN_SPECS.get(spec_key)

    for field in ("item_id", "dataset", "question", "nodes"):
        if field not in raw:
            out.append(("missing_field", field))
    if any(name == "missing_field" for name, _ in out):
        return out

    nodes = raw["nodes"] or []
    if len(nodes) < 3:
        out.append(("degenerate_chain", f"only {len(nodes)} nodes"))
        return out

    # The terminal may be a literal, which legitimately carries neither a QID nor a wiki_title.
    for i, ent in enumerate(nodes):
        name = (ent or {}).get("name") or ""
        qid = (ent or {}).get("qid") or ""
        terminal = i == len(nodes) - 1
        if not name:
            out.append(("empty_name", f"node{i}"))
        elif QID_RE.match(name):
            out.append(("qid_as_name", f"node{i}={name}"))
        elif qid and name == qid:
            out.append(("name_equals_qid", f"node{i}={name}"))
        if qid and not QID_RE.match(qid):
            out.append(("bad_qid_format", f"node{i}={qid}"))
        if not terminal and not qid:
            out.append(("missing_qid", f"node{i}"))
        if not terminal and not (ent or {}).get("wiki_title"):
            out.append(("missing_wiki_title", f"node{i}"))

    # Bare-QID token leaking into any rendered surface string.
    rendered = [raw["question"], *(raw.get("sub_questions") or ()),
                *(raw.get("prefix_questions") or ())]
    for val in rendered:
        if val and QID_TOKEN_RE.search(val):
            out.append(("qid_in_text", f"{val!r}"))

    # Adjacent nodes must differ, or the hop is not a hop.
    qids = [(n or {}).get("qid") for n in nodes]
    for i in range(len(qids) - 1):
        if qids[i] and qids[i] == qids[i + 1]:
            out.append(("degenerate_chain", f"node{i}==node{i + 1}"))

    head_qid = (nodes[0] or {}).get("qid")
    if head_qid and raw["item_id"] != f"{raw['dataset']}-{head_qid}":
        out.append(("item_id_mismatch", f"{raw['item_id']} != {raw['dataset']}-{head_qid}"))

    subs = raw.get("sub_questions") or []
    if len(subs) != len(nodes) - 1 or not all(subs):
        out.append(("missing_subquestions", f"{len(subs)} for {len(nodes) - 1} hops"))

    clean_names = not any(n in ("qid_as_name", "empty_name") for n, _ in out)
    if spec is not None and clean_names:
        names = [n["name"] for n in nodes]
        # A qualifier-bearing spec renders its head's templates from the item's own literal, so the
        # round trip needs it or every such item reports a false mismatch.
        qual = raw.get("head_qualifier")
        if spec.head_qualifier and not qual:
            out.append(("missing_head_qualifier", str(raw["item_id"])))
        if raw["question"] != spec.question(names, qual):
            out.append(("template_mismatch", "question"))
        for i, got in enumerate(subs[: spec.n_hops]):
            if got != spec.sub_question(i, names, qual):
                out.append(("template_mismatch", f"sub_questions[{i}]"))
        prefixes = raw.get("prefix_questions") or []
        for k, got in enumerate(prefixes, start=2):
            if got != spec.prefix_question(k, names, qual):
                out.append(("template_mismatch", f"prefix_questions[p{k}]"))
        # A bridge stated in the composed question would make the chain a single lookup.
        for node in nodes[1:-1]:
            if node["name"] and node["name"] in raw["question"]:
                out.append(("bridge_leaked_into_question", node["name"]))
        # An entity answer named in the question is the same defect on the last node.
        answer = nodes[-1]
        if answer.get("qid") and answer["name"] and answer["name"] in raw["question"]:
            out.append(("answer_leaked_into_question", answer["name"]))

    return out


def check_graph_item(raw: dict, spec_key: str) -> list[tuple[str, str]]:
    """Return a list of (check_name, detail) findings for one parsed parallel item."""
    out: list[tuple[str, str]] = []
    spec = GRAPH_SPECS.get(spec_key)

    for field in ("item_id", "dataset", "question", "nodes", "leg_spans"):
        if field not in raw:
            out.append(("missing_field", field))
    if any(name == "missing_field" for name, _ in out):
        return out

    nodes = raw["nodes"] or []
    spans = [tuple(s) for s in raw["leg_spans"] or ()]
    if len(spans) < 2:
        out.append(("degenerate_graph", f"only {len(spans)} legs"))
        return out
    # The answer is appended past every leg, so the spans must cover all but that one node.
    if not spans or spans[0][0] != 0 or spans[-1][1] != len(nodes) - 1:
        out.append(("bad_leg_spans", f"{spans} over {len(nodes)} nodes"))
        return out

    measurable = set(raw.get("measurable") or ())
    for i, ent in enumerate(nodes):
        name = (ent or {}).get("name") or ""
        qid = (ent or {}).get("qid") or ""
        if not name:
            out.append(("empty_name", f"node{i}"))
        elif QID_RE.match(name):
            out.append(("qid_as_name", f"node{i}={name}"))
        elif qid and name == qid:
            out.append(("name_equals_qid", f"node{i}={name}"))
        if qid and not QID_RE.match(qid):
            out.append(("bad_qid_format", f"node{i}={qid}"))
        # Only the nodes the pageviews axis measures are required to carry an id and a title.
        if i in measurable and not qid:
            out.append(("missing_qid", f"node{i}"))
        if i in measurable and not (ent or {}).get("wiki_title"):
            out.append(("missing_wiki_title", f"node{i}"))

    rendered = [raw["question"], *(raw.get("sub_questions") or ()),
                *(raw.get("leg_questions") or ())]
    for val in rendered:
        if val and QID_TOKEN_RE.search(val):
            out.append(("qid_in_text", f"{val!r}"))

    # Two legs through one entity make the question answerable in fewer hops than it claims.
    seen: set[str] = set()
    for j, (start, stop) in enumerate(spans):
        qids = {q for n in nodes[start:stop] if (q := (n or {}).get("qid"))}
        if qids & seen:
            out.append(("legs_share_a_node", f"leg{j}"))
        seen |= qids

    heads = [nodes[start] for start, _ in spans]
    expected = f"{raw['dataset']}-" + "+".join((h or {}).get("qid") or "" for h in heads)
    if raw["item_id"] != expected:
        out.append(("item_id_mismatch", f"{raw['item_id']} != {expected}"))

    subs = raw.get("sub_questions") or []
    n_edges = sum(stop - start - 1 for start, stop in spans) + 1
    if len(subs) != n_edges or not all(subs):
        out.append(("missing_subquestions", f"{len(subs)} for {n_edges} edges"))
    legs = raw.get("leg_questions") or []
    if len(legs) != len(spans) or not all(legs):
        out.append(("missing_leg_questions", f"{len(legs)} for {len(spans)} legs"))

    clean_names = not any(n in ("qid_as_name", "empty_name") for n, _ in out)
    if spec is not None and clean_names and len(subs) == n_edges:
        names = [(h or {}).get("name") or "" for h in heads]
        values = [(nodes[stop - 1] or {}).get("name") or "" for _, stop in spans]
        if raw["question"] != spec.question(names, values):
            out.append(("template_mismatch", "question"))
        # The combination is the last edge, so its control is the last sub-question.
        if subs[-1] != spec.combine_question(names, values):
            out.append(("template_mismatch", "sub_questions[combine]"))
        # An option the containment matcher cannot separate makes the item unscorable.
        if len({n.lower() for n in names}) != len(names):
            out.append(("option_collision", " / ".join(names)))
        # Only the heads may be named; any other node in the question gives a leg away.
        for start, stop in spans:
            for node in nodes[start + 1 : stop]:
                if node["name"] and node["name"] not in names and node["name"] in raw["question"]:
                    out.append(("bridge_leaked_into_question", node["name"]))

    return out


def schema_key_for(path: str, rows: list[dict]) -> str:
    known = {**SCHEMAS, **CHAIN_SPECS, **GRAPH_SPECS}
    if rows and rows[0].get("dataset") in known:
        return rows[0]["dataset"]
    for key in known:
        if key in path:
            return key
    return ""


def validate_file(path: str, show: int) -> tuple[bool, list[str]]:
    """Validate one file; return (had_hard_error, bad_item_ids)."""
    findings: dict[str, list[str]] = defaultdict(list)
    n = 0
    seen_ids: dict[str, int] = defaultdict(int)
    rows: list[dict] = []
    parse_errors = 0
    with open(path) as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            n += 1
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                parse_errors += 1
                findings["parse_error"].append(f"line {lineno}: {exc}")

    schema_key = schema_key_for(path, rows)
    # Every file is self-describing: a parallel one carries `leg_spans`, an N-hop one `nodes`, and
    # a 2-hop one head/bridge/answer.
    first = rows[0] if rows else {}
    check: Callable[[dict, str], list[tuple[str, str]]]
    if "leg_spans" in first:
        check = check_graph_item
    elif "nodes" in first:
        check = check_multihop_item
    else:
        check = check_item
    bad_ids: set[str] = set()
    for raw in rows:
        iid = raw.get("item_id", "<no-id>")
        seen_ids[iid] += 1
        for name, detail in check(raw, schema_key):
            findings[name].append(f"{iid} ({detail})" if detail else iid)
            if name in HARD_ERRORS:
                bad_ids.add(iid)
    for iid, c in seen_ids.items():
        if c > 1:
            findings["duplicate_item_id"].append(f"{iid} x{c}")
            bad_ids.add(iid)

    schema_note = f"schema={schema_key or '??'}"
    print(f"\n=== {path}  (n={n}, {schema_note}) ===")
    if not findings:
        print("  OK — no issues")
        return False, []

    had_hard = False
    for name in sorted(findings, key=lambda k: (-len(findings[k]), k)):
        hits = findings[name]
        tag = "ERROR" if name in HARD_ERRORS else "warn "
        if name in HARD_ERRORS:
            had_hard = True
        sample = "; ".join(hits[:show])
        more = f" … +{len(hits) - show} more" if len(hits) > show else ""
        print(f"  [{tag}] {name:22s} {len(hits):4d}  e.g. {sample}{more}")
    return had_hard, sorted(bad_ids)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="jsonl files (default: every built pool)")
    ap.add_argument("--show", type=int, default=8, help="sample ids per check (default 8)")
    ap.add_argument("--write-clean", action="store_true",
                    help="write <stem>_clean.jsonl dropping hard-error rows")
    args = ap.parse_args()

    files = args.files or [str(p) for p in sorted(DATA_DIR.glob("*-hop/*/items*.jsonl"))]
    if not files:
        print("no files matched", file=sys.stderr)
        sys.exit(2)

    any_hard = False
    for path in files:
        had_hard, bad_ids = validate_file(path, args.show)
        any_hard = any_hard or had_hard
        if args.write_clean and bad_ids:
            bad = set(bad_ids)
            out = path.replace(".jsonl", "_clean.jsonl")
            kept = 0
            with open(path) as fin, open(out, "w") as fout:
                for line in fin:
                    s = line.strip()
                    if not s:
                        continue
                    if json.loads(s).get("item_id") in bad:
                        continue
                    fout.write(line if line.endswith("\n") else line + "\n")
                    kept += 1
            print(f"  -> wrote {out} ({kept} rows, dropped {len(bad)})")

    print(f"\n{'FAIL: hard errors present' if any_hard else 'PASS: no hard errors'}")
    sys.exit(1 if any_hard else 0)


if __name__ == "__main__":
    main()
