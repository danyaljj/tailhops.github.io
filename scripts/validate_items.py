#!/usr/bin/env python3
"""Well-formedness audit for templated `TwoHopItem` jsonl datasets.

Independent of the freq/eval instruments — this only checks that the *data*
stage produced clean items: every entity carries a human-readable label (not a
bare QID left over when the WDQS label service can't resolve one), the rendered
question/sub-questions match their schema template, ids are consistent, and the
chain is non-degenerate.

The headline check is `qid_as_name`: when Wikidata has no English label for an
entity, the WDQS label service returns the bare QID (e.g. "Q42") as the "label".
That leaks into `Entity.name` and — because `sub_q_b` is templated from
`bridge.name` (templated.py) — into the question text itself, e.g.
"Where was Q42 born?". Such items are unanswerable and must be dropped or rebuilt.

Usage:
    python scripts/validate_items.py                     # all data/items_wd_*.jsonl
    python scripts/validate_items.py data/items_wd_birthplace.jsonl
    python scripts/validate_items.py --show 20 <files>   # more sample ids per check
    python scripts/validate_items.py --write-clean       # also emit *_clean.jsonl

Exit status is non-zero if any hard-error check fired (so it can gate a build).
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from collections import defaultdict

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

    # Sub-questions must be present and match the schema template exactly. Skipped
    # when a name is already flagged as a QID (garbage-in would falsely "match").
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


def schema_key_for(path: str, rows: list[dict]) -> str:
    if rows and rows[0].get("dataset") in SCHEMAS:
        return rows[0]["dataset"]
    for key in SCHEMAS:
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
    bad_ids: set[str] = set()
    for raw in rows:
        iid = raw.get("item_id", "<no-id>")
        seen_ids[iid] += 1
        for name, detail in check_item(raw, schema_key):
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
    ap.add_argument("files", nargs="*", help="jsonl files (default: data/items_wd_*.jsonl)")
    ap.add_argument("--show", type=int, default=8, help="sample ids per check (default 8)")
    ap.add_argument("--write-clean", action="store_true",
                    help="write <stem>_clean.jsonl dropping hard-error rows")
    args = ap.parse_args()

    files = args.files or sorted(glob.glob("data/items_wd_*.jsonl"))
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
