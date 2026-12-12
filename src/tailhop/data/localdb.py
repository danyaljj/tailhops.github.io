"""The local enumeration endpoint: turning Wikidata's sitelink SQL dump into the triples the
truthy dump omits, so a self-hosted QLever can answer every query the screener asks.
"""

from __future__ import annotations

import argparse
import gzip
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import quote

# The wiki whose sitelinks every chain query requires, matching `chains._ENWIKI`.
ENWIKI = "https://en.wikipedia.org/"
ENWIKI_SITE = "enwiki"
WD_ENTITY = "http://www.wikidata.org/entity/"
SCHEMA = "http://schema.org/"

_CREATE_RE = re.compile(r"CREATE TABLE `wb_items_per_site`\s*\((.*?)\n\)", re.S)
_COL_RE = re.compile(r"^\s*`(\w+)`", re.M)
_INSERT_RE = re.compile(r"INSERT INTO `wb_items_per_site` VALUES ", re.I)


def parse_columns(header: str) -> list[str]:
    """The table's column order read off its own `CREATE TABLE`, so no column index is guessed."""
    m = _CREATE_RE.search(header)
    if not m:
        raise ValueError("no CREATE TABLE `wb_items_per_site` in the dump header")
    return _COL_RE.findall(m.group(1))


def split_tuples(payload: str) -> Iterator[list[str | None]]:
    """Split one `INSERT ... VALUES (..),(..);` payload, honouring SQL quoting and escapes."""
    field: list[str] = []
    row: list[str | None] = []
    in_str = escaped = in_row = False
    quoted = False
    for ch in payload:
        if not in_row:
            if ch == "(":
                in_row, row, field, quoted = True, [], [], False
            continue
        if in_str:
            if escaped:
                field.append(ch)
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == "'":
                in_str = False
            else:
                field.append(ch)
            continue
        if ch == "'":
            in_str, quoted = True, True
        elif ch == ",":
            row.append("".join(field) if quoted or field else None)
            field, quoted = [], False
        elif ch == ")":
            row.append("".join(field) if quoted or field else None)
            yield row
            in_row = False
        else:
            field.append(ch)


def iter_sitelinks(stream: Iterator[str], site: str = ENWIKI_SITE) -> Iterator[tuple[str, str]]:
    """`(item id, page title)` for one wiki, streamed so a 2 GB dump never lands in RAM."""
    cols: list[str] | None = None
    header: list[str] = []
    for line in stream:
        if cols is None:
            header.append(line)
            if "INSERT INTO `wb_items_per_site`" not in line:
                continue
            cols = parse_columns("".join(header))
        if not _INSERT_RE.search(line):
            continue
        i_item, i_site, i_page = (cols.index(c) for c in
                                  ("ips_item_id", "ips_site_id", "ips_site_page"))
        payload = _INSERT_RE.split(line, maxsplit=1)[1]
        for row in split_tuples(payload):
            if len(row) > max(i_item, i_site, i_page) and row[i_site] == site:
                item, page = row[i_item], row[i_page]
                if item and page:
                    yield f"Q{item}", page


def _nt_literal(text: str) -> str:
    """One N-Triples string literal, escaped so a title with a quote cannot break the line."""
    out = text.replace("\\", "\\\\").replace('"', '\\"')
    return out.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")


# The characters an enwiki article URI may carry unescaped, matching Wikidata's own RDF output.
_IRI_SAFE = ":@/!$&'()*+,;=~-._"


def article_iri(title: str) -> str:
    """The enwiki article URI for a title, which is the subject the three sitelink triples share."""
    return "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe=_IRI_SAFE)


def sitelink_triples(qid: str, title: str) -> list[str]:
    """The `schema:about` / `isPartOf` / `name` trio every chain query's sitelink pattern needs."""
    art = article_iri(title)
    return [
        f"<{art}> <{SCHEMA}about> <{WD_ENTITY}{qid}> .",
        f"<{art}> <{SCHEMA}isPartOf> <{ENWIKI}> .",
        f'<{art}> <{SCHEMA}name> "{_nt_literal(title)}"@en .',
    ]


def convert(src: Path, dst: Path, site: str = ENWIKI_SITE, limit: int = 0) -> int:
    """Stream the sitelink SQL dump to gzipped N-Triples, returning how many sitelinks were
    written.
    """
    n = 0
    opener = gzip.open if src.suffix == ".gz" else open
    with opener(src, "rt", encoding="utf-8", errors="replace") as fh, \
            gzip.open(dst, "wt", encoding="utf-8") as out:
        for qid, title in iter_sitelinks(fh, site):
            out.write("\n".join(sitelink_triples(qid, title)) + "\n")
            n += 1
            if n % 500_000 == 0:
                print(f"[localdb] {n:,} sitelinks", file=sys.stderr, flush=True)
            if limit and n >= limit:
                break
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True,
                    help="wikidatawiki-latest-wb_items_per_site.sql.gz")
    ap.add_argument("--dst", type=Path, required=True, help="gzipped N-Triples to write")
    ap.add_argument("--site", default=ENWIKI_SITE, help="the wiki whose sitelinks are kept")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many, 0 for all")
    args = ap.parse_args()
    n = convert(args.src, args.dst, args.site, args.limit)
    print(f"[localdb] {n:,} {args.site} sitelinks -> {args.dst} ({n * 3:,} triples)",
          file=sys.stderr)


if __name__ == "__main__":
    main()
