"""The sitelink SQL dump to N-Triples conversion the truthy dump makes necessary."""

from __future__ import annotations

import gzip

from comptail.data import localdb

HEADER = """-- MySQL dump
CREATE TABLE `wb_items_per_site` (
  `ips_row_id` bigint(20) unsigned NOT NULL AUTO_INCREMENT,
  `ips_item_id` int(10) unsigned NOT NULL,
  `ips_site_id` varbinary(32) NOT NULL,
  `ips_site_page` varbinary(310) NOT NULL,
  PRIMARY KEY (`ips_row_id`)
) ENGINE=InnoDB;
"""
INSERT = (
    "INSERT INTO `wb_items_per_site` VALUES "
    "(1,42,'enwiki','Douglas Adams'),"
    "(2,42,'dewiki','Douglas Adams'),"
    "(3,7,'enwiki','Cape Fear (1962 film)'),"
    "(4,9,'enwiki','Bob\\'s Burgers'),"
    "(5,11,'enwiki','AC/DC'),"
    "(6,13,'frwiki','Paris');\n"
)


def _dump(tmp_path):
    path = tmp_path / "wb_items_per_site.sql.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(HEADER + INSERT)
    return path


def test_column_order_is_read_off_the_dumps_own_create_table():
    assert localdb.parse_columns(HEADER) == [
        "ips_row_id", "ips_item_id", "ips_site_id", "ips_site_page"]


def test_only_the_requested_wikis_sitelinks_are_kept(tmp_path):
    rows = list(localdb.iter_sitelinks(gzip.open(_dump(tmp_path), "rt", encoding="utf-8")))
    assert rows == [("Q42", "Douglas Adams"), ("Q7", "Cape Fear (1962 film)"),
                    ("Q9", "Bob's Burgers"), ("Q11", "AC/DC")]


def test_a_sql_escaped_apostrophe_survives_into_the_title(tmp_path):
    rows = dict(localdb.iter_sitelinks(gzip.open(_dump(tmp_path), "rt", encoding="utf-8")))
    # A naive split on "," or "'" would truncate this title and mint a wrong article URI.
    assert rows["Q9"] == "Bob's Burgers"


def test_the_three_triples_share_one_subject_which_is_what_the_query_pattern_joins_on():
    triples = localdb.sitelink_triples("Q42", "Douglas Adams")
    subjects = {t.split(" ", 1)[0] for t in triples}
    assert subjects == {"<https://en.wikipedia.org/wiki/Douglas_Adams>"}
    assert any("schema.org/about> <http://www.wikidata.org/entity/Q42>" in t for t in triples)
    assert any(t.endswith('<https://en.wikipedia.org/> .') for t in triples)
    assert any(t.endswith('"Douglas Adams"@en .') for t in triples)


def test_a_slash_in_a_title_stays_in_the_path_rather_than_being_escaped():
    # AC/DC's article is /wiki/AC/DC, so percent-encoding the slash would not resolve.
    assert localdb.article_iri("AC/DC") == "https://en.wikipedia.org/wiki/AC/DC"


def test_a_quote_in_a_title_is_escaped_in_the_literal_not_left_to_break_the_line():
    line = localdb.sitelink_triples("Q1", 'The "Chirping" Crickets')[2]
    # Two delimiters plus the two inner quotes, each of which must carry its backslash.
    assert line.endswith('"The \\"Chirping\\" Crickets"@en .')
    assert line.count('\\"') == 2


def test_convert_writes_three_triples_per_sitelink(tmp_path):
    dst = tmp_path / "sitelinks.nt.gz"
    n = localdb.convert(_dump(tmp_path), dst)
    lines = gzip.open(dst, "rt", encoding="utf-8").read().strip().splitlines()
    assert n == 4
    assert len(lines) == 12
    assert all(line.endswith(" .") for line in lines)
