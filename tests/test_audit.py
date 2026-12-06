"""The split-level audit's pure checks, its dump parser and its corpus-level joins, all offline."""

from __future__ import annotations

import gzip
import json
import math

import numpy as np
import pandas as pd

from comptail.data import audit


def test_first_revisit_finds_a_non_adjacent_return_and_skips_literals():
    assert audit.first_revisit(["Q1", "Q2", "Q1"]) == 2
    assert audit.first_revisit(["Q1", "Q2", None, None]) == -1
    assert audit.first_revisit(["Q1", "Q2", "Q3"]) == -1


def test_suffix_images_count_distinct_tails_from_each_node():
    chains = [["a", "x", "z"], ["b", "x", "z"], ["c", "y", "z"]]
    assert audit.suffix_images(chains) == [3, 2, 1]


def test_frozen_from_finds_a_constant_tail_but_never_the_answer_alone():
    assert audit.frozen_from([100, 80, 1, 1, 1], n_items=100) == 2
    assert audit.frozen_from([100, 80, 60, 1], n_items=100) == -1
    assert audit.frozen_from([10, 1, 1], n_items=10) == -1


def test_concentration_reads_top_share_and_entropy():
    n, top1, bits = audit.concentration(["a", "a", "b", "c"])
    assert n == 3
    assert top1 == 0.5
    assert math.isclose(bits, 1.5)
    assert math.isnan(audit.concentration([])[1])


def test_names_in_matches_whole_words_and_ignores_short_names():
    assert audit.names_in("What is the flag of Spain?", ["Spain"]) == ["Spain"]
    assert audit.names_in("Where is Spainville?", ["Spain"]) == []
    assert audit.names_in("Who wrote S?", ["S"]) == []


def test_leaks_catches_a_sub_question_naming_its_own_answer():
    nodes = [{"name": "Hotel X", "qid": "Q1"}, {"name": "Spain", "qid": "Q2"},
             {"name": "flag of Spain", "qid": "Q3"}]
    raw = {"question": "What is the flag of the country of Hotel X?",
           "sub_questions": ["What country is Hotel X in?", "What is the flag of Spain?"]}
    assert audit.leaks(raw, nodes) == (False, False, False, True)


def test_leaks_catches_a_bridge_in_the_composed_question():
    nodes = [{"name": "Burgers' equation", "qid": "Q1"}, {"name": "Burgers", "qid": "Q2"},
             {"name": "1895", "qid": None}]
    raw = {"question": "When was the namesake of Burgers' equation born?", "sub_questions": []}
    bridge, answer, _, _ = audit.leaks(raw, nodes)
    assert bridge and not answer


def test_flags_treat_nan_as_unmeasured_and_tier_item_errors_by_share():
    row = {"n_items": 1000, "item_errors": 3, "item_error_frac": 0.003, "top1_share": math.nan,
           "n_answers": 400, "revisit_frac": 0.9, "freq_exists": True, "meta_exists": True}
    got = audit.flags(row)
    assert "item_errors_minor" in got and "item_errors" not in got
    assert "revisit" in got
    assert "answer_guessable" not in got
    assert "item_errors" in audit.flags({**row, "item_errors": 50, "item_error_frac": 0.05})
    assert audit.tier("item_errors_minor") == "info"
    assert audit.tier("revisit") == "hard"
    assert audit.tier("answer_guessable") == "review"


def test_flags_read_a_csv_round_trip_the_same_as_the_dict_it_came_from():
    row = {"n_items": 500, "freq_exists": True, "meta_exists": False, "vague_pids": "P527",
           "top1_share": 0.6, "n_answers": 40, "shortcut_share": 0.5, "sub_leak_frac": 0.3}
    as_csv = {**row, "freq_exists": "True", "meta_exists": "False", "repeated_phrase": math.nan,
              "unaskable_pids": math.nan}
    assert audit.flags(row) == audit.flags(as_csv)
    assert {"no_freq_meta", "vague_relation", "answer_guessable", "shortcut",
            "sub_question_leak"} <= set(audit.flags(row))


def test_a_collapsed_answer_axis_is_not_also_reported_as_merely_guessable():
    got = audit.flags({"n_items": 500, "n_answers": 2, "top1_share": 0.9})
    assert "answer_collapsed" in got and "answer_guessable" not in got


def test_reflag_recomputes_the_flag_columns_from_stored_cells():
    frame = pd.DataFrame([{"split": "a", "n_items": 300, "revisit_frac": 0.9, "flags": "stale",
                           "freq_exists": True, "meta_exists": True},
                          {"split": "b", "n_items": 0, "flags": ""}])
    got = audit.reflag(frame)
    assert got.loc[0, "hard_flags"] == "revisit"
    assert got.loc[1, "flags"] == "empty_or_parallel"


def test_flags_separate_a_frozen_tail_from_a_narrow_one():
    base = {"n_items": 500, "freq_exists": True, "meta_exists": True}
    assert "frozen_tail" in audit.flags({**base, "frozen_from": 3, "tail_continuations": 2})
    narrow = audit.flags({**base, "frozen_from": -1, "tail_continuations": 6})
    assert "narrow_tail" in narrow and "frozen_tail" not in narrow
    assert "narrow_tail" not in audit.flags({**base, "frozen_from": -1, "tail_continuations": 400})


def _scan(split: str, questions: list[int], golds: list[int]) -> audit.Scan:
    return audit.Scan(row={"split": split, "n_items": len(questions)},
                      questions=np.array(questions, dtype="uint64"),
                      golds=np.array(golds, dtype="uint64"))


def test_cross_split_separates_a_conflicting_surface_from_a_duplicate():
    scans = [_scan("a", [1, 2, 3, 4], [10, 20, 30, 40]),
             _scan("b", [1, 2, 3, 9], [10, 20, 99, 90])]
    got = audit.cross_split(scans)
    assert got["a"]["duplicate_frac"] == 0.5
    assert got["a"]["duplicate_of"] == "b"
    assert got["a"]["surface_conflict_frac"] == 0.25
    assert got["b"]["surface_conflict_frac"] == 0.25


def test_dump_parser_reads_tuples_after_a_bare_insert_line_and_unescapes_titles():
    page = [
        "CREATE TABLE `page` (\n",
        "  `page_id` int(8) unsigned NOT NULL,\n",
        "  `page_namespace` int(11) NOT NULL,\n",
        "  `page_title` varbinary(255) NOT NULL,\n",
        "  `page_is_redirect` tinyint(1) unsigned NOT NULL,\n",
        "  `page_is_new` tinyint(1) unsigned NOT NULL\n",
        ") ENGINE=InnoDB;\n",
        "INSERT INTO `page` VALUES\n",
        "(10,0,'Bob\\'s_Burgers_(show)',1,0),\n",
        "(11,0,'AC/DC',0,0),(12,1,'Talk_page',1,0),(13,0,'AC\\\\DC',1,0);\n",
    ]
    pages = audit.parse_pages(audit.header_and_rows(page, "page", audit.PAGE_ROW))
    assert pages == {10: "Bob's Burgers (show)", 13: "AC\\DC"}
    redirect = [
        "CREATE TABLE `redirect` (\n",
        "  `rd_from` int(8) unsigned NOT NULL,\n",
        "  `rd_namespace` int(11) NOT NULL,\n",
        "  `rd_title` varbinary(255) NOT NULL\n",
        ") ENGINE=InnoDB;\n",
        "INSERT INTO `redirect` VALUES (10,0,'Bob\\'s_Burgers'),(13,0,'AC/DC'),(99,0,'X');\n",
    ]
    got = audit.parse_redirects(audit.header_and_rows(redirect, "redirect", audit.REDIRECT_ROW),
                                pages)
    assert got == {"Bob's Burgers (show)": "Bob's Burgers", "AC\\DC": "AC/DC"}


def test_resolve_relations_prefers_the_graph_and_breaks_a_tie_with_the_record():
    graph = [["P17"], ["P36", "P1376"], []]
    rels, source = audit.resolve_relations(
        "film_country_capital_year", 3, graph, {"P17>P1376>P571"}, {})
    assert rels == ["P17", "P1376", "P571"]
    assert source == "graph+recorded"


def test_resolve_relations_falls_back_to_the_slug_then_marks_unknown():
    rels, source = audit.resolve_relations("film_director_mystery", 2, [[], []], set(),
                                           {"director": "P57"})
    assert rels == ["P57", "?"]
    assert source == "tokens+unknown"


def test_token_relations_keeps_only_a_name_one_relation_dominates():
    recorded = {"film_country_capital": {"P17>P36"}, "book_country_capital": {"P17>P36"},
                "song_country_capital2": {"P495>P1376"}}
    got = audit.token_relations(recorded, purity=0.9)
    assert "country" not in got
    assert "capital" not in got
    assert audit.token_relations({"film_country": {"P17"}}) == {"country": "P17"}


def test_unanimous_is_the_relation_every_pair_shares():
    links = {("a", "b"): {"P17", "P495"}, ("c", "d"): {"P17"}}
    assert audit.unanimous(links, [("a", "b"), ("c", "d")]) == ["P17"]
    assert audit.unanimous(links, [("a", "b"), ("e", "f")]) == []


def _plan_frame() -> pd.DataFrame:
    rows = [
        ("frozen", 500, "frozen_tail;revisit", ""),
        ("loop", 500, "revisit", ""),
        ("big", 900, "duplicate_split", "small"),
        ("small", 400, "duplicate_split", "big"),
        ("conflict", 900, "surface_conflict", ""),
        ("clean", 300, "", ""),
    ]
    return pd.DataFrame([{"split": s, "hops": 5, "n_items": n, "hard_flags": h,
                          "duplicate_of": d, "freq_exists": True} for s, n, h, d in rows])


def test_plan_deletes_the_unrepairable_and_only_the_smaller_twin():
    plan = audit.plan_actions(_plan_frame()).set_index("split")
    assert plan.loc["frozen", "action"] == "delete"
    assert plan.loc["loop", "action"] == "decide"
    assert plan.loc["small", "action"] == "delete"
    assert plan.loc["big", "action"] == "keep"
    assert plan.loc["conflict", "action"] == "drop_items"
    assert plan.loc["clean", "action"] == "keep"
    assert "twin_of:big" in plan.loc["small", "reasons"]


def _item(iid: str, qids: list[str]) -> str:
    nodes = [{"name": q, "qid": q, "wiki_title": q} for q in qids]
    return json.dumps({"item_id": iid, "question": f"q {iid}", "nodes": nodes}) + "\n"


def test_rewrite_pool_drops_from_every_file_and_archives_what_it_changes(tmp_path):
    pool = tmp_path / "3-hop" / "a_b_c_d"
    pool.mkdir(parents=True)
    (pool / "items.jsonl").write_text(_item("x", ["Q1", "Q2", "Q1", "Q3"])
                                      + _item("y", ["Q4", "Q5", "Q6", "Q7"]))
    (pool / "items_sample.jsonl").write_text(_item("x", ["Q1", "Q2", "Q1", "Q3"]))
    pd.DataFrame({"item_id": ["x", "y"], "pv_node0": [1, 2]}).to_csv(pool / "freq_table.csv",
                                                                       index=False)
    (pool / "freq_table.meta.json").write_text(json.dumps({"rows": 2}))
    gone = audit.revisiting_items(pool / "items.jsonl")
    assert gone == {"x"}
    assert audit.rewrite_pool(pool, gone, "T") == (2, 1)
    assert [json.loads(ln)["item_id"] for ln in (pool / "items.jsonl").open()] == ["y"]
    assert (pool / "items_sample.jsonl").read_text() == ""
    assert list(pd.read_csv(pool / "freq_table.csv").item_id) == ["y"]
    meta = json.loads((pool / "freq_table.meta.json").read_text())
    assert meta["rows"] == 1 and meta["dropped_audit_rows"] == 1 and meta["audit_drop"] == "T"
    with gzip.open(pool / "items.jsonl.pre-audit-T.gz", "rt") as fh:
        assert len(fh.readlines()) == 2


def test_rewrite_pool_leaves_an_untouched_file_without_a_backup(tmp_path):
    pool = tmp_path / "2-hop" / "a_b_c"
    pool.mkdir(parents=True)
    (pool / "items.jsonl").write_text(_item("y", ["Q4", "Q5", "Q6"]))
    assert audit.rewrite_pool(pool, {"x"}, "T") == (1, 1)
    assert not list(pool.glob("*.pre-audit-*"))
