"""Offline unit tests for instance-driven metapath mining (no network)."""

import inspect
import sys
from dataclasses import fields

import pytest

from comptail.data import metapath, relgraph


def _prop(pid, dt="WikibaseItem", label=""):
    return relgraph.Property(pid=pid, label=label or pid, datatype=dt, n_rows=10_000,
                             n_subjects=5_000, n_objects=4_000, n_single=5_000,
                             n_sitelinked_subj=10_000, n_sitelinked_obj=10_000)


PROPS = {"P50": _prop("P50", label="author"), "P19": _prop("P19", label="place of birth"),
         "P571": _prop("P571", dt="Time", label="inception"),
         "P2002": _prop("P2002", dt="ExternalId", label="X username"),
         "P910": _prop("P910", label="topic's main category")}

WDT = "http://www.wikidata.org/prop/direct/"


def _binding(pids, support, heads, answers):
    row = {f"p{i}": {"value": f"{WDT}{p}"} for i, p in enumerate(pids, 1)}
    row.update(support={"value": str(support)}, heads={"value": str(heads)},
               answers={"value": str(answers)})
    return row


def _heads(n, cls="Q5"):
    return [metapath.Head(qid=f"Q{1000 + i}", head_class=cls) for i in range(n)]


def _walk(monkeypatch, bindings, heads=None, hops=2, literal=False):
    seen: list[str] = []

    def _fake(query, **kw):
        seen.append(query)
        return bindings

    monkeypatch.setattr(metapath, "run_sparql", _fake)
    rows = metapath.walk_batch(heads or _heads(50), hops, literal=literal, props=PROPS)
    return rows, seen


def test_a_metapath_is_counted_from_real_instances_rather_than_from_the_schema(monkeypatch):
    """`support` is an observation count, so it carries the head sample it was counted over."""
    rows, _ = _walk(monkeypatch, [_binding(["P50", "P19"], 61, 50, 44)])
    assert len(rows) == 1
    m = rows[0]
    assert (m.relations, m.support, m.heads, m.answers) == ("P50>P19", 61, 50, 44)
    # The denominators are what let a count be read as a rate at all.
    assert m.sampled_heads == 50 and m.head_rate == 1.0 and m.answer_rate == 0.88
    assert m.fanout == 1.22 and m.head_class == "Q5"


def test_the_walk_never_leaves_the_sitelinked_subgraph(monkeypatch):
    _, seen = _walk(monkeypatch, [], hops=2)
    q = seen[0]
    assert q.count("schema:about") == 2 and q.count("schema:isPartOf") == 2
    assert "VALUES ?n0" in q and "GROUP BY ?p1 ?p2" in q
    # A literal terminal cannot carry a sitelink, so only the hops before it require one.
    _, lit = _walk(monkeypatch, [], hops=2, literal=True)
    assert lit[0].count("schema:about") == 1 and "isLiteral(?n2)" in lit[0]


def test_an_unaskable_relation_is_dropped_on_arrival_rather_than_counted(monkeypatch):
    rows, _ = _walk(monkeypatch, [_binding(["P50", "P910"], 99, 50, 44),
                                  _binding(["P50", "P19"], 61, 50, 44)])
    assert [m.relations for m in rows] == ["P50>P19"]


def test_only_a_comparable_terminal_is_read_as_a_compare_shape(monkeypatch):
    """An external id is a literal too, and a question cannot be ordered on one."""
    rows, _ = _walk(monkeypatch, [_binding(["P50", "P571"], 61, 50, 44),
                                  _binding(["P50", "P2002"], 61, 50, 44)], literal=True)
    assert [(m.relations, m.shape) for m in rows] == [("P50>P571", "compare")]


def test_a_path_is_summed_across_the_disjoint_head_batches_it_was_seen_in():
    a = metapath.Metapath(relations="P50>P19", head_class="Q5", support=60, heads=50,
                          answers=44, sampled_heads=50, measured_at="2026-08-18T10:00:00")
    b = metapath.Metapath(relations="P50>P19", head_class="Q5", support=40, heads=30,
                          answers=28, sampled_heads=50, measured_at="2026-08-18T10:01:00")
    other = metapath.Metapath(relations="P50>P19", head_class="Q11424", support=5, heads=5,
                              answers=5, sampled_heads=50)
    got = {(m.relations, m.head_class): m for m in metapath.aggregate([a, b, other])}
    merged = got[("P50>P19", "Q5")]
    assert (merged.support, merged.heads, merged.sampled_heads) == (100, 80, 100)
    # Distinct answers cannot be summed across batches, so the larger one is the honest bound.
    assert merged.answers == 44
    # The other head class stays its own row, one skeleton being several pools.
    assert got[("P50>P19", "Q11424")].heads == 5


def test_the_class_stratified_draw_needs_no_pageview_client():
    """The default stratification is free of `freq/` entirely, so no axis is selected on."""
    assert "comptail.freq" not in str(sys.modules.get("comptail.data.metapath", ""))
    assert not any(n.startswith("comptail.freq") for n in vars(metapath) if not n.startswith("_"))
    sizes = {"Q5": 9_000_000, "Q11424": 400_000, "Q_tiny": 12, "not_a_class": 10 ** 9}
    assert metapath.head_classes(sizes, 0) == ["Q5", "Q11424"]
    assert metapath.head_classes(sizes, 1) == ["Q5"]


def test_a_class_is_drawn_across_its_whole_extension_and_never_off_the_front(monkeypatch):
    """A bare `LIMIT` is fame order, which is the trap the whole popularity axis rests on."""
    seen: list[str] = []
    monkeypatch.setattr(metapath, "run_sparql", lambda q, **kw: seen.append(q) or [])
    metapath.sample_class("Q5", 80, offsets=4, extent=10_000)
    draws = [q for q in seen if "OFFSET" in q]
    offsets = [int(q.rsplit("OFFSET", 1)[1]) for q in draws]
    # Twenty per offset, so the four spread over the whole 10,000 rather than sitting on its front.
    assert offsets == [0, 3_327, 6_653, 9_980]
    assert all("SELECT DISTINCT ?t ?n0" in q for q in draws)


def test_a_class_narrower_than_the_draw_still_yields_a_first_offset(monkeypatch):
    """A span of zero must not turn into a negative offset or a division by zero."""
    seen: list[str] = []
    monkeypatch.setattr(metapath, "run_sparql", lambda q, **kw: seen.append(q) or [])
    metapath.sample_class("Q_tiny", 80, offsets=4, extent=5)
    assert [int(q.rsplit("OFFSET", 1)[1]) for q in seen if "OFFSET" in q] == [0, 0, 0, 0]


def test_metapath_support_restricts_the_skeleton_ranking_without_writing_skeleton_rows(tmp_path):
    """Mined support is a `keep=` filter, so it never touches `est_pool`'s ordering."""
    path = tmp_path / "metapaths.csv"
    relgraph.write_rows(path, [
        {"relations": "P50>P19", "head_class": "Q5", "support": 400, "heads": 300, "answers": 200,
         "terminal_dt": "", "sampled_heads": 400, "measured_at": ""},
        {"relations": "P50>P19", "head_class": "Q11424", "support": 300, "heads": 200,
         "answers": 150, "terminal_dt": "", "sampled_heads": 400, "measured_at": ""},
        {"relations": "P86>P19", "head_class": "Q5", "support": 20, "heads": 18, "answers": 15,
         "terminal_dt": "", "sampled_heads": 400, "measured_at": ""},
    ], list(metapath._PATH_FIELDS))
    keep = metapath.has_support(500, path)
    # The two head classes' support is one path's, so it sums across them.
    assert keep({"relations": "P50>P19"}) is True
    assert keep({"relations": "P86>P19"}) is False
    assert keep({"relations": "P57>P19"}) is False


def test_a_batch_holds_one_head_class_so_the_class_is_never_grouped_on():
    heads = _heads(500, "Q5") + _heads(30, "Q11424")
    got = list(metapath.batches(heads, size=200))
    assert [len(b) for b in got] == [200, 200, 100, 30]
    assert all(len({h.head_class for h in b}) == 1 for b in got)


def test_a_grown_unaskable_table_takes_effect_on_a_count_without_re_walking():
    """The check is re-run at aggregation, the walk's own filter having used the older table."""
    seen = metapath.Metapath(relations="P50>P910", head_class="Q5", support=900, heads=400,
                             answers=300, sampled_heads=400)
    fine = metapath.Metapath(relations="P50>P19", head_class="Q5", support=400, heads=400,
                             answers=300, sampled_heads=400)
    assert [m.relations for m in metapath.aggregate([seen, fine])] == ["P50>P19"]


def test_a_deep_level_binds_its_prefix_rather_than_walking_every_predicate():
    """Past `FREE_HOPS` the unbound walk does not return, so the beam travels in a VALUES block."""
    q = metapath.walk_query(["Q1"], 4, literal=False, prefixes=[("P50", "P19", "P17")])
    assert "VALUES (?p1 ?p2 ?p3) { (wdt:P50 wdt:P19 wdt:P17) }" in q
    assert "GROUP BY ?p1 ?p2 ?p3 ?p4" in q and q.count("schema:about") == 4
    # A free level is byte-identical to what the unbound walk always emitted.
    assert metapath.walk_query(["Q1"], 2, literal=False) == metapath.walk_query(
        ["Q1"], 2, literal=False, prefixes=[])


def test_a_prefix_of_the_wrong_length_is_refused_rather_than_silently_misgrouped():
    with pytest.raises(ValueError, match="3 pids"):
        metapath.walk_query(["Q1"], 4, literal=False, prefixes=[("P50", "P19")])


def test_a_path_that_doubles_back_is_never_counted():
    """A there-and-back path is answerable in fewer hops than it claims, the defect eponymy is."""
    inv = {("P36", "P1376"), ("P1376", "P36")}
    assert metapath.doubles_back(("P50", "P19", "P36", "P1376"), inv).startswith("inverse_pair")
    assert metapath.doubles_back(("P50", "P19", "P36"), inv) == ""
    assert metapath.doubles_back(("P50", "P50"), inv).startswith("same_property")
    # A ladder may repeat, which is the one carve-out, and only up to its own depth limit.
    assert metapath.doubles_back(("P131", "P131", "P131"), inv) == ""
    assert metapath.doubles_back(("P131",) * 4, inv).startswith("repeat")
    # A non-adjacent repeat is still a loop, ladder or not.
    assert metapath.doubles_back(("P19", "P17", "P19"), inv).startswith("repeat")


def test_the_beam_carries_only_the_paths_a_count_would_have_kept():
    """The frontier gates are the board's gates, so nothing is extended that would be dropped."""
    def _m(rel, answers, heads=400, support=400, dt=""):
        return metapath.Metapath(relations=rel, head_class="Q5", support=support, heads=heads,
                                 answers=answers, terminal_dt=dt, sampled_heads=400)

    rows = [_m("P50>P19", 300), _m("P50>P17", 350), _m("P50>P571", 380, dt="Time"),
            _m("P50>P106", 5), _m("P50>P27", 300, support=3_000)]
    got = metapath.frontier(rows, beam=2)
    # Ranked by answers, the literal terminal excluded (it ends the path), the collapsed answer
    # axis and the fanned-out path dropped by the same gates `count` applies.
    assert got == [("P50", "P17"), ("P50", "P19")]
    assert metapath.frontier(rows, beam=0) == [("P50", "P17"), ("P50", "P19")]


def _fake_level(monkeypatch, seen):
    """A walk whose every level returns one path per bound prefix, so the beam is observable."""
    def _run(query, **kw):
        seen.append(query)
        hops = len(query.split("GROUP BY")[1].split())
        pre = ("P50", "P19", "P17", "P36", "P131", "P625", "P17")[:hops - 1]
        return [_binding([*pre, f"P{900 + hops}"], 400, 400, 300)]
    monkeypatch.setattr(metapath, "run_sparql", _run)


def test_the_beam_of_one_level_is_what_the_next_level_binds(monkeypatch, tmp_path):
    seen: list[str] = []
    _fake_level(monkeypatch, seen)
    monkeypatch.setattr(metapath, "_INVERSE", set())
    out = tmp_path / "edges.csv"
    metapath.run_walk(_heads(10), out, hops=4, free_hops=2, beam=5)
    deep = [q for q in seen if "GROUP BY ?p1 ?p2 ?p3 ?p4" in q]
    # The 3-hop level's own winner is what the 4-hop level binds, rather than a fresh free walk.
    assert deep and all("VALUES (?p1 ?p2 ?p3) { (wdt:P50 wdt:P19 wdt:P903) }" in q for q in deep)
    assert all("VALUES (?p1" not in q for q in seen if "GROUP BY ?p1 ?p2\n" in q)


def test_a_class_whose_beam_empties_stops_instead_of_walking_deeper(monkeypatch, tmp_path):
    monkeypatch.setattr(metapath, "run_sparql", lambda q, **kw: [])
    monkeypatch.setattr(metapath, "_INVERSE", set())
    out = tmp_path / "edges.csv"
    assert metapath.run_walk(_heads(10), out, hops=8, free_hops=2, beam=5) == 0


def test_a_resumed_walk_reads_its_beam_off_the_deepest_level_on_disk(tmp_path):
    out = tmp_path / "edges.csv"
    metapath.append_metapaths([
        metapath.Metapath(relations="P50>P19>P17", head_class="Q5", support=400, heads=400,
                          answers=300, sampled_heads=400),
        metapath.Metapath(relations="P50>P19", head_class="Q5", support=400, heads=400,
                          answers=390, sampled_heads=400),
    ], out)
    got = metapath.seed_frontiers(out, ["Q5", "Q11424"], hops=3, beam=5)
    # The 2-hop row is a shallower level and is not a prefix for the level past 3.
    assert got == {"Q5": [("P50", "P19", "P17")], "Q11424": []}


def test_a_deep_level_asks_only_its_terminal_for_an_article():
    """The sitelink join count is what decides the query plan, so it is what a deep level cuts."""
    assert metapath.level_sitelinks(4) == () and metapath.level_sitelinks(5) == (5,)
    # Past the band the intermediate blowup outweighs the join count, so every node prunes again.
    assert metapath.level_sitelinks(6) == () and metapath.level_sitelinks(8) == ()
    q = metapath.walk_query(["Q1"], 5, literal=False, sitelink_nodes=(5,))
    assert q.count("schema:about") == 1 and "?a5 schema:about ?n5" in q
    # Every chain hop is still there; it is the article join alone that is reduced.
    assert q.count("?p") > 5 and "?n4 ?p5 ?n5" in q
    # A literal terminal carries no article, so a reduced deep level asks for none at all.
    assert metapath.walk_query(["Q1"], 5, literal=True,
                               sitelink_nodes=(5,)).count("schema:about") == 0


def test_a_levels_beam_is_split_across_queries_rather_than_sent_as_one_block():
    got = metapath.prefix_chunks([("P50",), ("P19",), ("P17",)], 2)
    assert got == [(("P50",), ("P19",)), (("P17",),)]
    # No beam at all is one query with no VALUES block, which is what a free level issues.
    assert metapath.prefix_chunks([], 2) == [()]
    assert metapath.prefix_chunks([("P50",), ("P19",)], 0) == [(("P50",), ("P19",))]


def test_a_row_records_the_article_join_it_was_counted_under(monkeypatch):
    rows, _ = _walk(monkeypatch, [_binding(["P50", "P19"], 61, 50, 44)])
    assert rows[0].sitelinks == "all"
    monkeypatch.setattr(metapath, "run_sparql", lambda q, **kw: [
        _binding(["P50", "P19", "P17", "P36", "P131"], 61, 50, 44)])
    deep = metapath.walk_batch(_heads(50), 5, literal=False, props=PROPS, sitelink_nodes=(5,))
    assert deep[0].sitelinks == "5"


def test_a_widened_row_migrates_the_header_instead_of_misaligning_the_file(tmp_path):
    """A part file written before a column existed must not take an append row-for-row."""
    path = tmp_path / "metapath_edges.csv"
    old = [f.name for f in fields(metapath.Metapath) if f.name != "sitelinks"]
    relgraph.write_rows(path, [{n: "" for n in old} | {
        "relations": "P50>P19", "head_class": "Q5", "support": "400", "heads": "300",
        "answers": "200", "sampled_heads": "400"}], old)
    metapath.append_metapaths([metapath.Metapath(relations="P57>P19", head_class="Q11424",
                                                 support=9, heads=9, answers=9, sitelinks="all")],
                              path)
    got = {m.relations: m for m in metapath.load_metapaths(path)}
    assert got["P50>P19"].heads == 300 and got["P50>P19"].sitelinks == ""
    assert got["P57>P19"].sitelinks == "all" and got["P57>P19"].support == 9


def test_two_counts_under_different_article_joins_do_not_read_as_one():
    """A reduced join makes a count optimistic, so the aggregate must not inherit `all` from the
    row that happened to arrive first.
    """
    def _m(joins):
        return metapath.Metapath(relations="P50>P19>P17>P36>P131", head_class="Q5", support=100,
                                 heads=100, answers=60, sampled_heads=100, sitelinks=joins)

    assert metapath.aggregate([_m("5"), _m("5")])[0].sitelinks == "5"
    assert metapath.aggregate([_m("all"), _m("5")])[0].sitelinks == "mixed"


def test_a_resume_off_the_last_free_level_seeds_the_first_beam_level(monkeypatch, tmp_path):
    """The level that ends a free walk is the one the first bound level reads, so a run resumed
    exactly there must not come back with an empty beam.
    """
    out = tmp_path / "edges.csv"
    metapath.append_metapaths([metapath.Metapath(relations="P50>P19", head_class="Q5", support=400,
                                                 heads=400, answers=300, sampled_heads=400)], out)
    seen: list[str] = []
    _fake_level(monkeypatch, seen)
    monkeypatch.setattr(metapath, "_INVERSE", set())
    metapath.run_walk(_heads(10), out, hops=3, free_hops=2, beam=5, resume=True)
    assert seen and all("VALUES (?p1 ?p2) { (wdt:P50 wdt:P19) }" in q for q in seen)


def test_a_class_left_behind_by_a_mid_level_stop_is_not_dropped_on_resume(monkeypatch, tmp_path):
    """A walk stopped mid-level leaves its classes at different depths, so the resume reads each
    class' own deepest level and a file-wide maximum would drop every class behind it for good.
    """
    out = tmp_path / "edges.csv"
    metapath.append_metapaths([
        metapath.Metapath(relations="P50>P19>P17", head_class="Q5", support=400, heads=400,
                          answers=300, sampled_heads=400),
        metapath.Metapath(relations="P50>P19", head_class="Q11424", support=400, heads=400,
                          answers=300, sampled_heads=400),
    ], out)
    assert metapath.levels_done(out) == {"Q5": 3, "Q11424": 2}
    seen: list[str] = []
    _fake_level(monkeypatch, seen)
    monkeypatch.setattr(metapath, "_INVERSE", set())
    metapath.run_walk([*_heads(4, "Q5"), *_heads(4, "Q11424")], out, hops=4, free_hops=2, beam=5,
                      resume=True)
    # The class a level behind is walked at 3 while the one ahead of it goes straight to 4.
    assert any("GROUP BY ?p1 ?p2 ?p3\n" in q for q in seen)
    assert metapath.levels_done(out) == {"Q5": 4, "Q11424": 4}


def test_a_dead_ended_class_does_not_stop_a_class_still_ahead_of_it(monkeypatch, tmp_path):
    """One class' beam emptying at the level a behind class needs must not halt the whole shard —
    a class already past that level still has levels left to walk toward the target depth.
    """
    out = tmp_path / "edges.csv"
    metapath.append_metapaths([
        # Q11424 dead-ends at 2: its only row fails the answer-rate gate, so its beam is empty.
        metapath.Metapath(relations="P50>P19", head_class="Q11424", support=400, heads=400,
                          answers=1, sampled_heads=400),
        metapath.Metapath(relations="P50>P19>P17>P36>P131", head_class="Q5", support=400,
                          heads=400, answers=300, sampled_heads=400),
    ], out)
    seen: list[str] = []
    _fake_level(monkeypatch, seen)
    monkeypatch.setattr(metapath, "_INVERSE", set())
    metapath.run_walk([*_heads(4, "Q5"), *_heads(4, "Q11424")], out, hops=7, free_hops=2, beam=5,
                      resume=True)
    # Q5 reaches depth 7 despite Q11424 never carrying a beam past its stalled depth 2.
    assert metapath.levels_done(out) == {"Q5": 7, "Q11424": 2}


def test_every_part_file_streams_rather_than_being_read_into_one_list(tmp_path):
    """The walk writes ~1.5M rows, so a reader that only folds them must hold none of the file."""
    for i, rel in enumerate(("P50>P19", "P50>P571")):
        metapath.append_metapaths(
            [metapath.Metapath(relations=rel, head_class="Q5", support=400, heads=200, answers=120,
                               sampled_heads=1_000)],
            tmp_path / f"metapath_edges.part-{i}.csv")
    stream = metapath.iter_all_edges(tmp_path)
    assert inspect.isgenerator(stream)
    assert [m.relations for m in stream] == ["P50>P19", "P50>P571"]
    assert metapath.load_all_edges(tmp_path) == list(metapath.iter_all_edges(tmp_path))


def test_a_fold_over_head_classes_belongs_to_no_one_class_and_says_so():
    """Summing the strata is the whole-graph read; the two counts that cannot be summed still are
    not.
    """
    rows = [metapath.Metapath(relations="P50>P19", head_class="Q5", support=400, heads=200,
                              answers=120, sampled_heads=1_000),
            metapath.Metapath(relations="P50>P19", head_class="Q11424", support=150, heads=50,
                              answers=90, sampled_heads=400)]
    folded = metapath.aggregate(rows, by_class=False)
    assert len(folded) == 1
    assert folded[0].head_class == ""
    assert (folded[0].heads, folded[0].sampled_heads) == (250, 1_400)
    # Distinct answers are the one count a fold cannot add, two strata answering alike.
    assert folded[0].answers == 120
    # A path only one class observed keeps that class' name, the fold having nothing to fold.
    assert metapath.aggregate(rows[:1], by_class=False)[0].head_class == "Q5"


def test_the_walked_denominator_is_the_class_draw_not_the_batches_a_path_turned_up_in():
    """`sampled_heads` counts only the batches that saw the path, which reads a rare path as far
    better covered than it is — 57.2% of the real table's rows understate their own draw.
    """
    rows = [metapath.Metapath(relations="P50>P19", head_class="Q5", support=400, heads=200,
                              answers=120, sampled_heads=400),
            metapath.Metapath(relations="P50>P569", head_class="Q5", support=8, heads=4,
                              answers=4, sampled_heads=4)]
    walked = metapath.heads_walked(rows)
    assert walked[("Q5", 2)] == 400
    # The rare path's own row says it covers everything; the class' draw says it covers 1%.
    assert rows[1].head_rate == 1.0
    assert rows[1].heads / walked[("Q5", 2)] == 0.01


def test_a_projection_scales_each_stratums_rate_by_the_population_it_was_drawn_from():
    """The observed rate is over one class' enwiki extent, so that extent is what it scales by."""
    strata = [metapath.Metapath(relations="P50>P19", head_class="Q5", support=100, heads=50,
                                answers=40, sampled_heads=500),
              metapath.Metapath(relations="P50>P19", head_class="Q11424", support=20, heads=10,
                                answers=8, sampled_heads=500)]
    walked = metapath.heads_walked(strata)
    extents = {"Q5": 1_000_000, "Q11424": 100_000}
    assert metapath.project_heads(strata, extents, walked) == 100_000 + 2_000
    # A class nobody measured an extent for contributes nothing rather than a guess.
    assert metapath.project_heads(strata, {"Q5": 1_000_000}, walked) == 100_000
    assert metapath.project_heads(strata, {}, walked) == 0.0
