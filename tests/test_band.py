"""The popularity-band screen: its arithmetic, its csv round trip and the query it draws with."""

from __future__ import annotations

import csv
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from comptail.data import band


def _report(**kw) -> band.BandReport:
    base = dict(key="k", relations="P1>P2", pool=1000, valid=100)
    return band.BandReport(**{**base, **kw})


def test_counts_from_logs_bins_each_decade():
    counts = band.counts_from_logs(np.array([3.0, 3.9, 4.1, 6.99]))
    assert counts[3] == 2
    assert counts[4] == 1
    assert counts[6] == 1
    assert sum(counts.values()) == 4


def test_counts_from_logs_clips_rather_than_dropping_an_extreme():
    counts = band.counts_from_logs(np.array([-1.0, 42.0]))
    assert counts[band.DECADES[0]] == 1
    assert counts[band.DECADES[-1]] == 1


def test_projection_scales_the_sample_to_the_measured_pool():
    rep = _report(n_d3=10, n_d4=40, n_d5=40, n_d6=10)
    assert rep.projected()[3] == pytest.approx(100.0)
    assert rep.weakest() == pytest.approx(100.0)
    assert rep.spans()


def test_a_decade_below_the_floor_does_not_span():
    rep = _report(pool=100, n_d3=1, n_d4=49, n_d5=40, n_d6=10)
    assert rep.projected()[3] == pytest.approx(1.0)
    assert not rep.spans()


def test_an_errored_candidate_never_spans():
    rep = _report(n_d3=25, n_d4=25, n_d5=25, n_d6=25, error="ReadTimeout")
    assert not rep.spans()


def test_an_unsampled_candidate_projects_nan_rather_than_zero():
    rep = _report(valid=0)
    assert np.isnan(rep.projected()[3])
    assert not rep.spans()


def test_span_dex_is_the_measured_percentile_range():
    assert _report(p05_log=3.1, p95_log=6.4).span_dex == pytest.approx(3.3)


def test_report_survives_the_csv_round_trip(tmp_path):
    rep = _report(n_d3=7, p05_log=3.25, terminal_literal=True, seconds=1.5)
    out = tmp_path / "band.csv"
    band.append_report(out, rep)
    band.append_report(out, _report(key="other"))
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    back = band.report_from_row(rows[0])
    for name, value in asdict(rep).items():
        got = getattr(back, name)
        if isinstance(value, float):
            assert np.isclose(got, value, equal_nan=True)
        else:
            assert got == value


def test_an_empty_cell_reads_as_the_field_default():
    rep = band.report_from_row({"key": "k", "relations": "P1"})
    assert rep.pool == 0
    assert np.isnan(rep.p05_log)
    assert rep.terminal_literal is False


def test_a_real_measurement_beats_an_error_row_from_another_shard(tmp_path):
    band.append_report(tmp_path / "band.part-0.csv", _report(error="ReadTimeout"))
    band.append_report(tmp_path / "band.part-1.csv", _report(n_d3=25))
    assert band.load_reports(tmp_path)["k"].error == ""


def test_an_error_row_never_replaces_a_measurement(tmp_path):
    band.append_report(tmp_path / "band.part-0.csv", _report(n_d3=25))
    band.append_report(tmp_path / "band.part-1.csv", _report(error="ReadTimeout"))
    assert band.load_reports(tmp_path)["k"].n_d3 == 25


def _pops() -> dict[str, band.RelPop]:
    return {
        "P1": band.RelPop(pid="P1", subj_p50_log=3.0, obj_p50_log=3.0),
        "P2": band.RelPop(pid="P2", subj_p50_log=3.0, obj_p50_log=7.0),
    }


def test_predicted_centre_averages_the_head_and_every_object_median():
    # Head 3.0, then P1's objects at 3.0 and P2's at 7.0 is a three-node mean of 13/3.
    assert band.predicted_center(["P1", "P2"], _pops()) == pytest.approx(13.0 / 3.0)


def test_an_unmeasured_relation_makes_the_centre_nan_rather_than_a_guess():
    assert np.isnan(band.predicted_center(["P1", "P99"], _pops()))


def test_a_literal_terminal_contributes_no_node_to_the_centre():
    # P99 has no entity object to weigh, so the centre is the head plus P1's objects alone.
    centre = band.predicted_center(["P1", "P99"], _pops(), literals=frozenset({"P99"}))
    assert centre == pytest.approx(3.0)


def test_prerank_puts_the_path_nearest_the_band_centre_first():
    frame = pd.DataFrame([
        {"relations": "P2>P2", "answers": 999},
        {"relations": "P1>P1", "answers": 1},
    ])
    assert list(band.prerank(frame, _pops(), 3.0).relations) == ["P1>P1", "P2>P2"]


def test_prerank_ranks_an_unpredictable_path_last_rather_than_dropping_it():
    frame = pd.DataFrame([
        {"relations": "P99>P99", "answers": 999},
        {"relations": "P1>P1", "answers": 1},
    ])
    assert list(band.prerank(frame, _pops(), 3.0).relations) == ["P1>P1", "P99>P99"]


def test_titled_chains_drops_a_chain_whose_node_has_no_article(monkeypatch):
    monkeypatch.setattr(
        band, "_titles_map_qlever",
        lambda qids, session: {"Q1": ("One", "One"), "Q2": ("Two", "Two")},
    )
    kept = band.titled_chains([("Q1", "Q2"), ("Q1", "Q3")])
    assert kept == [("One", "Two")]


def test_the_sample_selects_every_entity_node_not_only_the_joined_ones(monkeypatch):
    from comptail.data.chains import CHAIN_SPECS

    spec = next(s for s in CHAIN_SPECS.values() if s.sitelink_nodes)
    seen: list[str] = []

    def fake(query, **kw):
        seen.append(query)
        return []

    monkeypatch.setattr(band, "run_sparql", fake)
    band.sample_chain_qids(spec, 10_000, 80)
    assert len(seen) == band.SAMPLE_BATCHES
    for i in range(spec.n_entity_nodes):
        assert f"?n{i}" in seen[0].split("WHERE")[0]
    # The offsets have to spread across the whole result, or the draw is its alphabetical head.
    assert "OFFSET 0\n" in seen[0]
    assert "OFFSET 0\n" not in seen[-1]


def test_the_sample_asks_for_no_titles_so_a_deep_join_stays_cheap(monkeypatch):
    from comptail.data.chains import CHAIN_SPECS

    spec = next(iter(CHAIN_SPECS.values()))
    seen: list[str] = []
    monkeypatch.setattr(band, "run_sparql", lambda query, **kw: seen.append(query) or [])
    band.sample_chain_qids(spec, 100, 8)
    assert "schema:name" not in seen[0]


def test_the_head_screen_falls_back_to_the_membership_test_when_the_triple_cannot_answer(
    monkeypatch,
):
    from comptail.data.chains import CHAIN_SPECS

    spec = CHAIN_SPECS["film_director_birthplace"]
    seen: list[bool] = []

    def fake(_spec, session, timeout_s, retries, head_filter=False):
        seen.append(head_filter)
        if not head_filter:
            raise TimeoutError("read timed out")
        return 100, 90

    monkeypatch.setattr(band.screen, "pool_size", fake)
    assert band.counted_pool(spec, None, 60.0, 1) == (90, True)
    assert seen == [False, True]


def test_a_chain_with_no_head_screen_has_nothing_to_fall_back_to(monkeypatch):
    from comptail.data.chains import CHAIN_SPECS

    spec = next(s for s in CHAIN_SPECS.values() if not s.head_type_include)

    def fake(*a, **kw):
        raise TimeoutError("read timed out")

    monkeypatch.setattr(band.screen, "pool_size", fake)
    with pytest.raises(TimeoutError):
        band.counted_pool(spec, None, 60.0, 1)


def test_the_two_head_screen_forms_select_the_same_heads_differently(monkeypatch):
    from comptail.data.chains import CHAIN_SPECS

    spec = CHAIN_SPECS["film_director_birthplace"]
    triple = spec.where_lines(titles=False)
    membership = spec.where_lines(titles=False, head_filter=True)
    # The default form binds the head class before the chain; the fallback tests it at the end.
    assert triple[0].startswith("  VALUES ?headKind")
    assert "FILTER EXISTS" not in "\n".join(triple)
    assert membership[0].startswith("  ?n0Article")
    assert "FILTER EXISTS {" in "\n".join(membership)
    assert "wd:Q11424" in "\n".join(membership)


def test_a_report_written_before_a_column_existed_is_migrated_not_sheared(tmp_path):
    out = tmp_path / "band.csv"
    narrow = [f for f in band._FIELDS if f != "head_filter"]
    old = asdict(_report(key="old", n_d3=11))
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=narrow)
        writer.writeheader()
        writer.writerow({k: v for k, v in old.items() if k in narrow})
    band.append_report(out, _report(key="new", head_filter=True))
    back = band.load_reports(tmp_path)
    assert back["old"].n_d3 == 11
    # The column the old row predates reads as its default, never as the next column's value.
    assert back["old"].head_filter is False
    assert back["new"].head_filter is True


def test_the_shards_partition_the_candidate_list_exactly_once():
    pairs = [(f"spec{i}", "") for i in range(10)]
    blocks = [band._block(pairs, i, 4) for i in range(4)]
    assert [x for b in blocks for x in b] == pairs
    assert len({x for b in blocks for x in b}) == len(pairs)


def test_one_shard_takes_everything_when_it_is_the_only_one():
    pairs = [(f"spec{i}", "") for i in range(5)]
    assert band._block(pairs, 0, 1) == pairs


def test_a_shard_past_the_end_of_a_short_list_is_empty_not_an_error():
    assert band._block([("only", "")], 3, 4) == []


def _promo(**kw) -> band.Promotion:
    base = dict(key="k", relations="P1>P2", n_hops=2)
    return band.Promotion(**{**base, **kw})


def test_a_promotion_round_trips_through_its_csv(tmp_path):
    out = tmp_path / "promoted.csv"
    promo = _promo(items=500, freq_rows=500, question="Where was the author of X born?")
    band.append_promotion(out, promo)
    assert band.load_promotions(out) == {"k": promo}


def test_a_build_spec_drops_the_reduced_article_join(tmp_path):
    from comptail.data.chains import CHAIN_SPECS

    spec = next(s for s in CHAIN_SPECS.values() if s.sitelink_nodes)
    # A reduced join measures a chain but cannot build one, so promotion restores every node.
    assert band.buildable(spec).sitelink_nodes == ()
    assert band.buildable(spec).sitelink_indices == tuple(range(spec.n_entity_nodes))


def test_only_spanning_unbuilt_candidates_are_promotable(tmp_path, monkeypatch):
    band.append_report(tmp_path / "band.part-0.csv", _report(key="spans", n_d3=25, n_d4=25,
                                                             n_d5=25, n_d6=25))
    band.append_report(tmp_path / "band.part-1.csv", _report(key="thin", pool=100, n_d3=1,
                                                             n_d4=49, n_d5=40, n_d6=10))
    band.append_report(tmp_path / "band.part-2.csv",
                       band.BandReport(key="built", relations="", pool=1000, valid=100,
                                       n_d3=25, n_d4=25, n_d5=25, n_d6=25))
    monkeypatch.setattr(band, "built_splits", lambda: [])
    monkeypatch.setattr(band, "load_promotions", lambda *a, **k: {})
    keys = [r.key for r in band.promotable(root=tmp_path)]
    # "thin" misses a decade; "built" carries no relations, so it is a pool and not a candidate.
    assert keys == ["spans"]


def test_a_candidate_already_on_disk_is_not_promoted_again(tmp_path, monkeypatch):
    band.append_report(tmp_path / "band.part-0.csv", _report(key="spans", n_d3=25, n_d4=25,
                                                             n_d5=25, n_d6=25))
    monkeypatch.setattr(band, "built_splits", lambda: [("spans", 2)])
    monkeypatch.setattr(band, "load_promotions", lambda *a, **k: {})
    assert band.promotable(root=tmp_path) == []


def test_a_candidate_already_promoted_is_not_rebuilt(tmp_path, monkeypatch):
    band.append_report(tmp_path / "band.part-0.csv", _report(key="spans", n_d3=25, n_d4=25,
                                                             n_d5=25, n_d6=25))
    monkeypatch.setattr(band, "built_splits", lambda: [])
    monkeypatch.setattr(band, "load_promotions", lambda *a, **k: {"spans": _promo(key="spans")})
    assert band.promotable(root=tmp_path) == []


def _spec(relations, question):
    """A minimal two-hop ChainSpec, built rather than mutated so the validator accepts it."""
    from comptail.data.chains import ChainSpec

    return ChainSpec(
        relations=tuple(relations), node_names=("alpha", "beta", "gamma"),
        question_tmpl=question,
        sub_q_tmpls=("What is of {alpha}?", "What is of {beta}?"),
    )


def test_the_office_of_the_office_doubling_no_longer_renders_at_all():
    from comptail.data.relgraph import PHRASINGS

    nested = PHRASINGS["P1308"][1].format(x=PHRASINGS["P1313"][1].format(x="{alpha}"))
    assert nested == "the holder of the office of the head of government of {alpha}"
    assert band.question_defects(_spec(("P1313", "P1308"), f"Who is {nested}?")) == ()


def test_a_ladder_relation_repeating_is_not_a_repeated_phrase_defect():
    from comptail.data.relgraph import LADDER_PIDS

    pid = next(iter(LADDER_PIDS))
    laddered = _spec((pid, pid), "What is the area containing the area containing {alpha}?")
    # The nesting IS the question at a ladder relation, so its repetition is not a defect.
    assert not any(d.startswith("repeated_phrase") for d in band.question_defects(laddered))


def test_any_repeated_hop_explains_its_own_repeated_phrase_not_just_a_ladder_pid():
    # An ancestor ladder is the one family that spans the band at depth, and P22 is not a
    # LADDER_PID, so keying the exemption on that set dropped exactly it.
    ancestors = _spec(("P22", "P22"), "Who is the father of the father of {alpha}?")
    assert band.question_defects(ancestors) == ()


def test_a_phrase_said_twice_running_outside_a_ladder_is_a_defect():
    doubled = _spec(("P19", "P569"), "What is the head of the head of the head of {alpha}?")
    assert any(d.startswith("repeated_phrase") for d in band.question_defects(doubled))


def test_an_unaskable_relation_is_a_surface_defect():
    assert any(d.startswith("unaskable")
               for d in band.question_defects(_spec(("P6104", "P19"), "What of {alpha}?")))


def test_a_clean_generated_surface_has_no_defects():
    from comptail.data.chains import CHAIN_SPECS

    assert band.question_defects(CHAIN_SPECS["work_author_birthplace_capital"]) == ()


def test_a_build_that_timed_out_is_retried_but_a_surface_rejection_is_not(tmp_path, monkeypatch):
    band.append_report(tmp_path / "band.part-0.csv", _report(key="timeout", n_d3=25, n_d4=25,
                                                             n_d5=25, n_d6=25))
    band.append_report(tmp_path / "band.part-1.csv", _report(key="ugly", n_d3=25, n_d4=25,
                                                             n_d5=25, n_d6=25))
    monkeypatch.setattr(band, "built_splits", lambda: [])
    monkeypatch.setattr(band, "load_promotions", lambda *a, **k: {
        "timeout": _promo(key="timeout", error="ReadTimeout: ..."),
        "ugly": _promo(key="ugly", error="surface:doubled_noun:P1313>P1308"),
    })
    assert [r.key for r in band.promotable(root=tmp_path)] == ["timeout"]


def test_a_pool_whose_template_moved_under_it_reads_as_stale(tmp_path, monkeypatch):
    import json as _json

    spec = _spec(("P19", "P569"), "Where was the birthplace of {alpha} born?")
    path = tmp_path / "items.jsonl"
    path.write_text(_json.dumps({
        "question": "Where was the OLD phrasing of Ada Lovelace born?",
        "nodes": [{"name": "Ada Lovelace"}],
    }) + "\n", encoding="utf-8")
    monkeypatch.setattr(band, "items_path", lambda key, **kw: path)
    assert band.stale_question("k", spec) == "Where was the birthplace of Ada Lovelace born?"


def test_a_pool_the_templates_still_render_is_not_stale(tmp_path, monkeypatch):
    import json as _json

    spec = _spec(("P19", "P569"), "Where was the birthplace of {alpha} born?")
    path = tmp_path / "items.jsonl"
    path.write_text(_json.dumps({
        "question": "Where was the birthplace of Ada Lovelace born?",
        "nodes": [{"name": "Ada Lovelace"}],
    }) + "\n", encoding="utf-8")
    monkeypatch.setattr(band, "items_path", lambda key, **kw: path)
    assert band.stale_question("k", spec) == ""


def test_a_pool_with_no_items_file_is_not_stale(tmp_path, monkeypatch):
    monkeypatch.setattr(band, "items_path", lambda key, **kw: tmp_path / "missing.jsonl")
    assert band.stale_question("k", _spec(("P19", "P569"), "When was {alpha} born?")) == ""


def test_a_superseded_items_file_is_archived_rather_than_deleted(tmp_path, monkeypatch):
    path = tmp_path / "items.jsonl"
    path.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(band, "items_path", lambda key, **kw: path)
    out = band.archive_stale_items("k")
    assert out is not None and out.exists() and ".stale-" in out.name
    assert not path.exists()
