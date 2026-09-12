"""Offline unit tests for the candidate screener's projection and gate (no network)."""

import numpy as np
import pandas as pd
import pytest

from comptail.data import screen
from comptail.data.chains import CHAIN_SPECS, ChainSpec
from comptail.data.screen import (
    CALIBRATION_KEYS,
    MIN_LEVEL_GAP,
    SCREEN_CANDIDATES,
    TARGET_PER_CELL,
    gate,
    level_gaps,
    project_per_cell,
)

_OK = dict(
    per_cell=TARGET_PER_CELL * 2, top5_bridge_share=0.01, colliding_head_frac=0.0,
    disambiguated=False, zero_pv_frac=0.01, min_level_gap=MIN_LEVEL_GAP + 0.5,
    top1_answer_share=0.02, answer_entropy=10.0,
)


def _frame(rows):
    """A sample frame with one `pv_node{i}` column per axis."""
    return pd.DataFrame(rows, columns=["pv_node0", "pv_node1", "pv_node2"])


def test_a_healthy_candidate_clears_every_gate():
    assert gate(**_OK) == ()


def test_a_thin_all_tail_cell_is_the_failure_the_screener_exists_to_catch():
    assert f"per_cell<{TARGET_PER_CELL}" in gate(**{**_OK, "per_cell": TARGET_PER_CELL - 1})


def test_an_unmeasured_candidate_fails_rather_than_passes():
    # NaN compares false against everything, so the gate must be written to reject it.
    failures = gate(**{**_OK, "per_cell": float("nan"), "min_level_gap": float("nan")})
    assert f"per_cell<{TARGET_PER_CELL}" in failures
    assert "flat_axis" in failures


def test_colliding_head_surfaces_are_forgiven_only_when_a_qualifier_resolves_them():
    colliding = {**_OK, "colliding_head_frac": 0.18}
    assert "head_collisions" in gate(**colliding)
    assert "head_collisions" not in gate(**{**colliding, "disambiguated": True})


def test_a_chain_whose_answers_collapse_onto_one_value_fails_the_entropy_gate():
    """Washington, D.C. is 37.8% of `work_author_birthplace_capital`, which is a guessing floor."""
    collapsed = {**_OK, "top1_answer_share": 0.378, "answer_entropy": 3.82}
    assert "answer_concentration" in gate(**collapsed)
    assert "flat_answers" in gate(**collapsed)


def test_a_healthy_answer_axis_clears_it():
    # `work_author_birthplace` measured live: top1 4.2%, 10.69 bits, effective N 1,653.
    assert gate(**{**_OK, "top1_answer_share": 0.042, "answer_entropy": 10.69}) == ()


def test_an_unmeasured_answer_axis_fails_the_gate_rather_than_passing():
    nan = float("nan")
    failures = gate(**{**_OK, "top1_answer_share": nan, "answer_entropy": nan})
    assert "answer_concentration" in failures and "flat_answers" in failures


def test_a_pool_a_few_bridges_dominate_is_rejected():
    assert "bridge_concentration" in gate(**{**_OK, "top5_bridge_share": 0.43})


def test_the_all_tail_cell_is_projected_from_the_samples_own_quartile_cut():
    # Three independent uniform axes put ~1/64 of a sample in the all-tail corner.
    rng = np.random.default_rng(0)
    df = _frame(rng.integers(1, 10**6, size=(4000, 3)))
    est, lo, hi = project_per_cell(df, pool=100_000)
    assert lo < 100_000 / 64 < hi
    assert abs(est - 100_000 / 64) < 700


def test_the_projection_scales_with_the_pool_it_is_read_against():
    df = _frame(np.random.default_rng(1).integers(1, 10**6, size=(2000, 3)))
    small, _, _ = project_per_cell(df, pool=10_000)
    large, _, _ = project_per_cell(df, pool=80_000)
    assert large == pytest.approx(8 * small)


def test_a_flat_axis_has_no_level_gap_and_so_fails_the_gate():
    # Every value identical leaves the dense level empty, which is unmeasurable rather than zero.
    df = _frame([[10, 500, 7] for _ in range(100)])
    gaps = level_gaps(df)
    assert all(np.isnan(g) for g in gaps)
    assert "flat_axis" in gate(**{**_OK, "min_level_gap": min(gaps)})


def test_a_two_decade_axis_reports_the_gap_the_design_spends_its_items_on():
    # Bottom quartile spans 10^2..10^2.5 (mean 2.25), the rest 10^2.5..10^4 (mean 3.25).
    values = np.logspace(2, 4, 400)
    df = pd.DataFrame({"pv_node0": values, "pv_node1": values, "pv_node2": values})
    assert level_gaps(df)[0] == pytest.approx(1.0, abs=0.01)


def test_the_answer_variable_follows_whether_the_terminal_is_a_literal():
    assert screen._answer_var(CHAIN_SPECS["invention_inventor_school_year"]) == "?n3"
    assert screen._answer_var(CHAIN_SPECS["film_director_birthplace"]) == "?n2"


def test_every_shipped_chain_is_screenable_and_the_2_hop_pool_calibrates_it():
    # A candidate is a full ChainSpec so a passing one is promoted unchanged.
    assert set(CHAIN_SPECS) <= set(SCREEN_CANDIDATES)
    assert all(isinstance(s, ChainSpec) for s in SCREEN_CANDIDATES.values())
    # work_author_birthplace's realised 2,170 per cell is the reference every projection is
    # read against.
    assert CALIBRATION_KEYS == {"work_author_birthplace"}
    assert SCREEN_CANDIDATES["work_author_birthplace"].relations == ("P50", "P19")


def test_the_screening_query_counts_the_same_chain_the_build_would_enumerate():
    # Both come from `where_lines`, so a candidate cannot be screened on a different pattern.
    spec = CHAIN_SPECS["film_director_birthplace"]
    pattern = screen._where(spec)
    assert "?n0 wdt:P57 ?n1 ." in pattern
    assert "?n0 wdt:P577 ?n0Qual ." in pattern
    assert "VALUES ?headKind { wd:Q11424 }" in pattern
    # The screening form drops the titles it does not need.
    assert "schema:name" not in pattern
    assert "schema:name" in screen._where(spec, titles=True)


def test_pool_size_reads_hop_zeros_true_out_degree_not_a_completed_chain(monkeypatch):
    # A branch a later hop fails to complete would vanish from `screen._where`'s own rows, so hop
    # 0's true degree is queried unjoined against the head population instead.
    spec = CHAIN_SPECS["film_director_birthplace"]
    seen = []
    monkeypatch.setattr(screen, "_ask", lambda q, session=None: seen.append(q) or
                        [{"heads": {"value": "0"}, "pool": {"value": "0"}}])
    screen.pool_size(spec)
    (query,) = seen
    assert "?n0 wdt:P57 ?n1t ." in query
    assert "COUNT(DISTINCT ?n1t) AS ?k" in query
    assert "SUM(IF(?k = 1, 1, 0)) AS ?pool" in query
    # The original completed-chain pattern is still what bounds the head population.
    assert "?n0 wdt:P57 ?n1 ." in query


@pytest.mark.network
def test_the_screener_reaches_the_enumeration_endpoint():
    # Smoke only: that the query shape QLever is asked is one it answers, not what it returns.
    heads, pool = screen.pool_size(CHAIN_SPECS["invention_inventor_school_year"])
    assert heads > 0 and 0 < pool <= heads


# --- resumability, which is what makes an overnight job safe to kill ----------
def _report(key, per_cell=5000.0, failures=()):
    return screen.CandidateReport(
        key=key, relations="P57 -> P19", n_hops=2, heads=10, pool=9, bridges=3, answers=2,
        top5_bridge_share=0.01, colliding_head_frac=0.0, top1_answer_share=0.02,
        answer_entropy=10.0, disambiguated=True, sample_n=400,
        axis_medians="1/2/3", min_level_gap=1.4, min_path_median=7882.0, tail_frac=0.05,
        zero_pv_frac=0.01, per_cell=per_cell, per_cell_lo=per_cell * 0.5,
        per_cell_hi=per_cell * 1.5, calibration=False, failures=failures,
    )


def test_a_finished_candidate_round_trips_through_the_report_csv(tmp_path):
    out = tmp_path / "screen_report.csv"
    original = _report("film_director_birthplace", failures=("flat_axis",))
    screen.append_report(out, original)
    assert screen.load_report(out) == {"film_director_birthplace": original}


def test_rows_are_appended_as_each_candidate_finishes(tmp_path):
    out = tmp_path / "screen_report.csv"
    screen.append_report(out, _report("a"))
    # A kill here must not lose the first row.
    assert list(screen.load_report(out)) == ["a"]
    screen.append_report(out, _report("b"))
    assert list(screen.load_report(out)) == ["a", "b"]
    # One header only, however many appends.
    assert out.read_text().count("per_cell_lo") == 1


def test_an_absent_report_resumes_from_nothing(tmp_path):
    assert screen.load_report(tmp_path / "nope.csv") == {}


def test_an_unmeasured_candidate_survives_the_csv_round_trip(tmp_path):
    # NaN must come back as NaN, or a resumed run would print a failed gate as a pass.
    out = tmp_path / "screen_report.csv"
    screen.append_report(out, _report("x", per_cell=float("nan")))
    assert np.isnan(screen.load_report(out)["x"].per_cell)


def test_one_unanswerable_candidate_becomes_a_row_rather_than_ending_the_registry(monkeypatch):
    # A 500 from the endpoint killed a whole overnight screen at candidate 8 of 10.
    def boom(*_a, **_k):
        raise RuntimeError("WDQS returned 500 after 5 retries")

    monkeypatch.setattr(screen, "screen_candidate", boom)
    rep = screen.screen_or_error(CHAIN_SPECS["film_director_birthplace"])
    assert rep.failures == ("screen_error",)
    assert "500" in rep.error and rep.passed is False


def test_a_row_recording_an_endpoint_failure_is_retried_rather_than_kept_as_the_answer(tmp_path):
    # The row exists so the run can finish, but it is a gap, not a measurement.
    out = tmp_path / "screen_report.csv"
    screen.append_report(out, _report("ok"))
    screen.append_report(out, screen.CandidateReport(
        key="broke", relations="P1 -> P2", n_hops=2, failures=("screen_error",), error="429"))
    done = screen.load_report(out)
    keys = ["ok", "broke"]
    assert [k for k in keys if k not in done or done[k].error] == ["broke"]


def test_a_retried_candidate_supersedes_its_error_row(tmp_path):
    out = tmp_path / "screen_report.csv"
    screen.append_report(out, screen.CandidateReport(
        key="x", relations="P1 -> P2", n_hops=2, failures=("screen_error",), error="429"))
    screen.append_report(out, _report("x", per_cell=5000.0))
    assert screen.load_report(out)["x"].error == ""
    assert screen.load_report(out)["x"].per_cell == 5000.0


def test_a_report_written_before_a_column_existed_still_resumes(tmp_path):
    out = tmp_path / "screen_report.csv"
    screen.append_report(out, _report("a"))
    # Drop the newest column to stand in for a report from an older build.
    lines = out.read_text().splitlines()
    out.write_text("\n".join(line.rsplit(",", 1)[0] for line in lines) + "\n")
    screen.append_report(out, _report("b"))
    loaded = screen.load_report(out)
    assert sorted(loaded) == ["a", "b"]
    assert out.read_text().count("per_cell_lo") == 1


def test_a_blank_numeric_cell_reads_as_unmeasured_rather_than_ending_the_load(tmp_path):
    # A migrated row leaves the columns it never reached empty, and one of those blanks used to
    # raise on every later read of the whole report.
    out = tmp_path / "screen_report.csv"
    screen.append_report(out, screen.CandidateReport(
        key="x", relations="P1 -> P2", n_hops=2, failures=("screen_error",), error="429"))
    header, row = out.read_text().splitlines()
    blanked = [("" if cell.lower() == "nan" or cell == "0" else cell) for cell in row.split(",")]
    out.write_text(f"{header}\n{','.join(blanked)}\n")
    loaded = screen.load_report(out)["x"]
    assert np.isnan(loaded.per_cell) and loaded.pool == 0


def test_the_table_renders_a_resumed_report(tmp_path):
    out = tmp_path / "screen_report.csv"
    screen.append_report(out, _report("film_director_birthplace"))
    screen.append_report(out, _report("film_director_school_year", per_cell=800.0,
                                      failures=("per_cell<1000",)))
    loaded = screen.load_report(out)
    assert loaded["film_director_school_year"].passed is False
    assert loaded["film_director_birthplace"].passed is True
