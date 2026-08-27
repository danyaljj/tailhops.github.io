"""Offline unit tests for the staged pipeline driver: gating, ordering and the sbatch chain."""

import json
import os

import pytest

from comptail import pipeline
from comptail.config import CLOSED_BOOK, OPEN_BOOK
from comptail.data import paths
from comptail.data.paths import freq_table_path, items_path
from comptail.pipeline import (
    DEFAULT_LAST_STAGE,
    STAGE_NAMES,
    Config,
    Runner,
    archive_stale_freq_table,
    figure_commands,
    freq_table_complete,
    sbatch_plan,
    select,
    sweep_complete,
)

DS = "film_director_birthplace"


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Point every path the pipeline reads at a scratch directory, the path builder included."""
    monkeypatch.setattr(pipeline, "DATA_DIR", tmp_path)
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path)
    return tmp_path


def _items(path, n):
    path.write_text("".join(json.dumps({"item_id": f"i{i}"}) + "\n" for i in range(n)))


def _freq(path, n, *, header="item_id,pv_node0\n"):
    path.write_text(header + "".join(f"i{i},10\n" for i in range(n)))


# --- stage selection ---------------------------------------------------------
def test_the_default_range_stops_before_any_gpu_stage():
    stages = select(None, None, None)
    assert stages[-1].name == DEFAULT_LAST_STAGE
    assert not any(s.needs_gpu for s in stages)


def test_a_range_is_contiguous_and_ordered():
    names = [s.name for s in select("build", "stratify", None)]
    assert names == ["build", "validate", "pageviews", "stratify"]


def test_only_picks_an_explicit_set_in_pipeline_order():
    names = [s.name for s in select(None, None, ["report", "build"])]
    assert names == ["build", "report"]


def test_a_backwards_range_is_refused():
    with pytest.raises(SystemExit, match="comes after"):
        select("report", "build", None)


def test_an_unknown_stage_is_refused():
    with pytest.raises(SystemExit, match="unknown stage"):
        select(None, None, ["not-a-stage"])


# --- gates -------------------------------------------------------------------
def test_a_partial_pageview_table_is_not_done_so_the_stage_resumes(data_dir):
    cfg = Config(dataset=DS)
    _items(items_path(DS, create=True), 100)
    _freq(freq_table_path(DS, create=True), 40)
    assert not freq_table_complete(cfg)
    _freq(freq_table_path(DS, create=True), 100)
    assert freq_table_complete(cfg)


def test_an_empty_pool_never_counts_as_a_complete_table(data_dir):
    cfg = Config(dataset=DS)
    _items(items_path(DS, create=True), 0)
    _freq(freq_table_path(DS, create=True), 0)
    assert not freq_table_complete(cfg)


def test_a_pageview_table_older_than_its_items_is_archived(data_dir):
    cfg = Config(dataset=DS)
    csv_path = freq_table_path(DS, create=True)
    parquet = freq_table_path(DS, "parquet")
    _freq(csv_path, 10)
    parquet.write_bytes(b"stale")
    _items(items_path(DS, create=True), 10)
    os.utime(csv_path, (1, 1))

    stale = archive_stale_freq_table(cfg)
    assert stale is not None and stale.exists()
    assert not csv_path.exists()
    # The parquet is rebuilt from the csv, so it must not outlive it.
    assert not parquet.exists()


def test_a_current_pageview_table_is_left_alone(data_dir):
    cfg = Config(dataset=DS)
    _items(items_path(DS, create=True), 10)
    _freq(freq_table_path(DS, create=True), 10)
    assert archive_stale_freq_table(cfg) is None
    assert cfg.freq_csv.exists()


def test_a_ladder_is_complete_only_once_every_rung_wrote_its_run_meta(data_dir, monkeypatch):
    cfg = Config(dataset=DS, efforts=("none", "low"))
    monkeypatch.setattr(pipeline, "out_path_for",
                        lambda ds, backend, model, effort, *, condition: (
                            data_dir / condition / effort / f"results_{ds}.jsonl"))
    assert not sweep_complete(cfg, CLOSED_BOOK)
    for effort in ("none", "low"):
        meta = data_dir / CLOSED_BOOK / effort / "run_meta.json"
        meta.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text("{}")
    assert sweep_complete(cfg, CLOSED_BOOK)
    assert not sweep_complete(cfg, OPEN_BOOK)


# --- what the runner actually executes ---------------------------------------
def test_a_finished_stage_is_skipped_rather_than_rerun(data_dir):
    cfg = Config(dataset=DS)
    _items(items_path(DS, create=True), 5)
    runner = Runner(dry_run=True)
    runner.run(cfg, select(None, None, ["build"]))
    assert runner.ran == []
    assert runner.skipped == ["build"]


def test_force_reruns_a_finished_stage(data_dir):
    cfg = Config(dataset=DS, force=True)
    _items(items_path(DS, create=True), 5)
    runner = Runner(dry_run=True)
    runner.run(cfg, select(None, None, ["build"]))
    assert len(runner.ran) == 1
    assert runner.ran[0][-2:] == ["--spec", DS]


def test_a_dry_run_launches_no_subprocess(data_dir, monkeypatch):
    def explode(*_a, **_k):
        raise AssertionError("a dry run must not execute anything")

    monkeypatch.setattr(pipeline.subprocess, "run", explode)
    runner = Runner(dry_run=True)
    runner.run(Config(dataset=DS), select(None, None, None))
    assert [c[2] for c in runner.ran] == [
        "comptail.data.screen", "comptail.data.chains", "comptail.data.validate",
        "comptail.freq.pvtable", "comptail.analysis.stratification",
    ]


def test_the_design_contract_is_asserted_not_assumed(data_dir):
    # --min-cell equals --per-cell, so a pool that cannot supply the design exits non-zero.
    cmd = select(None, None, ["stratify"])[0].commands(Config(dataset=DS, per_cell=2000))[0]
    assert cmd[cmd.index("--per-cell") + 1] == "2000"
    assert cmd[cmd.index("--min-cell") + 1] == "2000"


def test_the_sweep_stages_run_against_the_stratified_subset(data_dir):
    cfg = Config(dataset=DS)
    cmd = select(None, None, ["sweep-open"])[0].commands(cfg)[0]
    assert cmd[cmd.index("--dataset") + 1] == f"{DS}_stratified"
    assert cmd[2] == "comptail.agent.sweep"


def test_no_figure_is_drawn_before_its_ladder_finishes(data_dir):
    assert figure_commands(Config(dataset=DS)) == []


def test_the_cross_condition_figure_waits_for_both_ladders(data_dir, monkeypatch):
    cfg = Config(dataset=DS, efforts=("none",))
    done = {CLOSED_BOOK}
    monkeypatch.setattr(pipeline, "sweep_complete", lambda _c, cond: cond in done)
    monkeypatch.setattr(pipeline, "has_scenarios", lambda _c: True)

    one = [c[3] for c in figure_commands(cfg)]
    assert "factorial-compare" not in one
    done.add(OPEN_BOOK)
    both = [c[3] for c in figure_commands(cfg)]
    assert "factorial-compare" in both


def test_figures_are_gated_on_the_design_carrying_scenario_letters(data_dir, monkeypatch):
    cfg = Config(dataset=DS, efforts=("none",))
    monkeypatch.setattr(pipeline, "sweep_complete", lambda _c, cond: cond == CLOSED_BOOK)
    monkeypatch.setattr(pipeline, "has_scenarios", lambda _c: False)
    assert "factorial-all" not in [c[3] for c in figure_commands(cfg)]


# --- the sbatch chain --------------------------------------------------------
def test_the_sbatch_chain_is_one_job_per_script_each_depending_on_the_last():
    plan = sbatch_plan(Config(dataset=DS), select("screen", "report", None))
    scripts = [next(a for a in cmd if a.endswith(".slurm")).split("/")[-1] for cmd in plan]
    assert scripts == ["run_pipeline.slurm", "run_reasoning_sweep.slurm",
                       "run_search_sweep.slurm"]
    assert "--dependency=afterok:$PREV" not in plan[0]
    assert all("--dependency=afterok:$PREV" in cmd for cmd in plan[1:])


def test_the_data_job_takes_the_pool_and_the_sweep_jobs_the_design():
    plan = sbatch_plan(Config(dataset=DS), select("screen", "report", None))
    assert plan[0][-3] == DS
    assert plan[1][-3] == f"{DS}_stratified"
    assert plan[2][-3] == f"{DS}_stratified"


def test_every_stage_name_is_unique_and_reachable():
    assert len(STAGE_NAMES) == len(set(STAGE_NAMES))
    assert select(STAGE_NAMES[0], STAGE_NAMES[-1], None) == pipeline.STAGES
