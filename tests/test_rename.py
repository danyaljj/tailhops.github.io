"""Offline tests for the one-shot move into the hop layout and the slug rewrite it carries."""

import json

import pandas as pd
import pytest

from comptail.data import rename
from comptail.data.rename import (
    apply_move,
    generated_key_map,
    longest_match,
    plan_flat_files,
    plan_results,
    rename_in_name,
    rewrite_file,
)


@pytest.fixture
def tree(tmp_path):
    """A miniature of the old flat layout, one file of each shape that carries a slug."""
    data = tmp_path / "data"
    (data / "results" / "qwen-x" / "wd_birthplace_stratified" / "closed-book" / "high").mkdir(
        parents=True
    )
    (data / "items_wd_birthplace.jsonl").write_text(
        json.dumps({"item_id": "wd_birthplace-Q1", "dataset": "wd_birthplace"}) + "\n"
    )
    (data / "items_wd_birthplace_capital.jsonl").write_text(
        json.dumps({"item_id": "wd_birthplace_capital-Q2", "dataset": "wd_birthplace_capital"})
        + "\n"
    )
    (data / "freq_table_wd_work_school_stratified.csv").write_text(
        "item_id,dataset\nwd_work_school-Q9,wd_work_school\n"
    )
    run = data / "results" / "qwen-x" / "wd_birthplace_stratified" / "closed-book" / "high"
    (run / "results_wd_birthplace_stratified.jsonl").write_text(
        json.dumps({"item_id": "wd_birthplace-Q1", "dataset": "wd_birthplace"}) + "\n"
    )
    (run / "run_meta.json").write_text(json.dumps({"dataset": "wd_birthplace_stratified"}))
    (run / "results_wd_birthplace_stratified.jsonl.pre-nhop-20260809").write_text(
        json.dumps({"item_id": "wd_birthplace-Q1"}) + "\n"
    )
    return data


def _migrate(data):
    for move in plan_flat_files(data) + plan_results(data):
        apply_move(move, backup=False, stamp="t")


def test_a_flat_file_lands_in_its_pool_directory(tree):
    _migrate(tree)
    items = tree / "2-hop" / "work_author_birthplace" / "items.jsonl"
    assert json.loads(items.read_text()) == {
        "item_id": "work_author_birthplace-Q1", "dataset": "work_author_birthplace",
    }
    assert not (tree / "items_wd_birthplace.jsonl").exists()


def test_a_longer_slug_is_not_shadowed_by_the_pool_it_extends(tree):
    # `wd_birthplace` is a prefix of `wd_birthplace_capital`, which is a different, deeper pool.
    _migrate(tree)
    deeper = tree / "3-hop" / "work_author_birthplace_capital" / "items.jsonl"
    assert json.loads(deeper.read_text())["item_id"] == "work_author_birthplace_capital-Q2"
    assert longest_match("wd_birthplace_capital.jsonl") == "wd_birthplace_capital"


def test_a_subset_keeps_its_variant_as_a_filename_suffix(tree):
    _migrate(tree)
    table = tree / "3-hop" / "work_author_school_year" / "freq_table_stratified.csv"
    df = pd.read_csv(table)
    assert df.item_id.tolist() == ["work_author_school_year-Q9"]
    assert df.dataset.tolist() == ["work_author_school_year"]


def test_a_sweep_directory_gains_the_hop_segment_and_its_files_are_renamed(tree):
    _migrate(tree)
    run = (tree / "results" / "qwen-x" / "2-hop" / "work_author_birthplace_stratified"
           / "closed-book" / "high")
    assert (run / "results_work_author_birthplace_stratified.jsonl").exists()
    assert json.loads((run / "run_meta.json").read_text())["dataset"] == (
        "work_author_birthplace_stratified"
    )


def test_an_earlier_migrations_snapshot_is_moved_but_never_rewritten(tree):
    _migrate(tree)
    run = (tree / "results" / "qwen-x" / "2-hop" / "work_author_birthplace_stratified"
           / "closed-book" / "high")
    snapshot = run / "results_work_author_birthplace_stratified.jsonl.pre-nhop-20260809"
    assert json.loads(snapshot.read_text())["item_id"] == "wd_birthplace-Q1"


def test_a_second_run_finds_nothing_left_to_move(tree):
    _migrate(tree)
    assert plan_flat_files(tree) == []
    assert plan_results(tree) == []


def test_a_figure_filename_keeps_everything_but_the_slug():
    assert rename_in_name("acc_vs_reasoning_wd_work_school_stratified__qwen-q3.png") == (
        "acc_vs_reasoning_work_author_school_year_stratified__qwen-q3.png"
    )
    assert rename_in_name("factorial_grid_open-book_wd_birthplace.png") == (
        "factorial_grid_open-book_work_author_birthplace.png"
    )


def test_an_id_whose_prefix_is_not_a_retired_slug_is_left_alone(tmp_path):
    path = tmp_path / "results_x.jsonl"
    path.write_text(json.dumps({"item_id": "other-17", "dataset": "other"}) + "\n")
    rewrite_file(path)
    assert json.loads(path.read_text())["item_id"] == "other-17"


def test_every_retired_slug_maps_to_a_name_no_other_slug_claims():
    assert len(set(rename.SLUGS.values())) == len(rename.SLUGS)


# --- the screener's generated candidate keys ---------------------------------
# Enough of `properties.csv` to rebuild the keys the old generator wrote.
LABELS = {
    "P19": "place of birth", "P36": "capital", "P1376": "capital of",
    "P57": "director", "P569": "date of birth", "P735": "given name",
    "P734": "family name", "P407": "language of work or name",
}


def _row(key, relations):
    return {"key": key, "relations": relations}


def test_a_generated_key_is_regenerated_under_the_current_naming():
    # `place of birth` named a node `place_of_birth`; the one-token rule makes it `birth`.
    rows = [_row("wd_film_director_place_of_birth", "P57 -> P19")]
    assert generated_key_map(rows, LABELS) == {
        "wd_film_director_place_of_birth": "film_director_birth"
    }


def test_a_regenerated_key_still_states_its_own_hop_count():
    rows = [_row("wd_human_place_of_birth_capital", "P19 -> P36")]
    new = generated_key_map(rows, LABELS)["wd_human_place_of_birth_capital"]
    assert len(new.split("_")) - 1 == 2


def test_a_name_two_skeletons_would_claim_is_left_alone():
    # `capital` and `capital of` both reduce to `capital`, so neither row may take the name —
    # a rerun must re-screen them rather than credit one chain with the other's numbers.
    rows = [_row("wd_human_place_of_birth_capital", "P19 -> P36"),
            _row("wd_human_place_of_birth_capital_of", "P19 -> P1376")]
    assert generated_key_map(rows, LABELS) == {}


def test_one_candidate_screened_twice_is_still_regenerated():
    # The same key on two rows is a duplicate row, not two skeletons claiming one name.
    rows = [_row("wd_human_given_name_language_of_work_or_name", "P735 -> P407")] * 2
    assert generated_key_map(rows, LABELS) == {
        "wd_human_given_name_language_of_work_or_name": "human_name_name"
    }


def test_a_key_that_generator_never_wrote_is_not_touched():
    # A hand-written candidate's key does not end in its own relation labels.
    assert generated_key_map([_row("wd_birthplace", "P50 -> P19")], LABELS) == {}
    assert generated_key_map([_row("film_director_birthplace", "P57 -> P19")], LABELS) == {}
