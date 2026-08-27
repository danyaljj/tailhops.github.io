"""Offline tests for the dataset slug: the name is the chain, and its token count is the hops."""

import pytest

from comptail.data import CHAIN_DATASETS, DATASETS, is_chain_dataset
from comptail.data.chains import CHAIN_SPECS, ChainSpec
from comptail.data.naming import (
    LEGACY_SLUGS,
    base_dataset,
    check_not_legacy,
    n_hops,
    slug_from_nodes,
    variant_of,
)
from comptail.data.paths import freq_table_path, items_path, out_path_for, pool_dir
from comptail.data.templated import SCHEMAS

POOLS = {**SCHEMAS, **CHAIN_SPECS}


def test_a_pools_slug_is_its_node_names():
    assert POOLS["work_author_birthplace_capital"].node_names == (
        "work", "author", "birthplace", "capital"
    )
    assert slug_from_nodes(("work", "author", "birthplace")) == "work_author_birthplace"


@pytest.mark.parametrize("key", sorted(POOLS))
def test_every_pool_states_its_own_hop_count(key):
    # The whole point of the scheme: tokens - 1 == hops, with no registry lookup needed.
    assert len(key.split("_")) - 1 == POOLS[key].n_hops == n_hops(key)


def test_the_two_school_pools_do_not_collide_at_different_depths():
    # `work_author_school` is 2-hop and `work_author_school_year` is the 3-hop continuation.
    assert n_hops("work_author_school") == 2
    assert n_hops("work_author_school_year") == 3
    assert pool_dir("work_author_school") != pool_dir("work_author_school_year")


def test_a_node_name_may_not_carry_an_underscore():
    # An underscore inside one node would inflate the hop count the slug states.
    with pytest.raises(ValueError, match="one lowercase token"):
        ChainSpec(
            relations=("P1",),
            node_names=("work", "place_of_birth"),
            question_tmpl="Q {work}?",
            sub_q_tmpls=("A {work}?",),
        )


def test_a_node_may_not_be_named_after_a_variant_suffix():
    with pytest.raises(ValueError, match="reserved variant suffix"):
        ChainSpec(
            relations=("P1",),
            node_names=("work", "sample"),
            question_tmpl="Q {work}?",
            sub_q_tmpls=("A {work}?",),
        )


@pytest.mark.parametrize("variant", ["stratified", "stratified_mini", "sample", "mini"])
def test_a_subset_resolves_to_its_pool_at_the_pools_depth(variant):
    dataset = f"work_author_school_year_{variant}"
    assert base_dataset(dataset) == "work_author_school_year"
    assert variant_of(dataset) == variant
    assert n_hops(dataset) == 3
    assert items_path(dataset).name == f"items_{variant}.jsonl"
    assert items_path(dataset).parent == pool_dir("work_author_school_year")


def test_artifacts_sort_by_hop_then_pool():
    parts = items_path("work_author_birthplace").parts
    assert parts[-3:] == ("2-hop", "work_author_birthplace", "items.jsonl")
    assert freq_table_path("work_author_school_year", "parquet").parts[-3:] == (
        "3-hop", "work_author_school_year", "freq_table.parquet",
    )


def test_the_sweep_tree_mirrors_the_hop_sort():
    path = out_path_for("work_author_school_year", "vllm", "Qwen/Qwen3.5-9B", "high")
    assert path.parts[-5:-3] == ("3-hop", "work_author_school_year")


@pytest.mark.parametrize("old,new", sorted(LEGACY_SLUGS.items()))
def test_a_retired_slug_fails_loudly_and_names_its_replacement(old, new):
    with pytest.raises(SystemExit, match=new):
        check_not_legacy(old)
    with pytest.raises(SystemExit, match="rename"):
        items_path(f"{old}_stratified")


def test_the_registries_agree_on_which_reader_a_slug_needs():
    assert is_chain_dataset("work_author_school_year_stratified")
    assert not is_chain_dataset("work_author_birthplace_stratified")
    assert set(DATASETS) & set(CHAIN_DATASETS) == set()


def test_no_two_pools_claim_one_slug():
    assert len(POOLS) == len(SCHEMAS) + len(CHAIN_SPECS)
