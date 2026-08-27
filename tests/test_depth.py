"""Offline tests for the depth ladder — one chain truncated to its leading 1..N hops."""

import json

import pytest

from comptail.analysis.depth import DepthLadder, load_depth_ladder
from comptail.config import CLOSED_BOOK
from comptail.data.paths import depth_results_path, results_dir
from comptail.data.schema import Entity, MultiHopItem
from comptail.eval.depth import (
    ADOPTED,
    DEPTH_EFFORTS,
    DepthResult,
    adopt,
    depth_label,
    depth_labels,
    item_depths,
    label_depth,
    sbatch_chain,
    slice_result,
)
from comptail.eval.io import dump_results
from comptail.eval.runner import FULL_HOP, ItemResult, hops_for

DATASET = "work_author_school_year"
MODEL = "Qwen/Qwen3.5-9B"


def _item(n_hops: int, i: int = 1) -> MultiHopItem:
    """A synthetic chain of `n_hops`, carrying every prefix the truncation ladder needs."""
    nodes = tuple(Entity(name=f"n{k}", qid=f"Q{k}") for k in range(n_hops + 1))
    return MultiHopItem(
        item_id=f"{DATASET}-Q{i}",
        dataset=DATASET,
        question="composed?",
        nodes=nodes,
        sub_questions=tuple(f"hop {k}?" for k in range(n_hops)),
        prefix_questions=tuple(f"prefix {k}?" for k in range(2, n_hops)),
    )


# --- the depth <-> label map ---------------------------------------------------
@pytest.mark.parametrize("n_hops", [2, 3, 8])
def test_depth_labels_are_exactly_the_leading_truncations(n_hops):
    # Pins the map to what `eval.runner` actually asks, so the two cannot drift apart.
    labels = item_depths(_item(n_hops))
    assert labels[0] == "a"
    assert labels[-1] == FULL_HOP
    assert labels == depth_labels(n_hops)
    assert set(labels) <= set(hops_for(_item(n_hops)))


def test_eight_hop_ladder_runs_a_then_p2_to_p7_then_full():
    assert depth_labels(8) == ("a", "p2", "p3", "p4", "p5", "p6", "p7", FULL_HOP)


@pytest.mark.parametrize("n_hops", [2, 3, 8])
def test_label_depth_round_trips(n_hops):
    for d in range(1, n_hops + 1):
        assert label_depth(n_hops, depth_label(n_hops, d)) == d


def test_depth_off_the_ladder_raises():
    with pytest.raises(ValueError):
        depth_label(3, 4)
    with pytest.raises(ValueError):
        label_depth(3, "b")  # hop B's control is not a leading truncation


def test_two_hop_chain_has_no_prefix_rung():
    # A 2-hop item's ladder is hop A then the composed question, with nothing between.
    assert depth_labels(2) == ("a", FULL_HOP)


# --- slicing an ItemResult -----------------------------------------------------
def _result(i: int, full: bool, hops: list[bool], prefixes: list[bool]) -> ItemResult:
    return ItemResult(
        item_id=f"{DATASET}-Q{i}", dataset=DATASET, condition="cot",
        correct_full=full, correct_hops=tuple(hops), correct_prefixes=tuple(prefixes),
        model=MODEL, effort="low",
    )


def test_slice_result_reads_hop_a_prefixes_then_full():
    r = _result(1, full=True, hops=[True, False, False, True], prefixes=[True, False])
    assert slice_result(r, 1) is True          # hop A
    assert slice_result(r, 2) is True          # p2
    assert slice_result(r, 3) is False         # p3
    assert slice_result(r, 4) is True          # the composed question


def test_slice_result_without_prefixes_raises_rather_than_guessing():
    r = _result(1, full=True, hops=[True, True, True], prefixes=[])
    assert slice_result(r, 1) is True
    assert slice_result(r, 3) is True
    with pytest.raises(ValueError, match="correct_prefixes"):
        slice_result(r, 2)


# --- adoption ------------------------------------------------------------------
@pytest.fixture
def rung(tmp_path):
    """A frozen 4-hop rung with a known accuracy at every depth."""
    results = [
        _result(1, full=True, hops=[True, True, True, True], prefixes=[True, True]),
        _result(2, full=False, hops=[True, False, True, True], prefixes=[True, False]),
        _result(3, full=False, hops=[False, True, True, True], prefixes=[False, False]),
        _result(4, full=False, hops=[True, True, False, True], prefixes=[True, True]),
    ]
    run = results_dir(DATASET, MODEL, "low", condition=CLOSED_BOOK, root=tmp_path)
    dump_results(results, run / f"results_{DATASET}.jsonl")
    return tmp_path


def test_adopt_recovers_every_column(rung):
    rows = adopt(DATASET, MODEL, "low", 2, condition=CLOSED_BOOK, root=rung)
    assert [r.correct for r in rows] == [True, True, False, True]
    assert {r.depth for r in rows} == {2}
    assert {r.n_hops for r in rows} == {4}
    assert {r.source for r in rows} == {ADOPTED}
    # No traces beside the results, so the token account reads 0 rather than a guess.
    assert {r.n_gen_tokens for r in rows} == {0}


def test_adopt_every_depth_matches_the_rung(rung):
    accs = [
        sum(r.correct for r in adopt(DATASET, MODEL, "low", d, root=rung)) / 4
        for d in range(1, 5)
    ]
    assert accs == [0.75, 0.75, 0.5, 0.25]


def test_adopt_refuses_a_rung_that_is_not_there(tmp_path):
    with pytest.raises(FileNotFoundError):
        adopt(DATASET, MODEL, "low", 2, root=tmp_path)


# --- the ladder ----------------------------------------------------------------
def test_ladder_falls_back_to_the_rung_when_no_depth_files_exist(rung):
    lad = load_depth_ladder(DATASET, MODEL, "low", root=rung)
    assert lad.n_hops == 4
    assert lad.acc == (0.75, 0.75, 0.5, 0.25)
    assert lad.acc_hop == (0.75, 0.75, 0.75, 1.0)
    assert lad.n == (4, 4, 4, 4)


def test_ladder_prefers_frozen_depth_files_and_agrees_with_the_fallback(rung):
    fallback = load_depth_ladder(DATASET, MODEL, "low", root=rung)
    from comptail.eval.depth import dump_depth_results

    for d in range(1, 5):
        dump_depth_results(
            adopt(DATASET, MODEL, "low", d, root=rung),
            depth_results_path(DATASET, MODEL, "low", d, create=True, root=rung),
        )
    frozen = load_depth_ladder(DATASET, MODEL, "low", root=rung)
    assert frozen.acc == fallback.acc
    assert frozen.source == (ADOPTED,) * 4


def test_marginal_is_the_depth_below_times_the_hop_it_adds(rung):
    lad = load_depth_ladder(DATASET, MODEL, "low", root=rung)
    assert lad.expected[0] is None                       # depth 1 adds nothing
    assert lad.expected[1] == pytest.approx(0.75 * 0.75)  # acc(depth 1) x acc(hop B)
    assert lad.marginal[1] == pytest.approx(0.75 - 0.5625)
    assert lad.marginal[3] == pytest.approx(0.25 - 0.5 * 1.0)


def test_running_independence_product_is_monotone_down(rung):
    prod = load_depth_ladder(DATASET, MODEL, "low", root=rung).product
    assert prod == pytest.approx([0.75, 0.5625, 0.421875, 0.421875])
    assert all(a >= b for a, b in zip(prod, prod[1:], strict=False))


def test_depth_read_as_its_own_chain_reproduces_the_rung_penalty(rung):
    lad = load_depth_ladder(DATASET, MODEL, "low", root=rung)
    st = lad.stats(4)
    assert st.acc_full == 0.25
    assert st.acc_hops == lad.acc_hop
    # The 4-hop chain's prefixes are truncations 2 and 3, which is this ladder's own middle.
    assert st.acc_prefixes == (0.75, 0.5)
    assert st.penalty == pytest.approx(0.25 - 0.421875)


def test_collapsed_prediction_is_flagged_rather_than_read():
    lad = DepthLadder(
        dataset=DATASET, model=MODEL, effort="none", condition=CLOSED_BOOK, n_hops=3,
        n=(100, 100, 100), acc=(0.001, 0.05, 0.02), acc_hop=(0.001, 0.5, 0.9),
    )
    assert lad.stats(3).has_headroom is False
    assert lad.stats(3).expected_independent < 0.1


def test_ladder_without_hop_controls_reports_no_marginal():
    lad = DepthLadder(
        dataset=DATASET, model=MODEL, effort="low", condition=CLOSED_BOOK, n_hops=3,
        n=(10, 10, 10), acc=(0.9, 0.5, 0.2),
    )
    assert lad.marginal == (None, None, None)
    assert lad.product == ()
    with pytest.raises(ValueError, match="single-hop controls"):
        lad.stats(2)


def test_ladder_rejects_a_rung_count_that_is_not_the_hop_count():
    with pytest.raises(ValueError):
        DepthLadder(
            dataset=DATASET, model=MODEL, effort="low", condition=CLOSED_BOOK, n_hops=3,
            n=(10, 10), acc=(0.9, 0.5),
        )


# --- the record ----------------------------------------------------------------
def test_depth_result_round_trips_through_json():
    from comptail.eval.depth import depth_result_from_dict, depth_result_to_dict

    r = DepthResult(
        item_id="x-Q1", dataset=DATASET, condition=CLOSED_BOOK, depth=3, n_hops=8,
        correct=True, model=MODEL, effort="high", n_gen_tokens=900, n_thinking_tokens=800,
    )
    assert depth_result_from_dict(json.loads(json.dumps(depth_result_to_dict(r)))) == r
    assert r.label == "p3"


def test_depth_result_rejects_a_depth_off_its_own_chain():
    with pytest.raises(ValueError):
        DepthResult(
            item_id="x-Q1", dataset=DATASET, condition=CLOSED_BOOK, depth=9, n_hops=8,
            correct=True,
        )


# --- the sbatch chain ----------------------------------------------------------
def test_chain_leaves_depth_one_undepended_and_chains_the_rest():
    cmds = sbatch_chain(DATASET, MODEL, to_depth=4)
    assert len(cmds) == 4
    assert not any(a.startswith("--dependency") for a in cmds[0])
    for cmd in cmds[1:]:
        # `aftercorr` pairs task i with task i, keeping the rungs parallel; `afterok` would not.
        assert "--dependency=aftercorr:$PREV" in cmd


def test_chain_runs_the_rungs_in_parallel_and_never_spends_xhigh():
    cmds = sbatch_chain(DATASET, MODEL, to_depth=2)
    assert "xhigh" not in " ".join(cmds[0])
    assert f"--array=0-{len(DEPTH_EFFORTS) - 1}" in cmds[0]
    # The rung list has to survive both sbatch's comma split and a shell's space split.
    export = next(a for a in cmds[0] if a.startswith("--export="))
    assert "EFFORTS=none:low:medium:high" in export


def test_chain_carries_the_depth_and_condition_per_job():
    cmds = sbatch_chain(DATASET, MODEL, to_depth=3, condition="open-book")
    depths = [next(a for a in c if a.startswith("--export=")) for c in cmds]
    assert [d.split("DEPTH=")[1].split(",")[0] for d in depths] == ["1", "2", "3"]
    assert all("CONDITION=open-book" in d for d in depths)
