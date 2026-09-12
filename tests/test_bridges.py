"""Offline tests for locating where a composed trace loses the chain."""

import pandas as pd

from comptail.analysis.bridges import (
    OUTCOMES,
    at_risk_frame,
    first_unnamed,
    hazard_table,
    item_bridges,
    named_bridges,
    outcome,
)
from comptail.data.schema import Entity, MultiHopItem, TwoHopItem


def test_named_bridges_uses_aliases_and_the_scorers_normalization():
    bridges = (
        Entity("Brandeis University"),
        Entity("Israel Goldstein", aliases=("Rabbi Goldstein",)),
    )
    text = "<think>He worked at BRANDEIS university... founded by rabbi Goldstein.</think>"
    assert named_bridges(text, bridges) == (True, True)
    assert named_bridges("Brandeis, then someone else", bridges) == (False, False)


def test_first_unnamed_and_outcome():
    assert first_unnamed((True, False, True)) == 1
    assert first_unnamed((True, True)) == 2
    assert outcome((True, True), True) == OUTCOMES[0]
    assert outcome((True, True), False) == OUTCOMES[1]
    assert outcome((True, False), True) == OUTCOMES[2]
    assert outcome((False, True), False) == OUTCOMES[3]


def test_item_bridges_reads_both_item_layouts():
    a, b, c, d = (Entity(x) for x in "abcd")
    assert item_bridges(MultiHopItem("s-Q1", "s", "q", (a, b, c, d))) == (b, c)
    assert item_bridges(TwoHopItem("s-Q1", "s", "q", a, b, c)) == (b,)


def test_at_risk_frame_keeps_bridges_through_the_first_loss_only():
    df = pd.DataFrame({
        "effort": ["high", "high"], "hops": [4, 4],
        "named": ["101", "111"], "first_unnamed": [1, 3],
        "lg_node1": [2.0, 3.0], "lg_node2": [4.0, 5.0], "lg_node3": [6.0, 7.0],
    })
    risk = at_risk_frame(df)
    # Item one is at risk at bridges 1-2 and lost at 2; item two survives all three.
    assert len(risk) == 5
    assert risk.lost.sum() == 1
    assert risk[risk.lost].lg_bridge.item() == 4.0
    ht = hazard_table(risk).set_index("position")
    assert ht.loc[2, "n"] == 2 and ht.loc[2, "hazard"] == 0.5
    assert ht.loc[3, "n"] == 1 and ht.loc[3, "hazard"] == 0.0
