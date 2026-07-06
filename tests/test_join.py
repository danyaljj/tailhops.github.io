"""Offline tests for the freq+results join (no network, no model)."""

import json

import pandas as pd

from comptail.analysis.join import load_merged


def _write_fixture(data_dir, ds="2wiki"):
    # 8 items spanning a range of f_answer / f_head so the p25/p75 masks are nonempty.
    rows = []
    for i in range(8):
        rows.append(
            {
                "item_id": f"x-{i}",
                "dataset": ds,
                "reasoning_type": "compositional",
                "head": f"h{i}",
                "bridge": f"b{i}",
                "answer": f"a{i}",
                "f_head": 1000 + 100 * i,     # all heads well above p25
                "f_bridge": 500,
                "f_answer": 10 ** (i % 4 + 1),  # 10,100,1000,10000 repeating
                "min_path_freq": 10,
                "cooc_head_bridge": 1,
                "cooc_bridge_answer": 1,
            }
        )
    pd.DataFrame(rows).to_csv(data_dir / f"freq_table_{ds}.csv", index=False)

    with (data_dir / f"results_{ds}.jsonl").open("w") as fh:
        for i in range(8):
            rec = {
                "item_id": f"x-{i}",
                "dataset": ds,
                "condition": "direct",
                "correct_2hop": i % 2 == 0,
                "correct_a": True,
                "correct_b": i % 2 == 0,
                "conf_2hop": -0.1 * i,
            }
            fh.write(json.dumps(rec) + "\n")


def test_load_merged_adds_penalty_and_masks(tmp_path):
    _write_fixture(tmp_path)
    df = load_merged("2wiki", data_dir=tmp_path)

    assert len(df) == 8
    assert {"penalty", "is_longtail", "is_dense"} <= set(df.columns)

    # penalty = 2hop - a*b; with a=True everywhere, penalty = 2hop - b.
    a = df.correct_a.astype(float)
    expected = df.correct_2hop.astype(float) - a * df.correct_b.astype(float)
    assert (df.penalty == expected).all()

    # long-tail and dense are disjoint and both nonempty on this spread.
    assert not (df.is_longtail & df.is_dense).any()
    assert df.is_longtail.any()
    assert df.is_dense.any()
    # long-tail items have the smallest answer freq; dense the largest.
    assert df.loc[df.is_longtail, "f_answer"].max() <= df.loc[df.is_dense, "f_answer"].min()
