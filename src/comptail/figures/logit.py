"""A logistic model of composed accuracy on popularity, effort and depth."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from comptail.figures import style
from comptail.figures.runs import QWEN_EFFORTS, qwen_closed_book

SEED = 0
FOLDS = 5
# One coefficient per factor: log10 pageviews, effort level (none = 0 ... xhigh = 3), hop count.
TERMS = {"popularity": "geomean", "effort": "effort_level", "depth": "depth"}
LABELS = {"popularity": "Popularity, per decade", "effort": "Effort, per level",
          "depth": "Depth, per hop"}


def responses() -> pd.DataFrame:
    """Qwen's closed-book responses with the model's predictors and outcome."""
    res = qwen_closed_book().rename(columns={"split": "chain", "hops": "depth"})
    return res.assign(geomean=np.log10(res.pv_geomean.clip(lower=1)),
                      y=res.correct.astype(int),
                      effort_level=res.effort.map({e: i for i, e in enumerate(QWEN_EFFORTS)}))


def odds_ratios(res: pd.DataFrame) -> pd.DataFrame:
    """Odds ratios of the three-factor model, with 95% intervals clustered by relation chain."""
    fit = smf.glm("y ~ " + " + ".join(TERMS.values()), data=res,
                  family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(res.chain)[0]})
    ci = fit.conf_int()
    return pd.DataFrame([{"factor": factor, "odds_ratio": np.exp(fit.params[term]),
                          "lo": np.exp(ci.loc[term, 0]), "hi": np.exp(ci.loc[term, 1])}
                         for factor, term in TERMS.items()])


def held_out_r2(res: pd.DataFrame) -> pd.Series:
    """McFadden's R^2 of each factor alone, from 5-fold predictions with whole chains held out."""
    d = res.reset_index(drop=True)
    chains = d.chain.unique()
    rng = np.random.default_rng(SEED)
    folds = rng.permutation(len(chains)) % FOLDS
    fold = d.chain.map(dict(zip(chains, folds, strict=True))).to_numpy()
    loss = {}
    for factor in [None, *TERMS]:
        p = np.zeros(len(d))
        for f in range(FOLDS):
            fit = smf.glm(f"y ~ {TERMS[factor] if factor else 1}", data=d[fold != f],
                          family=sm.families.Binomial()).fit()
            p[fold == f] = fit.predict(d[fold == f])
        p = np.clip(p, 1e-6, 1 - 1e-6)
        loss[factor] = -(d.y * np.log(p) + (1 - d.y) * np.log(1 - p)).sum()
    return pd.Series({factor: 1 - loss[factor] / loss[None] for factor in TERMS})


def composed_logit() -> None:
    """The three-factor model's odds ratios beside each factor's held-out R^2 on its own."""
    res = responses()
    coef, r2 = odds_ratios(res), held_out_r2(res)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 7.0 / style.GOLDEN),
                                      constrained_layout=True, sharey=True,
                                      width_ratios=[1.25, 1])
    y = {factor: -i for i, factor in enumerate(TERMS)}
    for row in coef.itertuples():
        err = [[row.odds_ratio - row.lo], [row.hi - row.odds_ratio]]
        left.errorbar(row.odds_ratio, y[row.factor], xerr=err, fmt="o", color=style.RAMP[1],
                      markersize=4, elinewidth=1.0, capsize=0)
        left.annotate(f"{row.odds_ratio:.2f}", (row.odds_ratio, y[row.factor]), xytext=(0, 7),
                      textcoords="offset points", ha="center", fontsize=7, color="#374151")
    left.axvline(1, color="#6b7280", linewidth=0.6)
    left.set_xscale("log")
    left.set_xlim(0.8, 3)
    left.set_xticks([1, 2, 3], ["1", "2", "3"])
    left.minorticks_off()
    left.set_ylim(min(y.values()) - 0.6, 0.6)
    left.set_yticks(list(y.values()), [LABELS[f] for f in y], fontsize=7)
    left.set_xlabel("Odds ratio (log scale)", fontsize=8)
    left.set_title("All three factors\nin one model", fontsize=8.5)
    positions = [y[f] for f in r2.index]
    right.barh(positions, r2.clip(lower=0), color=style.RAMP[1], height=0.55)
    for pos, value in zip(positions, r2, strict=True):
        right.annotate(f"{max(value, 0):.3f}".lstrip("0"), (max(value, 0), pos), xytext=(3, 0),
                       textcoords="offset points", va="center", fontsize=7, color="#374151")
    right.set_xlim(0, r2.max() * 1.3)
    right.set_xlabel("McFadden's $R^2$", fontsize=8)
    right.set_title("Each factor alone,\nheld-out chains", fontsize=8.5)
    for ax in (left, right):
        style.plain_axes(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=style.GRID, linewidth=0.6)
    style.save(fig, "composed_logit")


FIGURES = {"composed_logit": composed_logit}
