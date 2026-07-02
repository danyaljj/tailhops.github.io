"""comptail — compositional reasoning failures on long-tail knowledge.

Measures the *bridge-entity compositional penalty* in multi-hop QA against
literal pretraining frequency (Dolma, via infini-gram), using corpus-matched
OLMo base models.

Pipeline: data (loaders) -> freq (infini-gram counts + association) ->
eval (single-hop acc_A/acc_B + 2-hop accuracy) -> analysis (penalty, stats, plots).

The one non-negotiable design rule: the rareness axis and the failure outcome
come from *different instruments* (corpus counts vs. model accuracy), so the
core finding is never circular.
"""

__version__ = "0.1.0"
