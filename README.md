# comptail

**Compositional reasoning failures on long-tail knowledge.**

Multi-hop questions about rare entities fail not only because a model is *missing
facts*, but because it can't *compose* the facts it has across the chain — and
that failure concentrates at the **bridge entity** (the intermediate entity a
2-hop question never states and the model must recall on its own).

This repo measures that with a strict anti-circularity rule: the *rareness* axis
comes from literal pretraining-corpus counts (Dolma, via infini-gram) and the
*failure* outcome comes from model accuracy (corpus-matched OLMo base models) —
two different instruments.

## Central quantity

    compositional_penalty = 2-hop accuracy − (acc_A × acc_B)

`acc_A`/`acc_B` are single-hop accuracies on each sub-fact asked *separately*.
The penalty is the accuracy drop *beyond* what missing facts alone predict: the
model has both pieces but still can't chain them. The core claim (H2) is that
this penalty grows as the bridge entity gets rarer.

## Layout

| Path | Role | Status |
|---|---|---|
| `src/comptail/data/` | Load 2WikiMultihopQA + MuSiQue into one `TwoHopItem` schema | working |
| `src/comptail/freq/` | infini-gram counts, on-disk cache, PMI/association metrics | working (aliases: stub) |
| `src/comptail/eval/` | OLMo backends + single/2-hop runner + answer scoring | interface + scoring; runner/backends stubbed |
| `src/comptail/analysis/` | Compositional penalty, Spearman/regression, figures | penalty working; stats/plots stubbed |
| `scripts/build_freq_table.py` | Thin end-to-end slice: items → frequencies → table | runnable |

## Quickstart

Conda provides the isolated env; **uv** does the fast dependency install *inside*
it (uv detects the active conda env and installs into it — no separate venv).

```bash
conda env create -f environment.yml   # step 1: env + scientific base + uv
conda activate comptail
uv pip install -e '.[dev]'            # step 2: fast install of the rest (HF/torch/vllm)
pytest                                # offline unit tests (no network)
python scripts/build_freq_table.py --dataset 2wiki --limit 50
```

All deps — including the heavy `datasets`/`transformers`/`torch`/`vllm` — live in
the `comptail` conda env, never in a global/base environment. vLLM targets
Linux+CUDA; on macOS run step 2 on your GPU host (see `environment.yml`). Use the
`uv pip` interface only — not `uv sync`/`uv run`, which would create their own venv.

See `docs/superpowers/specs/` for the design spec and `CLAUDE.md` for architecture notes.
