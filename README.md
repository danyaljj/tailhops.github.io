# comptail

**Compositional reasoning failures on long-tail knowledge.**

Multi-hop questions about rare entities fail not only because a model is *missing
facts*, but because it can't *compose* the facts it has across the chain — and
that failure concentrates at the **bridge entity** (the intermediate entity a
2-hop question never states and the model must recall on its own).

This repo measures that with a strict anti-circularity rule: the *rareness* axis
comes from Wikipedia pageviews (a reproducible proxy for pretraining exposure)
and the *failure* outcome comes from model accuracy — two different instruments.

## Central quantity

    compositional_penalty = 2-hop accuracy − (acc_A × acc_B)

`acc_A`/`acc_B` are single-hop accuracies on each sub-fact asked *separately*.
The penalty is the accuracy drop *beyond* what missing facts alone predict: the
model has both pieces but still can't chain them. The core claim (H2) is that
this penalty grows as the bridge entity gets rarer.

## Layout

| Path | Role | Status |
|---|---|---|
| `src/comptail/data/` | Build templated Wikidata 2-hop chains into one `TwoHopItem` schema | working |
| `src/comptail/freq/` | Wikipedia pageviews, on-disk cache, PMI/association metrics | working (aliases: stub) |
| `src/comptail/eval/` | OLMo backends + single/2-hop runner + answer scoring | interface + scoring; runner/backends stubbed |
| `src/comptail/analysis/` | Compositional penalty, Spearman/regression, figures | penalty working; stats/plots stubbed |
| `comptail.freq.pvtable` | Thin end-to-end slice: items → pageviews → table | runnable |

## Quickstart

Conda provides the isolated env; **uv** does the fast dependency install *inside*
it (uv detects the active conda env and installs into it — no separate venv).

```bash
conda env create -f environment.yml   # step 1: env + scientific base + uv
conda activate comptail
uv pip install -e '.[dev]'            # step 2: fast install of the rest (HF/torch/vllm)
pytest                                # offline unit tests (no network)
python -m comptail.freq.pvtable --dataset wd_birthplace --limit 50
```

All deps — including the heavy `datasets`/`transformers`/`torch`/`vllm` — live in
the `comptail` conda env, never in a global/base environment. vLLM targets
Linux+CUDA; on macOS run step 2 on your GPU host (see `environment.yml`). Use the
`uv pip` interface only — not `uv sync`/`uv run`, which would create their own venv.

See `docs/superpowers/specs/` for the design spec and `CLAUDE.md` for architecture notes.
# Native reasoning-effort sweeps

Qwen3.8-27B uses its trained chat-template effort dial (`low`, `medium`, `xhigh`) rather than the
numeric thinking-token budgets used for Qwen3.5. The `none` control disables thinking. Run the
closed-book and retrieval ladders with:

```bash
python -m comptail.eval.sweep --split work_author_birthplace --model Qwen/Qwen3.8-27B --seed 0
python -m comptail.agent.sweep --split work_author_birthplace --model Qwen/Qwen3.8-27B --seed 0
```

Both sweep commands choose `none low medium xhigh` for Qwen3.8 and keep the existing numeric
ladder for other models. Single-rung runs use `python -m comptail.eval.runner --split ... --model
Qwen/Qwen3.8-27B --effort low` or the equivalent `comptail.agent.runner` command. Native runs
record `effort_lever: native_reasoning_effort`, the actual `reasoning_effort`, and a null
`thinking_token_budget` in `run_meta.json`; generated thinking tokens remain measured in traces.
The native path has no thinking-token cutoff or injected transition. Generation still has a
65,536-token operational ceiling per call, and retrieval retains its search-turn limit, so inspect
traces for incomplete responses if a generation approaches the ceiling.
