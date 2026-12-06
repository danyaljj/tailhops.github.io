# comptail

Code for **TailHop**, a study of where multi-hop question answering fails on rare knowledge.

Each question follows a chain of Wikidata facts ("Where was the author of *X* born?") whose
intermediate entities are never named. Popularity is measured independently of any model, as the
geometric mean of the Wikipedia pageviews of every entity on the chain. Each question is asked
whole and hop by hop, so a failure to compose facts the model knows can be told apart from a
missing fact:

    compositional penalty = composed accuracy − ∏ₖ accuracy on hop k

Questions run from 2 to 12 hops and span six decades of pageviews (10² to 10⁷).

## Layout

| Path | What it holds |
|---|---|
| `src/comptail/data/` | Building splits from a local QLever index of Wikidata: chain specs, candidate search and screens, the build itself, and the corpus audit |
| `src/comptail/freq/` | The popularity axis: Wikipedia pageview dumps, a local count cache, and each split's pageview table |
| `src/comptail/analysis/` | The question census, the evaluation set drawn from it (250 questions per hop × decade cell), and the Hugging Face release |
| `src/comptail/eval/` | Closed-book runs: the frozen prompts, scoring, and one sweep per model (Qwen3.8-27B, gpt-oss-20b, Muse-Glimmer-30B, GPT-6-Astra) plus the ten-hop prefix ladder |
| `src/comptail/agent/` | The open-book condition: a web-search tool, its cache and a check that search has not silently degraded |
| `src/comptail/figures/` | Every figure in the paper, one function each |
| `tests/` | The offline test suite |

Two packages never import each other: `freq/` produces the popularity axis and `eval/` the
accuracies, and they meet only in `analysis/` and `figures/`, joined on `item_id`. That keeps the
measure of rarity independent of the outcome it explains.

## Setup

Everything installs with [uv](https://docs.astral.sh/uv/), from the versions pinned in `uv.lock`:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # if uv is not installed yet
uv sync                                            # Python 3.12 and every dependency, in .venv
uv run pytest
```

vLLM is installed on Linux only, and the model runs need a CUDA GPU; everything else runs anywhere.
Prefix any command below with `uv run`, or activate the environment with
`source .venv/bin/activate`.

Building splits needs a local [QLever](https://github.com/ad-freiburg/qlever) index of the
Wikidata truthy dump, with the enwiki sitelinks that dump omits added by
`python -m comptail.data.localdb`, and the pageview dumps
(`python -m comptail.freq.pvdump fetch`, then `merge` and `load`). Everything else reads files
those two produce.

## Reproducing the paper

```bash
python -m comptail.analysis.prefixdesign            # draw the evaluation set
python -m comptail.analysis.prefixfill build        # top up cells left short after re-binning
python -m comptail.eval.qwen_sweep --prepare        # freeze one prompt per question
python -m comptail.eval.qwen_sweep --shard 0        # answer one shard, four effort levels
python -m comptail.eval.gptoss_sweep --shard 0      # the same prompts on other models
python -m comptail.eval.glimmer_sweep --shard 0
python -m comptail.figures                          # every figure into figures/
python -m comptail.figures accuracy_vs_popularity   # or just one
```

Every sweep appends each answer as it finishes and resumes where a killed job stopped.

## License

MIT, see `LICENSE`.
