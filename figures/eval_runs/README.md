# eval_runs (figures)

Figures tied to `data/eval_runs/`. Consolidated 2026-09-14 from `figures/joint`, `figures/_joint`,
`figures/sample_sweep_seed0`.

- `uniform_seed0/` — qwen3.5-9b sweep against the retired uniform design.
- `megahopjoint/` — `gpt-5.6-sol` / `gpt-5-mini` megahop sweep figures.
- `crosshop_popularity/` — generic "accuracy vs popularity across hop depths" plot, any model.

No figures exist yet for `decadebucket` (running now) or `tailsample` (swept, not yet plotted).
`popstrat` was deleted 2026-09-14 — never swept.

Everything else under `figures/{n}-hop/{split}/{model}/{condition}/` is the canonical
`plots.figure_dir` tree — unaffected by this move.
