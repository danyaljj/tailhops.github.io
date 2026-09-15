# uniform_seed0 (figures)

qwen-qwen3.5-9b closed-book sweep against `data/eval_runs/designs/uniform/seed0/` (the retired
10-splits/hop × 500-items design — see `../../../data/eval_runs/designs/uniform/README.md`).

- `{n}-hop/` — per-hop-count figures, plus a subfolder per split
- `bridges/` — bridge-entity hazard/outcome figures (`analysis/bridges.py`)
- `compgap/` — compositional-gap figures (`analysis/compgap.py`)
- `overall/`, `overall_hops2-11/` — cross-hop summary curves

Was `figures/sample_sweep_seed0/`, briefly mislabeled `popstrat_seed0/` — corrected 2026-09-14
after checking the actual item counts (5,000/hop matches uniform, not popstrat).
