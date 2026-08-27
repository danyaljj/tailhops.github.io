# work_author_birthplace_stratified — Qwen/Qwen3.5-9B

2-hop chain over work·author·birthplace.

## Effort ladder — closed-book

| effort | n | acc(full) | 95% CI | acc(author) | acc(birthplace) | ∏acc | penalty | marginal | headroom |
|---|---|---|---|---|---|---|---|---|---|
| none | 17,360 | 7.3% | 0.069–0.077 | 7.6% | 22.5% | 0.017 | +0.056 | - | NO |
| low | 17,360 | 5.1% | 0.048–0.054 | 5.9% | 17.7% | 0.010 | +0.040 | - | NO |
| medium | 17,360 | 6.3% | 0.059–0.067 | 8.2% | 22.0% | 0.018 | +0.045 | - | NO |
| high | 17,360 | 7.6% | 0.072–0.080 | 9.5% | 24.3% | 0.023 | +0.052 | - | NO |
| xhigh | 17,360 | 8.7% | 0.083–0.091 | 9.8% | 25.0% | 0.025 | +0.062 | - | NO |

The penalty is only readable where `∏acc` has not collapsed, which is what the headroom column gates.

## Factorial cells — closed-book

| scenario | n | none | low | medium | high | xhigh |
|---|---|---|---|---|---|---|
| ddd | 2,170 | 13.2% | 12.6% | 16.4% | 17.5% | 19.4% |
| ddt | 2,170 | 2.9% | 6.5% | 9.0% | 10.3% | 11.7% |
| dtd | 2,170 | 12.2% | 4.8% | 6.5% | 8.7% | 10.0% |
| dtt | 2,170 | 3.4% | 2.2% | 2.4% | 3.3% | 4.0% |
| tdd | 2,170 | 11.6% | 6.2% | 7.6% | 9.1% | 10.3% |
| tdt | 2,170 | 1.8% | 2.5% | 2.8% | 4.1% | 4.1% |
| ttd | 2,170 | 11.4% | 4.3% | 3.8% | 5.3% | 7.7% |
| ttt | 2,170 | 1.6% | 1.5% | 1.9% | 2.2% | 2.4% |

scenario code = work·author·birthplace (t = bottom pageview quartile of that axis, d = the remaining three quarters)

## Continuous popularity regression

OLS of `correct_full` on log10 pageviews, rung `xhigh`, n=17,360, R²=0.0470:

| term | coef | se | t |
|---|---|---|---|
| const | -0.3465 | 0.0151 | -23.0 |
| log_pv_head | +0.0202 | 0.0017 | +11.9 |
| log_pv_bridge | +0.0389 | 0.0021 | +18.4 |
| log_pv_answer | +0.0335 | 0.0019 | +18.0 |

Spearman ρ per axis: `pv_head` +0.131, `pv_bridge` +0.132, `pv_answer` +0.137.

## Effort ladder — open-book

| effort | n | acc(full) | 95% CI | acc(author) | acc(birthplace) | ∏acc | penalty | marginal | headroom |
|---|---|---|---|---|---|---|---|---|---|
| none | 17,360 | 50.3% | 0.496–0.510 | 67.1% | 64.8% | 0.434 | +0.069 | - | yes |
| low | 17,360 | 62.5% | 0.618–0.632 | 72.2% | 74.0% | 0.534 | +0.091 | - | yes |
| medium | 17,360 | 65.4% | 0.647–0.661 | 73.4% | 77.5% | 0.569 | +0.085 | - | yes |
| high | 17,360 | 65.7% | 0.650–0.664 | 73.7% | 77.3% | 0.570 | +0.087 | - | yes |
| xhigh | 17,360 | 65.9% | 0.652–0.666 | 73.7% | 77.6% | 0.572 | +0.088 | - | yes |

The penalty is only readable where `∏acc` has not collapsed, which is what the headroom column gates.

## Power

Realised binding cell: **2,170 items**. At p≈0.3, one cell's standard error is **0.0098**, and the smallest accuracy gap two cells can resolve at 80% power (α=0.05) is **0.039**.

| items/cell | SE at p≈0.3 | detectable gap |
|---|---|---|
| 500 | 0.0205 | 0.081 |
| 1,000 | 0.0145 | 0.057 |
| 2,000 | 0.0102 | 0.041 |

This is why a design is sized before it is run: at 500/cell only a very large cell-to-cell difference is distinguishable from noise.

## Open-book leakage gate

| effort | n | acc(all) | leaked | n(clean) | acc(clean) | Δ |
|---|---|---|---|---|---|---|
| none | 17,360 | 50.3% | 61.6% | 6,665 | 5.8% | -0.445 |
| low | 17,360 | 62.5% | 74.4% | 4,449 | 2.5% | -0.600 |
| medium | 17,360 | 65.4% | 77.3% | 3,936 | 1.8% | -0.636 |
| high | 17,360 | 65.7% | 77.7% | 3,863 | 1.6% | -0.641 |
| xhigh | 17,360 | 65.9% | 77.8% | 3,848 | 1.9% | -0.641 |

A rescue claim must be gated on this: search routinely returns the gold outright, so the raw open-book curve cannot be distinguished from reading answers off snippets. The clean column is not a causal estimate either — it conditions on search having FAILED, which selects the rarer items, so it bounds the rescue from below rather than measuring it.
