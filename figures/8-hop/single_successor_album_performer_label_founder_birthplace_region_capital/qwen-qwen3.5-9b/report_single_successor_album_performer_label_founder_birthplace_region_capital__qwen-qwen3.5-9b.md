# single_successor_album_performer_label_founder_birthplace_region_capital — Qwen/Qwen3.5-9B

8-hop chain over single·successor·album·performer·label·founder·birthplace·region·capital.

## Effort ladder — closed-book

| effort | n | acc(full) | 95% CI | acc(successor) | acc(album) | acc(performer) | acc(label) | acc(founder) | acc(birthplace) | acc(region) | acc(capital) | ∏acc | penalty | marginal | headroom |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 5,450 | 1.2% | 0.009–0.015 | 0.1% | 5.4% | 12.9% | 16.9% | 18.1% | 32.7% | 33.0% | 69.9% | 0.000 | +0.012 | +0.006 | NO |
| low | 5,450 | 0.1% | 0.000–0.002 | 0.1% | 2.6% | 8.5% | 7.4% | 23.3% | 25.6% | 21.3% | 53.4% | 0.000 | +0.001 | +0.000 | NO |
| medium | 5,450 | 0.1% | 0.000–0.002 | 0.1% | 3.2% | 10.7% | 13.0% | 26.7% | 25.9% | 27.6% | 62.5% | 0.000 | +0.001 | +0.001 | NO |

The penalty is only readable where `∏acc` has not collapsed, which is what the headroom column gates.

## Depth ladder — closed-book

| depth | answers with | acc `none` (n=5,450) | acc `low` (n=5,450) | acc `medium` (n=5,450) | acc(hop) | expected | marginal | headroom |
|---|---|---|---|---|---|---|---|---|
| 1 | successor | 0.1% | 0.1% | 0.1% | 0.1% | - | - | NO |
| 2 | album | 0.5% | 0.8% | 0.6% | 5.4% | 0.0001 | +0.005 | NO |
| 3 | performer | 2.3% | 0.8% | 1.0% | 12.9% | 0.0006 | +0.023 | NO |
| 4 | label | 12.1% | 0.4% | 0.3% | 16.9% | 0.0039 | +0.117 | NO |
| 5 | founder | 0.4% | 0.1% | 0.1% | 18.1% | 0.0219 | -0.018 | NO |
| 6 | birthplace | 5.9% | 0.1% | 0.1% | 32.7% | 0.0013 | +0.057 | NO |
| 7 | region | 0.8% | 0.1% | 0.0% | 33.0% | 0.0193 | -0.011 | NO |
| 8 | capital | 1.2% | 0.1% | 0.1% | 69.9% | 0.0059 | +0.006 | NO |

Every depth is the SAME question truncated to its leading hops, asked of the same items, so a drop between rows is the cost of adding that hop rather than a harder question. `expected` and `marginal` are the first rung's (`none`) — `expected` = the depth below held as one fact × the hop it adds, `marginal` = the accuracy beyond it. A `NO` in headroom means `∏acc` has already collapsed there, so that row's penalty cannot move and must not be read. Source: adopted.

## Factorial cells — closed-book

_This dataset carries no `scenario` column, so it has no factorial design._

## Continuous popularity regression

OLS of `correct_full` on log10 pageviews, rung `medium`, n=1,200, R²=0.0007:

| term | coef | se | t |
|---|---|---|---|
| const | -0.0078 | 0.0095 | -0.8 |
| log_pv_head | +0.0003 | 0.0012 | +0.2 |
| log_pv_bridge | +0.0003 | 0.0010 | +0.2 |
| log_pv_answer | +0.0010 | 0.0013 | +0.8 |

Spearman ρ per axis: `pv_head` +0.018, `pv_bridge` +0.020, `pv_answer` +0.023.

## Effort ladder — open-book

| effort | n | acc(full) | 95% CI | acc(successor) | acc(album) | acc(performer) | acc(label) | acc(founder) | acc(birthplace) | acc(region) | acc(capital) | ∏acc | penalty | marginal | headroom |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 5,450 | 3.8% | 0.033–0.043 | 2.2% | 32.9% | 47.4% | 32.1% | 65.3% | 53.0% | 43.6% | 71.6% | 0.000 | +0.038 | +0.030 | NO |
| low | 5,450 | 4.2% | 0.037–0.047 | 0.1% | 24.9% | 38.2% | 14.7% | 60.0% | 39.7% | 29.7% | 55.9% | 0.000 | +0.042 | +0.028 | NO |

The penalty is only readable where `∏acc` has not collapsed, which is what the headroom column gates.

## Depth ladder — open-book

| depth | answers with | acc `none` (n=5,450) | acc `low` (n=5,450) | acc(hop) | expected | marginal | headroom |
|---|---|---|---|---|---|---|---|
| 1 | successor | 2.2% | 0.1% | 2.2% | - | - | NO |
| 2 | album | 17.3% | 3.6% | 32.9% | 0.0073 | +0.166 | NO |
| 3 | performer | 46.1% | 28.9% | 47.4% | 0.0821 | +0.379 | NO |
| 4 | label | 12.4% | 20.8% | 32.1% | 0.1477 | -0.024 | NO |
| 5 | founder | 8.1% | 6.6% | 65.3% | 0.0810 | +0.000 | NO |
| 6 | birthplace | 4.6% | 6.3% | 53.0% | 0.0430 | +0.003 | NO |
| 7 | region | 1.1% | 2.5% | 43.6% | 0.0199 | -0.009 | NO |
| 8 | capital | 3.8% | 4.2% | 71.6% | 0.0079 | +0.030 | NO |

Every depth is the SAME question truncated to its leading hops, asked of the same items, so a drop between rows is the cost of adding that hop rather than a harder question. `expected` and `marginal` are the first rung's (`none`) — `expected` = the depth below held as one fact × the hop it adds, `marginal` = the accuracy beyond it. A `NO` in headroom means `∏acc` has already collapsed there, so that row's penalty cannot move and must not be read. Source: adopted.

## Power

| items/cell | SE at p≈0.3 | detectable gap |
|---|---|---|
| 500 | 0.0205 | 0.081 |
| 1,000 | 0.0145 | 0.057 |
| 2,000 | 0.0102 | 0.041 |

This is why a design is sized before it is run: at 500/cell only a very large cell-to-cell difference is distinguishable from noise.

## Open-book leakage gate

| effort | n | acc(all) | leaked | n(clean) | acc(clean) | Δ |
|---|---|---|---|---|---|---|
| none | 5,450 | 3.8% | 9.7% | 4,923 | 0.2% | -0.036 |
| low | 5,450 | 4.2% | 1.8% | 5,354 | 3.7% | -0.005 |

A rescue claim must be gated on this: search routinely returns the gold outright, so the raw open-book curve cannot be distinguished from reading answers off snippets. The clean column is not a causal estimate either — it conditions on search having FAILED, which selects the rarer items, so it bounds the rescue from below rather than measuring it.
