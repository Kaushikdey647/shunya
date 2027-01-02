# Ten ideas, one rule each (January 2027)

**Decision (2027-01-01): nothing deployed.** `earnings_growth_open` is worth a closer look, `same_month_open` needs more history, the other eight are rejected. The hold-out period from 2025 was not looked at.

**Method.** Each algorithm is one published idea with settings chosen before the first run and the same `CONFIG` for all. Two bugs in the fundamentals and a warm-up gap in `lottery_avoid_open` were fixed before the affected backtests. S&P 100 members until the end of 2024, Alpaca costs, long only, traded at the open. Start dates differ with the look-back, so each row has its own benchmark figures.

| Algorithm | Return | Same stocks, equal weights | SPY | Sharpe | Largest drawdown | Years ahead of equal weights | t of the excess | Long/short Sharpe | Scenarios ahead of SPY |
|---|---|---|---|---|---|---|---|---|---|
| `earnings_growth_open` | 340% | 264% | 196% | 1.07 | 30% | 6 of 8 | 1.1 | 0.17 | 6 of 8 |
| `same_month_open` | 211% | 186% | 155% | 1.00 | 30% | 3 of 6 | 0.6 | 0.11 | 4 of 5 |
| `profitability_open` | 283% | 289% | 211% | 0.95 | 31% | 6 of 9 | 0.0 | -0.18 | 5 of 8 |
| `overnight_strength_open` | 277% | 324% | 232% | 0.86 | 36% | 3 of 9 | -0.5 | -0.35 | 4 of 8 |
| `high_volume_open` | 248% | 321% | 228% | 0.84 | 35% | 4 of 9 | -1.2 | -0.52 | 5 of 8 |
| `residual_momentum_open` | 169% | 189% | 145% | 0.81 | 37% | 2 of 7 | -0.3 | -0.08 | 3 of 7 |
| `lottery_avoid_open` | 210% | 363% | 254% | 0.90 | 34% | 1 of 9 | -2.2 | -0.80 | 2 of 8 |
| `shareholder_yield_open` | 202% | 264% | 196% | 0.81 | 38% | 3 of 8 | -1.0 | -0.71 | 4 of 8 |
| `earnings_yield_open` | 162% | 268% | 198% | 0.68 | 42% | 3 of 8 | -1.4 | -0.71 | 3 of 8 |
| `low_beta_open` | 152% | 268% | 198% | 0.88 | 29% | 1 of 8 | -1.6 | -0.70 | 3 of 8 |

Scenarios use the top 200 stocks by liquidity at the time, so they are free of the bias from today's index members.

**Reading it**

- A t-value of 1.1 is not evidence. Among ten ideas without any edge, the best one reaches about 1.5 on average.
- Beating SPY means little here: equal weights of today's S&P 100 members beat it too, because the list contains the winners.
- Doubled costs change no ranking; `high_volume_open` loses most (227% instead of 248%).
- In the scenarios `earnings_growth_open` is on average 3.7 points ahead of SPY, 2.1 without the COVID window.

**Follow-up (2027-01-01).** On the 500 most traded stocks of each year, without hindsight, `earnings_growth_open` no longer stands out: see [Buy only or long/short](long-short-2027-01.md). Rerunning all ten after the short-selling changes gave the same figures.

**Next.** Vary the look-back and scaling of `earnings_growth_open` only with a new reason to expect an edge; the hold-out stays unused.
