# 5-day reversal at the close (`algorithms/reversal_5d_close.py`)

**Decision (2026-12-31): rejected.** Not deployed; the held-out period from 2025 was not looked at.

**Idea.** Large stocks that fell unusually far in a week recover part of it. Long only, signal from pre-close bars, filled in the same day's closing auction.

S&P 100 members, 2016 to 2024, Alpaca costs, SPY as benchmark:

| Run | Total return | Sharpe | Largest drawdown | Scenarios ahead of SPY |
|---|---|---|---|---|
| Reversal | 282% | 0.83 | 40.9% | 6 of 9 |
| Reversal, doubled costs | 206% | 0.71 | 41.1% | 5 of 9 |
| Reversal, slower (`decay` 0.9) | 381% | 0.94 | 42.2% | 7 of 9 |
| Same stocks, equal weights | 329% | 0.99 | 34.7% | 10 of 10 |
| SPY | 254% | | | |

**Why rejected**

- The rule set beforehand was to stop if doubled costs remove the edge. They do: 206% against 254% for SPY. It trades about 40% of the portfolio per rebalance.
- Holding the same stocks equally did better with a smaller drawdown and almost no trading. The apparent edge over SPY comes from using **today's** index members, not from the signal.
- It trailed SPY in 2021, 2023 and 2024.

The slower version looks better, but it was tried after seeing the first result and its drawdown is still far larger than equal weights. It would need a point-in-time universe and new data to count as evidence.

**Limits.** The equal-weight row starts 2016-01, the reversal a few weeks later because of its warm-up, so it has one scenario more and its own SPY figure (237%).

**Lesson for other algorithms.** With `"index"` as the universe, always compare with equal weights of the same members, not only with SPY.
