# Core: US stocks sized by volatility, plus gold (`algorithms/core_vol_target_open.py`)

**Decision (2027-01-01): candidate for the paper account, not deployed.** It earns less than SPY with much smaller losses.

**Idea.** Stocks pay for bearing risk, and that risk comes in clusters. Hold 80% SPY and 20% gold (GLD). When the portfolio's volatility over 21 days, both holdings together, is above 12% a year, every position shrinks and the rest is cash. Traded at the open.

| Platform backtest, 2 bps slippage | Return per year | Sharpe | Largest drawdown | Worst day |
|---|---|---|---|---|
| Core, February 2016 to 2024 | 12.5% | 1.19 | 15.8% | -3.7% |
| SPY | 15.3% | 0.90 | 33.8% | -10.8% |
| Core, 2025 to 2026 | 8.7% | 0.74 | 12.1% | -3.3% |
| SPY, 2025 to 2026 | 12.6% | 0.76 | 18.8% | -5.9% |

- **Hold-out:** the rule set beforehand was a positive return, a Sharpe at least SPY's and a smaller drawdown. The first version, which sized only SPY by its own volatility, passed narrowly (0.78). This version was chosen afterwards, to size by the whole portfolio, and **misses the Sharpe condition narrowly**. The hold-out is used up, so only new data can settle it.
- **Nearby settings until 2024:** limits of 10 to 14% and 21 to 63 days give a Sharpe of 1.04 to 1.17 and drawdowns of 13 to 19%.
- **Costs:** five times the slippage lowers the return by 0.2 to 0.3 points.
- **How often it was up:** 62% of weeks, 68% of months, 88% of one-year periods. Worst month -14%.

## Why not a stock-picking algorithm

Earlier full-period tests used today's index members, which contain the winners. Here every month uses the 200, 500 or 1,000 most traded companies **of that time**, delisted ones included. Each signal holds the 50 best stocks with equal weights, rebalanced monthly, at 5 bps per trade, until the end of 2024.

| Top 500 | Return per year minus SPY | t of the difference | Years ahead of SPY |
|---|---|---|---|
| Equal weights | -3 points | -1.0 | 1 of 8 |
| Momentum 12-1 | +3 | 0.8 | 3 of 8 |
| Above 200-day average | +4 | 0.8 | 3 of 8 |
| Return on equity (from 2018) | +2 | 1.0 | 3 of 7 |
| Earnings growth (from 2018) | +1 | 0.4 | 3 of 7 |
| Momentum + profitability + earnings growth (from 2018) | +1 | 0.4 | 3 of 7 |
| Low volatility | -5 | -1.2 | 2 of 8 |
| One-month reversal | -10 | -0.5 | 3 of 8 |

About 60 runs were made, and the best t was 1.6 (top 1,000, above the 200-day average). The best of that many worthless signals would do as well. `earnings_growth_open`, the best of the [ten ideas](ten-ideas-2027-01.md), does not hold up here.

Index timing did not help either: SPY above its 200-day average earned 4 points a year less than SPY, and holding SPY only overnight earned almost nothing after costs.

**Limits**

- Gold was chosen with the knowledge that it did well in these years. Without it the Sharpe of the first version until 2024 is 0.98 instead of 1.12 in the research script.
- Ten years with mostly rising stocks. In a long fall it loses money too, only less.
- Paper accounts pay no dividends (about 1% a year for SPY) and no interest on cash, so paper results will be lower than these.
