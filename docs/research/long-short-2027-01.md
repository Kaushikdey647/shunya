# Buy only or long/short (January 2027)

**Decision (2027-01-01): keep the live algorithms buy only.** None of the eleven algorithms improves when it may also sell short, and no result is strong enough to be told apart from luck. Data from 2025 on was not looked at.

**Question.** `long_only` in `CONFIG` decides whether an algorithm may sell short. Does shorting its worst-ranked stocks add anything?

**Method**

- **Fair universe:** each year from 2018 to 2024 trades the 500 companies with the most trading on 1 January of that year, so no stock is picked with hindsight.
- **Same algorithms, same settings,** traded at the open with Alpaca costs, a 0.5% yearly borrow fee on shorts included.
- **Buy only:** 100% in stocks. **Long/short:** 50% long and 50% short, so it depends little on the market. **Hedged:** the buy-only portfolio with SPY sold short against its market exposure (without costs).
- `t` tells how clearly a result differs from zero; for buy only it is the lead over equal weights of the same 500 stocks. Above 2 would be interesting for one idea, about 3 for the best of eleven.

| Algorithm | Buy only: Sharpe | Largest drawdown | Return | t | Long/short: Sharpe | Largest drawdown | Return | t | Hedged: Sharpe | t |
|---|---|---|---|---|---|---|---|---|---|---|
| `mom_12_1_vol_scaled` | 0.84 | 34% | 191% | 1.1 | 0.33 | 16% | 21% | 0.9 | 0.43 | 1.1 |
| `low_beta_open` | 0.75 | 33% | 104% | -0.4 | -0.21 | 36% | -23% | -0.6 | 0.29 | 0.8 |
| `profitability_open` | 0.73 | 33% | 148% | 0.9 | 0.12 | 21% | 4% | 0.3 | 0.36 | 0.9 |
| `residual_momentum_open` | 0.72 | 40% | 153% | 0.8 | 0.33 | 13% | 16% | 0.9 | 0.15 | 0.4 |
| `lottery_avoid_open` | 0.70 | 35% | 111% | -0.3 | -0.14 | 29% | -14% | -0.4 | 0.24 | 0.6 |
| `same_month_open` (from 2019) | 0.69 | 37% | 128% | 0.0 | -0.16 | 21% | -7% | -0.4 | -0.03 | -0.1 |
| `earnings_growth_open` | 0.68 | 36% | 144% | 1.0 | 0.15 | 13% | 4% | 0.4 | 0.12 | 0.3 |
| `shareholder_yield_open` | 0.63 | 44% | 123% | 0.2 | -0.11 | 19% | -7% | -0.3 | 0.08 | 0.2 |
| `high_volume_open` | 0.60 | 39% | 116% | 0.2 | 0.27 | 10% | 8% | 0.7 | 0.02 | 0.0 |
| `earnings_yield_open` | 0.52 | 46% | 92% | -0.4 | -0.32 | 25% | -15% | -0.8 | -0.15 | -0.4 |
| `overnight_strength_open` | 0.47 | 41% | 83% | -0.5 | -0.16 | 17% | -9% | -0.4 | -0.23 | -0.6 |
| Equal weights | 0.61 | 38% | 115% | | | | | | | |
| SPY without dividends | 0.69 | 34% | 120% | | | | | | | |

**Reading it**

- **Most of the return is the market.** With market exposure mostly removed, the best algorithms keep 2 to 3% a year.
- **Shorts make losses smaller, not results better.** Drawdowns fall from 33-46% to 10-36%, but so do returns, far more than the risk.
- **Momentum is the least weak idea:** first of eleven buy only, ahead of equal weights in 5 of 7 years, and level with `residual_momentum_open` at the top of long/short. For lower market risk, hedging it with SPY did better than shorting single stocks.

**Limits.** 55 of the 782 companies have no SEC number on file, mostly delisted ones, so the four profit-based algorithms cannot rank them. `low_beta_open` and `residual_momentum_open` were run while `ts.regression` still gave new listings a beta after two days. It now needs 80% of the window; on S&P 100 members since 2018 that moves their returns by 5 and 2 points, and the Sharpe ratios by at most 0.02. Each year starts from cash. The borrow fee is an assumption: Alpaca charges nothing for easy-to-borrow stocks today, and which stocks were borrowable in the past is unknown.
