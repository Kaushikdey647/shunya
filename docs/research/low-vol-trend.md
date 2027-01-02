# Low volatility with a trend filter

*The algorithm `low_vol_trend_open` and its stored backtests were removed on 2027-01-01. This note keeps the result.*

**Decision (2027-01-01): rejected as a way to beat SPY.** Not deployed; the hold-out period was not looked at.

**Idea.** Hold large stocks with low volatility that trade above their 200-day average. Long only, traded at the open.

| Check | Result |
|---|---|
| Scenarios (8, point-in-time top 200) | 7 positive, **2 beat SPY**, mean excess -2.6 points |
| Doubled costs | 2 of 8 beat SPY, mean excess -2.7 points |
| S&P 100 members, 2016 to 2024 | 157% against 223% for SPY, Sharpe 0.83, largest drawdown 30.2% |

It helped only in the two falling markets (+5.2 points in late 2018, +9.5 in 2022) and still lost 32% in the 2020 crash. That is lower market exposure, not a stock-picking edge.
