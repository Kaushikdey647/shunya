# One-year strength on a one-month dip

*The algorithm `high_52w_open` and its stored backtests were removed on 2027-01-01. This note keeps the result.*

**Decision (2027-01-01): refine.** Not deployed. The hold-out period from 2025 has not been looked at.

**Idea.** Buy large stocks far above their one-year average price that have dipped below their one-month average. Long only, traded at the open.

| Check | Result |
|---|---|
| Scenarios (8, point-in-time top 200) | 7 positive, 5 beat SPY, mean excess +3.7 points, worst return -7.7%, largest drawdown 33.7% |
| Doubled costs | 5 of 8 beat SPY, mean excess +3.5 points |
| Backtest-expert score | 66 of 100, "Refine" (daily returns used as trades) |

S&P 100 members, May 2017 to 2024:

| Run | Total return | Sharpe | Largest drawdown |
|---|---|---|---|
| Base (252 / 20 days) | 343% | 1.07 | 31.8% |
| Long window 189 / 315 days | 329% / 336% | 1.06 / 1.05 | 32.2% / 32.1% |
| Short window 10 / 40 days | 338% / 342% | 1.07 / 1.07 | 31.7% / 31.7% |
| Without the dip term | 327% | 1.07 | 31.0% |
| Same stocks, equal weights | 238% | 0.94 | 34.5% |

**Why not deploy**

- The dip term adds almost nothing, so this is momentum again, close to [Momentum 12-1](mom-12-1.md), which failed its hold-out.
- Two scenarios carry the mean excess: without the late-2020 rotation and the 2021 meme squeeze it is about -0.1 points.
- The S&P 100 rows use today's members, which flatters every row, equal weights included.

**Next.** Measure how much it overlaps with Momentum 12-1. Use the hold-out only for a version that adds something to it.
