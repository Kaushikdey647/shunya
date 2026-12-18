# Alpha evaluation

## What an alpha is

An alpha is a repeatable rule that gives each asset \(i\) at time \(t\) a score \(s_{i,t}\) using only information available at \(t\). Higher-scored names should, in expectation, outperform lower-scored ones over the next rebalance. The rule encodes a hypothesis (cheap stocks outperform) or a statistical regularity (medium-term momentum persists).

Returns come from exposure, not from the formula:

1. The signal \(s_{i,t}\) ranks names.
2. `FinStrat` turns scores into weights \(w_{i,t}\).
3. Realized PnL is \(R_t = \sum_i w_{i,t-1}\, r_{i,t}\) minus costs.

`FinBT` simulates that path with explicit `commission` and `slippage_frac`, so gross signal quality and net implementable performance can be compared.

## How to evaluate

- **Tune and test windows.** API backtests always simulate `[2020-01-01, 2026-01-01)`. Results exclude the test slice from 2025-01-01 unless the request sets `include_test_period_in_results`. Tune on the first part; look at the test slice once.
- **Benchmark.** Compare against the cap-weighted return of the same universe (the default) or an explicit ticker such as `SPY`; see [Strategy and backtest](strategy-and-backtest.md#benchmark).
- **Stability.** Performance that decays across sub-periods often means a spurious or crowded effect.
- **Turnover and capacity.** High turnover erodes net returns; check the turnover series and cost sensitivity.
- **Survivorship.** Universes built from today's tradable names overstate history. Stored bars keep delisted symbols, but index memberships are current, not point-in-time. The backtest UI surfaces this when you pick an index universe; point-in-time liquidity tiers ([#18](https://github.com/Kaushikdey647/shunya/issues/18)) are the planned replacement.

## Metrics

Notation: portfolio return \(R_t\), risk-free rate \(r_f\) (0 in daily research), \(\mu\) and \(\sigma\) the sample mean and standard deviation over the window.

**Sharpe ratio**, annualized with \(\sqrt{252}\) for daily data:

\[
\text{SR} = \frac{\mu(R_t - r_f)}{\sigma(R_t)}
\]

**Sortino ratio**, penalizing downside only, with \(d_t = \min(0, R_t - \text{MAR})\):

\[
\text{Sortino} = \frac{\mu(R_t - r_f)}{\sigma(d_t)}
\]

**Maximum drawdown** on wealth \(W_t = \prod_{k \le t}(1+R_k)\):

\[
\text{MDD} = \min_t \frac{W_t - \max_{s \le t} W_s}{\max_{s \le t} W_s}
\]

**Hit rate:** fraction of periods with \(R_t > 0\). Useful, not sufficient.

**Turnover:**

\[
\text{Turnover}_t = \tfrac{1}{2}\sum_i |w_{i,t} - w_{i,t-1}|
\]

**Information coefficient:** cross-sectional correlation between the signal and the forward return over horizon \(h\):

\[
\text{IC}_t = \text{corr}\big(s_{i,t},\, r_{i,t+1:t+h}\big)
\]

A stable positive mean IC suggests predictive content; check how it decays with \(h\).

## Where the numbers come from

| Output | Surface |
|--------|---------|
| Equity curve, Sharpe, Sortino, drawdown, CAGR, win rate | `FinBT(...).run().to_dict()`; API result JSON; UI backtest page |
| Return quantiles, single-factor regression on the Fama–French market factor (daily file from Kenneth French's data library), turnover history | `shunya.algorithm.backtest_analytics` |
| Benchmark correlation and buy-and-hold curve | API result `benchmark` block |

Math on this site uses `\(` … `\)` inline and `\[` … `\]` for display (pymdownx Arithmatex).
