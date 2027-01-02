# Strategy and backtest

`FinStrat` turns alpha scores into target weights for every bar. `FinBT` simulates the same `FinStrat` on its `FinTs` with a jitted JAX scan. The live runner reuses `FinStrat` unchanged, so a deployed alpha behaves like its backtest.

## `FinStrat`: scores to targets

```python
FinStrat(fin_ts, alpha, FinStratParams(neutralization="market", truncation=0.0, decay=0.0, ...))
```

`FinStratParams` is a frozen, validated dataclass; the HTTP API accepts the same fields as `finstrat_config` JSON.

`weights()` builds one `AlphaContext` over the whole panel, calls `alpha(ctx)` once (it returns a `(time, n_tickers)` panel), then runs the steps below over every bar in one jitted function. It returns a `SignalPanel` (`dates`, `tickers`, `weights`, `tradable`, `rebalance`). `weights(tickers=...)` restricts the universe, so the alpha and every cross-section see only those names.

1. **NaN handling:** names with non-finite bars that day are dropped. Non-finite scores raise under `nan_policy="strict"` (default); under `zero_fill` those names get no position that day and are left out of the cross-section.
2. **Signal delay:** `signal_delay` bars of lag on the panel calendar.
3. **Decay:** per-name smoothing, `decay_mode="ema"` with coefficient `decay`, or `"linear"` with `decay_window` (BRAIN-style). `temporal_mode="elapsed_trading_time"` advances decay by trading-time distance instead of one step per bar.
4. **Truncation:** symmetric winsorization at `truncation` (in `[0, 0.5)`).
5. **Neutralization:** `market`, `none`, `sector`, `industry` or `group` (see [Alpha design](alpha-design.md#neutralization)).
6. **Caps:** `max_single_weight` caps any name's gross weight as a fraction of capital.

`long_only=True` keeps the positive half of the weights and rescales it to gross 1. `long_only=False` also holds the negative half as short positions; gross 1 then counts both sides. Live trading follows the same setting.

Each rebalance row has gross 1, or less with `exposure="signal"`, which keeps the scores as portfolio fractions and leaves the rest in cash; multiply by capital for USD targets. The strategy keeps no state between runs.

## `FinBT`: simulation

```python
FinBT(fin_strat, cash=100_000, costs=CostModel(commission=0.0005, slippage_frac=0.0005)).run()
```

- Computes `fin_strat.weights()` once, then runs one jitted `lax.scan` over bars (`shunya/algorithm/simulator.py`). Timing follows the strategy's `execution_mode`, the same as the live runner:
    - `open`: the signal sees bar T; targets are sized at T's close; orders fill at T+1's open.
    - `close`: the signal only sees **pre-close bars** (each session up to 30 minutes before its close); targets are sized at the pre-close price; orders fill at T's official close. Needs `FinTsConfig(execution_mode="close")` and ingested pre-close bars.
  Shares are **fractional** unless `whole_shares=True`, and there is no cash/margin rejection; orders placed on the last bar never fill.
- `whole_shares=True`: holds the [best whole-share positions](live-trading.md#best-whole-share-positions) for `cash` at raw prices, as live trading does. Set `cash` to what the algorithm gets in the live book. It takes about 40 seconds per 1,000 days and 100 stocks; the cost table then repeats the same trades at other costs.
- `costs=CostModel(commission, slippage_frac, impact_frac, borrow_rate, regulatory_fees)`:
    - `commission`: fraction of traded value (Alpaca charges none).
    - `slippage_frac`: moves the auction fill adversely, capped at the bar's high / low.
    - `impact_frac`: square-root market impact, `impact_frac × sqrt(order value / day's dollar volume)`.
    - `borrow_rate`: yearly fee on the value of short positions, charged per calendar day held. Dividends on shorts are paid through the adjusted prices.
    - `regulatory_fees`: SEC and FINRA fees on sells, at the rates in force on each trade date (`shunya/algorithm/regulatory_fees.py`).
    - The API default is `ALPACA_COST_MODEL`: no commission, 2 bps slippage, 0.02 impact, 0.5% borrow rate, fees on. Alpaca lends easy-to-borrow stocks for free today; the rate allows for stocks that were harder to borrow in the past, which no data source records. Every API result also reports the return at higher costs (`cost_sensitivity`).
- **Partial history:** the simulation covers every date on which any ticker has a bar, so tickers may list late, miss sessions or delist. A ticker with no bar at all raises.
  - Day without a bar: orders for that name expire unfilled, no new order is placed, and the position is held at its last close.
  - No later bar in the window (delisting): the position closes at the last close, at no cost, on the next bar. The fill has `delisted: true`, and API results also list these under `delisted_exits`. Alpaca has no delisting returns, so a bankruptcy's final loss, or a buyout's final gain, can be missed.
- Optional post-pass constraints go in `constraints=ConstraintsConfig(...)`: `group_gross_cap_fraction` (`group_gross_cap_mode`), `group_net_cap_fraction`, `turnover_budget_fraction`, `adv_participation_fraction`, combined by `constraints_mode` (`rescale` or `raise`). The live runner applies the constraints stored with a deployed version (see [Live trading](live-trading.md#books-and-sleeves)).
- `run()` returns a `FinBTResults` (also kept on `FinBT.results`). `.metrics` and `.equity_curve` give the headline numbers, `.to_dict()` gives every view (metrics such as Sharpe, Sortino, max drawdown, CAGR and win rate, plus the equity curve, targets, exposures, turnover and trade events), and `shunya.viz.plot_backtest(results)` draws equity and drawdown (needs the `viz` extra). Views start at the first rebalance unless you pass `include_pre_execution=True`.

```python
import jax.numpy as jnp
from shunya import CostModel, FinBT, FinStrat, FinStratParams, FinTsConfig, TimescaleAlpacaProvider, FinTs

cfg = FinTsConfig(start_date="2023-01-01", end_date="2024-01-01", ticker_list=["AAPL", "MSFT", "NVDA"])
fts = FinTs(cfg, TimescaleAlpacaProvider())

def alpha(ctx) -> jnp.ndarray:
    return ctx.cs.rank(ctx.close / ctx.ts.mean(ctx.close, 50))

fs = FinStrat(fts, alpha, FinStratParams(neutralization="market", truncation=0.02))
results = FinBT(fs, cash=100_000.0, costs=CostModel(commission=0.0005)).run()  # FinBTResults
```

## Backtests through the API

The API queues backtests in Postgres and runs them in a worker task inside the API process (not a separate service unless you deploy one).

- **Window:** every job simulates 2016-01-01 to the last session whose bars are due (four hours after its close) on daily bars unless the request narrows it. `report_start` keeps the strategy in cash before a date, so earlier bars only feed look-backs. Results exclude the test slice from 2025-01-01 unless `include_test_period_in_results` is set.
- **Universe:** `index_code` (members from `symbol_index_membership`), `universe_id` (a saved universe), or an explicit `fin_ts.ticker_list`. Index and universe jobs read stored bars only and validate coverage before queueing; `omit_*_members_missing_ohlcv` drops members with no bars instead of failing.
- **Isolation:** each job runs in its own process on a snapshot of the alpha taken when it was queued. A job over `SHUNYA_API_BACKTEST_TIMEOUT_SECONDS` (default 900) is killed and marked failed. Queueing the same job twice returns the one already waiting or running.
- **Fundamentals:** attached automatically when the alpha source uses `fun.`.

```mermaid
sequenceDiagram
    participant UI
    participant API as POST /backtests
    participant DB as Postgres (api_backtest_jobs)
    participant W as backtest_worker_loop
    participant R as run_backtest_job
    UI->>API: alpha_id, universe, finstrat_override, finbt
    API->>API: normalize window, resolve index / universe, validate bars
    API->>DB: insert queued job
    API-->>UI: job id
    W->>DB: claim_next_queued_job (FOR UPDATE SKIP LOCKED)
    W->>R: execute_claimed_backtest_job
    R->>R: build_fin_ts → FinStrat → FinBTBacktestEngine (FinBT)
    R->>R: tune/test filter, serialize, benchmark
    R->>DB: mark_job_succeeded (result_payload, result_summary)
    UI->>API: GET /backtests/{id}, GET /backtests/{id}/result
```

A failed job stores an `error_code` from `shunya.errors.ErrorCode`. The worker publishes `backtest.queued`, `backtest.started`, `backtest.succeeded` and failure notifications to the UI.

## Benchmark

Every API backtest result carries a `benchmark` block with correlation to the strategy, total return and a buy-and-hold curve aligned to the strategy bars.

- **Explicit ticker** (`benchmark_ticker`, e.g. `SPY`): loaded through the same provider route as the strategy. `kind: "ticker"`.
- **Default, no ticker:** the **cap-weighted total return of the backtest's own members** (`shunya.data.timescale.benchmark`). `kind: "cap_weighted_universe"`.
  - Daily return = previous-session cap-weighted mean of member returns on fully adjusted closes (dividends included).
  - Market cap = point-in-time SEC `Shares_Outstanding` (visible the session after filing) × close. Shares and close are both put in latest share units (shares × split volume factor at their visibility date, times the split-adjusted close), so a split between a filing and a bar does not distort caps.
  - Members without shares or a bar that day are left out of that day's weights; the block reports coverage (`n_members_with_shares`, `mean_weighted_members`).
  - Needs the database; with `market_data_provider="alpaca"` and no database the block holds an error instead.

## Scenario suites

One long backtest can hide a strategy that only worked in one regime. A **scenario suite** runs the alpha on 12 market events (`shunya/data/scenarios.py`), each a window of ±5 months, and reports one result per event.

- **Universe:** you pick a liquidity tier: the top 100, 200, 500 or 1000 US companies by median dollar volume **as of the day before each window**, including names that delisted later. Funds are left out by the name and SIC code valid on that day; changes before 2027 are unknown, so a ticker reused earlier can be misjudged.
- **Feasibility first:** `POST /scenario-suites/check` reports which scenarios have enough stored history for the tier and the warm-up. The two 2016 events fail with a long warm-up, because Alpaca data starts in 2016.
- **Hold-out:** scenarios that reach into 2025 or later run only with `include_test_period`.

Start one from **Scenarios** in the UI or `POST /scenario-suites`.

## Multiple strategies

There is no in-library blender. Run several alphas as sleeves of one live book: the runner sums per-sleeve USD targets (`sum_target_maps`) and splits fills back with `allocate_proportional_by_request` (`shunya/algorithm/sleeve_netting.py`). To blend inside one backtest, combine the signals in a single alpha (for example `0.5 * cs.zscore(a) + 0.5 * cs.zscore(b)`).

## Risk vetting

`PortfolioRiskEngine.vet()` with `RiskVetConfig` (`shunya/algorithm/risk_engine.py`) checks proposed USD targets in three steps: gross cap (`max_gross_fraction_of_equity` × equity, scales everything), single-name cap (`max_single_name_fraction` × equity, cuts only the names above it and leaves the rest in cash), then positive deltas to fit `buying_power_usd × buying_power_buffer`.

The live runner calls it on every book with the book's gross cap and single-name cap; backtests do not use it (they use the `FinBT` constraints above).
