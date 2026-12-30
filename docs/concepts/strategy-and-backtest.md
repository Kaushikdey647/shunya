# Strategy and backtest

`FinStrat` turns alpha scores into target weights for every bar. `FinBT` simulates the same `FinStrat` on its `finTs` with a jitted JAX scan. The live runner reuses `FinStrat` unchanged, so a deployed alpha behaves like its backtest.

## `FinStrat`: scores to targets

```python
FinStrat(fin_ts, alpha, FinStratParams(neutralization="market", truncation=0.0, decay=0.0, ...))
```

`FinStratParams` is a frozen, validated dataclass; the HTTP API accepts the same fields as `finstrat_config` JSON.

`weights()` builds one `AlphaContext` over the whole panel, calls `alpha(ctx)` once (it returns a `(time, n_tickers)` panel), then runs the steps below over every bar in one jitted function. It returns a `SignalPanel` (`dates`, `tickers`, `weights`, `tradable`, `rebalance`). `weights(tickers=...)` restricts the universe, so the alpha and every cross-section see only those names.

1. **NaN handling:** names with non-finite bars that day are dropped. Non-finite scores raise under `nan_policy="strict"` (default) or become 0 under `zero_fill`.
2. **Signal delay:** `signal_delay` bars of lag on the panel calendar.
3. **Decay:** per-name smoothing, `decay_mode="ema"` with coefficient `decay`, or `"linear"` with `decay_window` (BRAIN-style). `temporal_mode="elapsed_trading_time"` advances decay by trading-time distance instead of one step per bar.
4. **Truncation:** symmetric winsorization at `truncation` (in `[0, 0.5)`).
5. **Neutralization:** `market`, `none`, `sector`, `industry` or `group` (see [Alpha design](alpha-design.md#neutralization)).
6. **Caps:** `max_single_weight` caps any name's gross weight as a fraction of capital.

Each rebalance row has gross 1; multiply by capital for USD targets. The strategy keeps no state between runs.

## `FinBT`: simulation

```python
FinBT(fin_strat, cash=100_000, costs=CostModel(commission=0.0005, slippage_frac=0.0005)).run()
```

- Computes `fin_strat.weights()` once, then runs one jitted `lax.scan` over bars (`shunya/algorithm/simulator.py`). Each rebalance bar sizes dollar targets as `weight × equity` at bar T's close; orders fill at bar T+1's open, the same timing as the live runner's market-on-open orders. Fills are **fractional shares** and there is no cash/margin rejection; orders placed on the last bar never fill.
- `costs=CostModel(commission, slippage_frac)`: `commission` is a fraction of traded value; `slippage_frac` moves the open fill adversely (buys `open × (1 + s)`, sells `open × (1 − s)`), capped at the bar's high / low.
- **Partial history:** the simulation covers every date on which any ticker has a bar, so tickers may list late, miss sessions or delist. A ticker with no bar at all raises.
  - Day without a bar: orders for that name expire unfilled, no new order is placed, and the position is held at its last close.
  - No later bar in the window (delisting): the position closes at the last close, at no cost, on the next bar. The fill has `delisted: true`, and API results also list these under `delisted_exits`. Alpaca has no delisting returns, so a bankruptcy's final loss, or a buyout's final gain, can be missed.
- Optional post-pass constraints go in `constraints=ConstraintsConfig(...)`: `sector_gross_cap_fraction` (`sector_cap_mode`), `group_net_cap_fraction`, `turnover_budget_fraction`, `adv_participation_fraction`, combined by `constraints_mode` (`rescale` or `raise`). These are backtest-only; the live runner does not apply them.
- `run()` returns a `FinBTResults` (also kept on `FinBT.results`). `.metrics` and `.equity_curve` give the headline numbers, `.to_dict()` gives every view (metrics such as Sharpe, Sortino, max drawdown, CAGR and win rate, plus the equity curve, targets, exposures, turnover and trade events), and `shunya.viz.plot_backtest(results)` draws equity and drawdown (needs the `viz` extra). Views start at the first rebalance unless you pass `include_pre_execution=True`.

```python
import jax.numpy as jnp
from shunya import CostModel, FinBT, FinStrat, FinStratParams, FinTsConfig, TimescaleAlpacaProvider, finTs

cfg = FinTsConfig(start_date="2023-01-01", end_date="2024-01-01", ticker_list=["AAPL", "MSFT", "NVDA"])
fts = finTs(cfg, TimescaleAlpacaProvider())

def alpha(ctx) -> jnp.ndarray:
    return ctx.cs.rank(ctx.close / ctx.ts.mean(ctx.close, 50))

fs = FinStrat(fts, alpha, FinStratParams(neutralization="market", truncation=0.02))
results = FinBT(fs, cash=100_000.0, costs=CostModel(commission=0.0005)).run()  # FinBTResults
```

## Backtests through the API

The API queues backtests in Postgres and runs them in a worker task inside the API process (not a separate service unless you deploy one).

- **Window:** every job simulates `[2020-01-01, 2026-01-01)` on daily bars; client dates and bar spec are overwritten. Results exclude the test slice from 2025-01-01 unless `include_test_period_in_results` is set.
- **Universe:** `index_code` (members from `symbol_index_membership`), `universe_id` (a saved universe), or an explicit `fin_ts.ticker_list`. Index and universe jobs read stored bars only and validate coverage before queueing; `omit_*_members_missing_ohlcv` drops members with no bars instead of failing.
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

## Multiple strategies

There is no in-library blender. Run several alphas as sleeves of one live book: the runner sums per-sleeve USD targets (`sum_target_maps`) and splits fills back with `allocate_proportional_by_request` (`shunya/algorithm/portfolio_manager.py`). To blend inside one backtest, combine the signals in a single alpha (for example `0.5 * cs.zscore(a) + 0.5 * cs.zscore(b)`).

## Risk vetting

`PortfolioRiskEngine.vet()` with `RiskVetConfig` (`shunya/algorithm/risk_engine.py`) scales proposed USD targets in three steps: gross cap (`max_gross_fraction_of_equity` × equity), single-name cap (`max_single_name_fraction` × equity), then positive deltas to fit `buying_power_usd × buying_power_buffer`.

The live runner calls it on every book with the book's gross cap and single-name cap; backtests do not use it (they use the `FinBT` constraints above).
