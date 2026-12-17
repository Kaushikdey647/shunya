# Strategy and backtest

`FinStrat` turns alpha scores into dollar targets each bar. `FinBT` simulates the same `FinStrat` on its `finTs` with a jitted JAX scan. The live runner reuses `FinStrat` unchanged, so a deployed alpha behaves like its backtest.

## `FinStrat`: scores to targets

```python
FinStrat(fin_ts, alpha, neutralization="market", truncation=0.0, decay=0.0, ...)
```

For each bar, `pass_` builds an `AlphaContext` from the panel up to that bar, calls `alpha(ctx)`, then:

1. **NaN handling:** names with non-finite bars that day are dropped. Non-finite scores raise under `nan_policy="strict"` (default) or become 0 under `zero_fill`.
2. **Signal delay:** `signal_delay` bars of lag on the panel calendar.
3. **Decay:** per-name smoothing, `decay_mode="ema"` with coefficient `decay`, or `"linear"` with `decay_window` (BRAIN-style). `temporal_mode="elapsed_trading_time"` advances decay by trading-time distance instead of one step per bar.
4. **Truncation:** symmetric winsorization at `truncation` (in `[0, 0.5)`).
5. **Neutralization:** `market`, `none`, `sector`, `industry` or `group` (see [Alpha design](alpha-design.md#neutralization)).
6. **Caps:** `max_single_weight` caps any name's gross weight as a fraction of capital.

The result is a USD target per ticker for the given capital.

## `FinBT`: simulation

```python
FinBT(fin_strat, cash=100_000, commission=0.0005, slippage_pct=0.0005).run()
```

- Computes `fin_strat.weights()` once, then runs one jitted `lax.scan` over bars (`shunya/algorithm/simulator.py`). Each rebalance bar sizes dollar targets as `weight × equity` at bar T's close; orders fill at bar T+1's open, the same timing as the live runner's market-on-open orders. Fills are **fractional shares** and there is no cash/margin rejection; orders placed on the last bar never fill.
- `commission` is a fraction of traded value; `slippage_pct` moves the open fill adversely (buys `open × (1 + s)`, sells `open × (1 − s)`), capped at the bar's high / low.
- Every ticker needs finite OHLCV on the simulation calendar (the aligned calendar, or the dates all tickers share); otherwise `run()` raises and asks for `finTs.align_universe(...)`.
- Optional post-pass constraints: `sector_gross_cap_fraction` (`sector_cap_mode`), `group_net_cap_fraction`, `turnover_budget_fraction`, `adv_participation_fraction`, combined by `constraints_mode` (`rescale` or `raise`). These are backtest-only; the live runner does not apply them.
- `run()` returns a `FinBTResults` (also kept on `FinBT.results`). `.metrics` and `.equity_curve` give the headline numbers, `.to_dict()` gives every view (metrics such as Sharpe, Sortino, max drawdown, CAGR and win rate, plus the equity curve, targets, exposures, turnover and trade events), and `.plot()` draws equity and drawdown. Views start at the first rebalance unless you pass `include_pre_execution=True`.

```python
import jax.numpy as jnp
from shunya import FinBT, FinStrat, TimescaleAlpacaProvider, finTs

fts = finTs("2023-01-01", "2024-01-01", ["AAPL", "MSFT", "NVDA"], market_data=TimescaleAlpacaProvider())

def alpha(ctx) -> jnp.ndarray:
    return ctx.cs.rank(ctx.close / ctx.ts.mean(ctx.close, 50))

fs = FinStrat(fts, alpha, neutralization="market", truncation=0.02)
results = FinBT(fs, cash=100_000.0, commission=0.0005).run()  # FinBTResults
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

## Multi-strategy blending

`PortfolioConstructionService` (`shunya/algorithm/portfolio_manager.py`) combines several `FinStrat` instances that share one `finTs` (and identical tickers on the execution date) into one target book. It dispatches on the book config:

| Config | Aggregation | How |
|--------|-------------|-----|
| `TargetBlendConfig(strategies=((id, fin_strat, weight), ...))` | Late (target blend) | Each strategy runs its full `pass_` with `weight × capital`, including its own neutralization; the USD maps are summed. |
| `AlphaBlendConfig(registry, master, ...)` | Early (alpha blend) | All sub-strategies score one shared `AlphaContext`; raw scores are blended by normalized `conviction_z` (`StrategyRegistry` of `StrategySpec`), then a single **master** `FinStrat` applies decay, truncation, neutralization and scaling. Optional dampening: if the maximum pairwise rolling correlation of raw score paths exceeds `correlation_max_pairwise_threshold`, capital is multiplied by `correlation_penalty`. |

`construct(capital=..., execution_date=...)` returns a `PortfolioConstructionResult`: `targets`, `blend_mode`, `requested_capital`, `active_capital`, `correlation_penalty_applied`, `max_pairwise_correlation`, `tickers`, `execution_date_iso`. `net_targets(...)` returns only the targets. The service also keeps a `RollingSharpeTracker` fed with caller-supplied returns (`record_strategy_return`) or an optional `StrategyReturnFeed`. `PortfolioManager` (target blend) and `AlphaBlendPortfolioManager` (alpha blend) are thin facades over the service.

**Where it is used:** it is a library API for notebooks and custom scripts. The API backtest worker runs one alpha per job and does not call it. The live runner does not call it either: it nets sleeves itself by summing per-sleeve USD targets (`sum_target_maps`), which is a target blend, and splits fills back with `allocate_proportional_by_request`. The UI's Portfolios pages (alpha blend / target blend selector) are a browser-local planning sandbox stored in `localStorage` and do not call this code.

## Risk vetting

`PortfolioRiskEngine.vet()` with `RiskVetConfig` (`shunya/algorithm/risk_engine.py`) checks proposed USD targets against equity: gross cap (`max_gross_fraction_of_equity`, `max_gross_book_usd`), single-name cap, ADV participation and turnover on deltas, sector gross/net caps, volatility targeting, buying power and shortability, with `constraints_on_breach` = `rescale` or `raise`. CVXPY-backed joint solving (`use_cvxpy`) needs the `[risk]` extra.

The live runner calls it on every book with the book's gross cap and single-name cap; backtests do not use it (they use the `FinBT` constraints above).
