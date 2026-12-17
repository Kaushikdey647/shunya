# Glossary

| Term | Meaning |
|------|---------|
| **Alpha (finance)** | Cross-sectional score \(s_{i,t}\) used to rank or weight names; see [Alpha design](../concepts/alpha-design.md). |
| **Alpha (product)** | A named strategy: Python body (`source_code` or allow-listed `import_ref`) plus FinStrat config, stored via `/alphas`. |
| **`AlphaContext` (`ctx`)** | What an alpha function receives: OHLCV fields, fundamentals (`ctx.fun.*`), features and operators. |
| **`alpaca_bars_daily`** | Raw daily Alpaca bars per symbol, session and feed; adjusted at read time. |
| **`api_runtime_config`** | Database overlay for runtime tunables; read by `GET /settings/app`, written by `PATCH /settings/app`. |
| **Benchmark (synthetic)** | Default backtest benchmark: cap-weighted total return of the job's own members (SEC shares × close). |
| **Book / sleeve** | Live runner grouping: one active book holds sleeves, each a deployed strategy version with its own ledger. |
| **`cross_section` (`cs`)** | Cross-sectional operators (`rank`, `zscore`, …) on per-session vectors. |
| **`DecisionContext`** | Pins the signal time and data provenance of a decision. |
| **Feed** | Alpaca bar feed: `sip` (all exchanges, default for stored history) or `iex` (fallback). |
| **`finTs`** | Multi-ticker panel builder: OHLCV, features, optional fundamentals and classifications, trading calendar. |
| **`FinBT`** | JAX simulator that runs a FinStrat's whole-panel weights over its `finTs` panel with costs, constraints and daily rebalancing. |
| **`FinStrat`** | Binds a panel to `alpha(ctx) -> weights` with neutralization, decay, truncation and temporal modes. |
| **`fun.*`** | Point-in-time SEC XBRL fundamentals exposed to alphas; visible from the session after the filing date. |
| **`has_alpaca_data`** | Symbol flag: Alpaca serves bars for it. Entities without data are skipped outside ticker info. |
| **`include_test_period_in_results`** | Backtest flag: `false` drops data from 2025-01-01 onward from stored metrics (tune-only view). |
| **Index backtest** | `POST /backtests` with `index_code`: members from `symbol_index_membership` (current constituents), Timescale bars. |
| **`is_alpaca_tradable`** | Symbol flag: tradable at Alpaca today. Trading paths filter on it; historical reads never do. |
| **Kill switch** | Sticky live-runner halt (`halt`, `cancel`, `flatten`) set via `shunya-live halt` or `/live/kill`. |
| **`MarketDataProvider`** | Pluggable bar loader: `TimescaleAlpacaProvider` (stored bars) or `AlpacaHistoricalMarketDataProvider` (live REST). |
| **OPG order** | Market-on-open order filled at the next session's opening auction; what the daily runner submits. |
| **`PortfolioConstructionService`** | Blends several strategies' targets into one portfolio (`shunya.algorithm.portfolio_manager`). |
| **`PortfolioRiskEngine`** | Pre-trade risk vetting of targets; covariance-based pieces need the `[risk]` extra. |
| **Trade-desk token** | `SHUNYA_API_TRADE_DESK_TOKEN`; clients send `X-Shunya-Trade-Desk-Token` for settings writes and the live bridge. |
| **Universe (saved)** | Named ticker set in `api_universes` / `api_universe_members`, managed via `/universes`. |
| **Worker** | Asyncio task in the API process that claims queued `api_backtest_jobs` rows. |
