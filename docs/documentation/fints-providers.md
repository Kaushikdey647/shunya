# Data layer: `finTs` and providers

## `finTs`

`finTs` loads one or many tickers and builds a panel (MultiIndex `(Ticker, Date)` in the usual workflow) whose columns include raw **Open / High / Low / Close / Volume** first, then indicators such as `VWAP`, `SMA_50`, `RSI_14`, … (see `shunya.utils.indicators.STRATEGY_FEATURES_LIVE` for default ordering).

Classification columns (**`Sector`**, **`Industry`**, …) come from Timescale / SEC reference data when available (with deterministic `Unknown*` fallbacks). These matter for sector/industry neutralization in **FinStrat**.

## `MarketDataProvider`

History loading is abstracted under `shunya.data.providers`:

| Provider | Typical use |
|----------|-------------|
| **`AlpacaHistoricalMarketDataProvider`** | Live Alpaca bars; **strict** if any requested symbol lacks bars beyond `max_missing_fraction`. |
| **`TimescaleAlpacaProvider`** | Read stored Alpaca daily bars (`alpaca_bars_daily`) from Postgres/Timescale after ingest, adjusted at read time. |

**Contract:** `DatetimeIndex` named `Date`, normalized per `BarSpec` / `BarIndexPolicy`.

## `DecisionContext`

`DecisionContext` (`shunya.algorithm.decision`) pins **signal time** and **data provenance** (`alpaca_bars`) so research and live workflows stay aligned with broker tape. Use it when resolving `as_of` against a panel for decisions that must align with execution data.

## Trading-time axis

- **`trading_axis_mode="observed"`** — calendar derived from observed panel rows (legacy-friendly).
- **`trading_axis_mode="canonical"`** — canonical US-equities trading calendar for the selected `BarSpec` (weekend gaps removed from bar progression).
- **`strict_trading_grid=True`** — enforce provider timestamps on the canonical grid with no in-session holes.

These interact with **FinStrat** temporal modes (`bar_step` vs `elapsed_trading_time`); see [FinStrat and FinBT](finstrat-finbt.md).

## Fundamentals

Statement **`fun.*`** comes from SEC XBRL **`sec_facts`** via **`SecCompanyfactsFundamentalProvider`** (filed date → next session visibility, then forward-fill). Ingest with **`shunya-timescale ingest-companyfacts`** after **`sync-reference`**; see [Local Timescale](../data_timescale.md) and [Fundamentals for alphas](../concepts/fundamentals-for-alphas.md).

## Further reading

- [Local Timescale](../data_timescale.md) — migrate, ingest, read in `finTs`.
- [Market data routing](../market_data_routing.md) — route modes and provenance.
