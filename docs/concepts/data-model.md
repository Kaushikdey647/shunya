# Data model

Alpaca and SEC are **loaders only**. CLI jobs copy their data into Postgres/Timescale, and every backtest, universe and research panel reads from the database. Commands are in [Load market and reference data](../how-to/load-market-data.md). Column-level detail is in [Database schema](../reference/database.md).

## Symbol master

`symbols` is built from SEC `company_tickers.json` (ticker → CIK) and Alpaca `/v2/assets`, active and inactive. Two indexed flags drive everything downstream:

| Flag | Meaning | Used by |
|------|---------|---------|
| `is_alpaca_tradable` | Tradable at Alpaca today. | Live runner, deploys, live universes, `ingest-bars --scope tradable`. |
| `has_alpaca_data` | Alpaca serves bars for the symbol (set from `symbol_data_coverage`). | Skipping symbols without data everywhere except ticker info. |

**Survivorship rule:** historical data is never filtered by current tradability. Delisted symbols that have bars stay usable for backtests within their coverage window.

Classification comes from SEC submissions (`data.sec.gov/submissions/CIK##########.json`): `sic`, `sicDescription` and `ownerOrg` go into `sic_codes`; the company profile goes into `sec_companies`. The `symbol_reference` view gives one row per symbol with **sector = `owner_org`** and **industry = SIC description**. `finTs` attaches these as `Sector` / `Industry` columns (missing values become `UnknownSector` / `UnknownIndustry`), which sector and industry neutralization use.

## Daily bars

`alpaca_bars_daily` holds **raw** (unadjusted) daily bars per `(symbol_id, session_date, feed)`, with Alpaca's real `vwap` and `trade_count`. It is a Timescale hypertable.

- **Feed:** `sip` (all exchanges: official closes, consolidated volume, history since 2016) is the default. `iex` is a fallback. Which stored feed backtests, dashboards and analytics read is set by `SHUNYA_STORED_BAR_FEED` (default `sip`).
- **Calendar:** `market_sessions` is Alpaca's calendar. `symbol_data_coverage` records first/last session, bar count and missing sessions per symbol and feed.
- Daily bars are fetched after the close, past the free plan's 15-minute delay; sessions not yet closed past that delay are dropped.

### Corporate actions, adjusted at read time

`alpaca_corporate_actions` stores every Alpaca action with a per-event `price_factor` and `volume_factor`, computed once at ingest from the raw close of the session before the ex date:

| Action | Price factor | Volume factor |
|--------|-------------|---------------|
| Split `r = new/old` | \(1/r\) | \(r\) |
| Stock dividend `r = 1 + rate` | \(1/r\) | \(r\) |
| Cash dividend | \(1 - \text{rate}/\text{prev\_close}\) | 1 |
| Spin-off | not adjusted yet | |

A bar on date \(d\) is multiplied by the product of the factors of every action with ex date \(> d\) (`shunya.data.adjustments.adjust_bars`, modes `raw` / `split` / `all`). The latest bar is never scaled, so the last close stays the tradable price and stored history never goes stale when a new action arrives. `all` matches Alpaca's `adjustment=all`.

## SEC fundamentals

`sec_facts` stores allow-listed XBRL companyfacts concepts per CIK: `period_start`, `period_end`, `val`, `filed`, `accn`, `form`. A fact is **visible from the session after its `filed` date**, not from `period_end`. A restatement (later `accn` for the same period) applies from its own filed date. Derived `fun.*` fields, Q4 derivation and YTD differencing are covered in [Fundamentals](fundamentals.md).

## From database to panel

| Provider | Reads | Notes |
|----------|-------|-------|
| `TimescaleAlpacaProvider` | `alpaca_bars_daily`, `alpaca_corporate_actions`, `market_sessions`, `symbol_data_coverage` | Default for backtests. Daily only, `end` exclusive, `adjustment="all"` by default. Never calls an external API. |
| `SecCompanyfactsFundamentalProvider` | `sec_facts` | Point-in-time `fun.*` panel indexed by visibility date. |
| `AlpacaHistoricalMarketDataProvider` | Alpaca REST | Live fetch. Used by the live runner and as the instrument-page fallback. |

`TimescaleAlpacaProvider` builds an **outer join on the trading calendar**: a symbol without a bar on a session (halt, pre-listing, delisting, thin name) gets an all-NaN row instead of removing that date for the whole universe. Rows with partly non-finite OHLC or negative volume are blanked to gaps. Columns are `Open High Low Close Volume VWAP TradeCount`.

`finTs` keeps gap rows as NaN (`strict_ohlcv` rejects only partly-NaN rows). Indicators are computed in memory and are NaN where a window contains a gap. `FinStrat` skips non-finite names per date.

## Routing

The HTTP API resolves a market route before loading bars (`shunya.data.market_data.resolve_market_route`):

- **Backtests** with `market_data_provider` = `auto`, `timescale` or `best_effort` read stored bars only (`TimescaleAlpacaProvider`). `alpaca` reads Alpaca REST directly and needs API keys.
- **`/instruments/{symbol}/ohlcv`** is read-only: stored bars first, then a live Alpaca fetch if coverage does not validate. Nothing is written back. Responses carry `read_path` (`timescale` | `live_fetch`) and `upstream_source_id` (`alpaca_sip`, `alpaca_iex`, `alpaca_delayed_sip`).

`SHUNYA_TLS_VERIFY=0` disables certificate verification for Alpaca clients behind corporate TLS inspection. See [Configuration](../reference/configuration.md).
