# Market data routing semantics

This document complements Timescale storage docs (`docs/data_timescale.md`).

## Read path vs upstream

- **read_path** (`timescale` | `live_fetch`): how the API materialized the response.
- **upstream_source_id** (`alpaca_sip`, `alpaca_iex`, `alpaca_delayed_sip`): what Alpaca feed semantics the OHLCV bytes carry. Stored daily bars live in `alpaca_bars_daily` keyed by `feed` (`sip` | `iex`); `upstream_to_feed` maps upstream ids to feeds (`alpaca_delayed_sip` → `sip`).

## HTTP read path

- **`/instruments/{sym}/ohlcv`** is read-only: for daily bars it tries stored `alpaca_bars_daily` (adjusted at read time by **`TimescaleAlpacaProvider`**), then a live Alpaca fetch if coverage does not validate. Nothing is written back; ingest is the CLI's job (`shunya-timescale ingest-bars` / `update-daily`).
- **Default**: stop after the first upstream that returns a **non-empty** validated window (no automatic gap-fill across feeds).

## Stored feed

- **`stored_bar_feed()`** (`shunya.data.market_data.constants`, env **`SHUNYA_STORED_BAR_FEED`**, default `sip`) is the `alpaca_bars_daily.feed` that backtests, dashboards and universe analytics read. **`STORED_OHLCV_DEFAULT_UPSTREAM_ID`** (`alpaca_sip`) remains the routing upstream id for stored bars in **`resolve_market_route`**.

## FinTs bridge (v1)

- **`shunya.data.market_data.fints_bridge.resolve_market_data_provider`** calls **`resolve_market_route`** on a **`MarketDataRouteContext`** built from **`FinTsRequest`** before constructing **`TimescaleAlpacaProvider`** or **`AlpacaHistoricalMarketDataProvider`**.

## TLS

- **`SHUNYA_TLS_VERIFY`** controls certificate verification for Alpaca clients built via **`shunya.integration.alpaca_settings`** (REST and trading WebSocket). Unset / truthy = verify; `0` / `false` / `no` / `off` disables verification for corporate TLS inspection.
