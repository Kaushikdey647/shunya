# Market data routing and writeback semantics

This document complements Timescale storage docs (`docs/data_timescale.md`).

## Read path vs upstream

- **read_path** (`timescale` | `live_fetch`): how the API materialized the response.
- **upstream_source_id** (`alpaca_sip`, `alpaca_iex`, `alpaca_delayed_sip`): what Alpaca feed semantics the OHLCV bytes carry. The `ohlcv_bars.source` column stores this upstream id (not the word `timescale`).

## `best_effort` ingest / writeback

- **UNIQUE** `(symbol_id, ts, interval, source)` prevents one upstream from silently replacing another for the same bar key. To change primary vendor for a series, run an explicit migration or delete the old upstream slice first.
- **Default**: stop after the first upstream that returns a **non-empty** validated window for the HTTP path (no automatic gap-fill across feeds in v1).
- **Deferred writeback** uses the **same** `source` as the live fetch that produced the frame (`alpaca_sip`, …).

## `ohlcv_bars.metadata` (JSONB)

Migration `016_ohlcv_bars_metadata.sql` adds optional `metadata` for feed, tier, adjustment convention, and session flags without widening the primary key. Upserts pass `NULL` until callers populate JSON.

## Stored upstream id constant

- **`STORED_OHLCV_DEFAULT_UPSTREAM_ID`** (`shunya.data.market_data.constants`, value `alpaca_sip`) is the canonical **`ohlcv_bars.source`** for Alpaca-ingested bars. Bootstrap, **`TimescaleAlpacaProvider`**, **`resolve_market_route`**, and compose bootstrap probes reference this constant.

## FinTs bridge (v1)

- **`shunya.data.market_data.fints_bridge.resolve_market_data_provider`** calls **`resolve_market_route`** on a **`MarketDataRouteContext`** built from **`FinTsRequest`** before constructing **`TimescaleAlpacaProvider`** or **`AlpacaHistoricalMarketDataProvider`**. HTTP-only concerns such as manifest TTL and deferred writeback are **not** replicated in v1.

## TLS

- **`SHUNYA_TLS_VERIFY`** controls certificate verification for Alpaca clients built via **`shunya.integration.alpaca_settings`** (REST and trading WebSocket). Unset / truthy = verify; `0` / `false` / `no` / `off` disables verification for corporate TLS inspection.
