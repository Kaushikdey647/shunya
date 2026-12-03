# Tech debt inventory

Living list of known gaps. Prefer fixing the shared path once over patching call sites.

## Market data routing

Vendor sprawl (yfinance / Kite / Tiingo / Alpha Vantage) was removed in #7. Remaining debt is Alpaca feed/provenance alignment and Timescale writeback.

| Location | Marker | Notes |
|----------|--------|------|
| [shunya/data/market_router.py](../../shunya/data/market_router.py) | TODO | Hub: migrate remaining ad-hoc callers here |
| [shunya/data/market_data/resolve.py](../../shunya/data/market_data/resolve.py) | TODO | Pure policy entry point for scripts/worker/SQL consumers |
| [api/db_dashboard.py](../../api/db_dashboard.py) | FIXME | Dashboard sector/industry queries may still assume a single `source` |
| Instrument document cache table | note | Historical table name retained in migrations; Python builds the identifier without a forbidden literal |

## Fundamentals

SEC companyfacts is the statement path (`ingest-companyfacts`). Wide relational fundamental tables remain for legacy rows until a dedicated cleanup issue.

## Realtime / streaming

Intraday WebSocket and OMS/EMS paths are tracked under the Alpaca-only agenda (separate from #7).
