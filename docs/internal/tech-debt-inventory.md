# Tech debt inventory

Living list of known gaps. Prefer fixing the shared path once over patching call sites.

Algorithm layer (`AlphaContext`, `FinStrat`, `FinBT`) issues are in [algorithm-design-review.md](algorithm-design-review.md).

## Market data routing

Vendor sprawl (yfinance / Kite / Tiingo / Alpha Vantage) was removed in #7. Remaining debt is Alpaca feed/provenance alignment. The instrument OHLCV writeback was removed in #19 (read-only HTTP path).

| Location | Marker | Notes |
|----------|--------|------|
| [shunya/data/market_router.py](../../shunya/data/market_router.py) | TODO | Hub: migrate remaining ad-hoc callers here |
| [shunya/data/market_data/resolve.py](../../shunya/data/market_data/resolve.py) | TODO | Pure policy entry point for scripts/worker/SQL consumers |
| [api/db_dashboard.py](../../api/db_dashboard.py) | FIXME | Dashboard sector/industry queries may still assume a single `source` |

## Fundamentals

SEC companyfacts (`sec_facts`, `ingest-companyfacts`) is the only fundamentals path; the legacy wide/EAV fundamental tables were dropped in #19 (`020_drop_legacy.sql`).

## Realtime / streaming

Removed. Shunya is daily-only: no WebSocket streaming, OMS/EMS slicing or intraday `BarSpec` (CLAUDE.md agenda #3).
