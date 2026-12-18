# Reference

Lookup material. Generated Python pages use [mkdocstrings](https://mkdocstrings.github.io/) on the live docstrings; the HTTP schemas are in the running server's `/docs` and `/openapi.json`.

## Operating Shunya

| Page | What it covers |
|------|----------------|
| [CLI](cli.md) | Every `shunya-timescale` and `shunya-live` command and flag |
| [Configuration](configuration.md) | Environment variables the code reads |
| [Database schema](database.md) | Tables, view and function after all migrations |
| [HTTP API](http-api.md) | Routes, auth headers, backtest and benchmark behaviour |

## Python API

| Page | What it covers |
|------|----------------|
| [Package (`shunya`)](python/library.md) | `shunya.__all__` |
| [Algorithms and backtesting](python/algorithm.md) | `AlphaContext`, `FinStrat`, `FinBT`, operators, portfolio blending, risk vetting |
| [Data access](python/data.md) | `finTs`, providers, calendars, fundamentals |
| [Market data contracts](python/market-data.md) | Route types and `resolve_market_route` |
| [Shared contracts](python/contracts.md) | Schemas, `ErrorCode`, market clock |
| [Ports and adapters](python/ports-adapters.md) | `BacktestEngine` port and `FinBTBacktestEngine` adapter |
| [Live runner](python/live.md) | `shunya.live`: broker, store, runner, control, signals |
| [HTTP app](python/http-app.md) | `api.main` app factory and lifespan |
| [HTTP settings and errors](python/http-settings-errors.md) | `SHUNYA_API_*` settings and error re-exports |
| [HTTP models](python/http-models.md) | Models re-exported by `api.schemas` |

## Other

- [UI keyboard shortcuts](ui-keyboard-shortcuts.md)
- [UI design tokens](ui-design-tokens.md)
- [ADR 001: layering](adr-001-architecture-layers.md)
- [Glossary](glossary.md)
