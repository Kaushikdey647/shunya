# Configuration (environment variables)

Every variable below is read by current code. The API loads a repo-root `.env`, and the command-line tools the nearest `.env` at or above the working directory, before reading the environment; process environment wins. [`.env.example`](https://github.com/Kaushikdey647/shunya/blob/main/.env.example) is a commented template.

## Database

| Variable | Default | Used by | Purpose |
|----------|---------|---------|---------|
| `DATABASE_URL` | — | CLI, API, live runner, library providers | Postgres/Timescale URL, e.g. `postgresql://postgres:postgres@localhost:5432/shunya`. |
| `SHUNYA_DATABASE_URL` | — | same | Fallback when `DATABASE_URL` is unset. Both are read only by `shunya.db.engine.database_url()`. |
| `RUN_MIGRATIONS` | `1` | Docker `api` entrypoint, `api.live_main` | `1` runs migrations at startup; `0` skips. |

## Alpaca

| Variable | Default | Used by | Purpose |
|----------|---------|---------|---------|
| `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY` | — | ingest CLI, live runner, API market/news/instrument routes | Alpaca credentials. |
| `SHUNYA_ALPACA_API_KEY_ID`, `SHUNYA_ALPACA_API_SECRET_KEY` | — | same | Used when the `APCA_*` names are unset. |
| `SHUNYA_ALPACA_PAPER` | `true` | all Alpaca clients | Paper trading endpoint. |
| `SHUNYA_ALPACA_BAR_FEED` | `sip` | `AlpacaHistoricalMarketDataProvider`, market routing | Feed for live bar fetches: `iex`, `sip`, `delayed_sip`. |
| `SHUNYA_ALPACA_BAR_ADJUSTMENT` | `all` | `AlpacaHistoricalMarketDataProvider` | `all`, `split`, `dividend`, `raw` for live fetches (Alpaca's own default is `raw`). |
| `SHUNYA_STORED_BAR_FEED` | `sip` | `TimescaleAlpacaProvider`, dashboard, universe analytics | Which `alpaca_bars_daily.feed` to read: `sip` or `iex`. |

The three bar variables above are parsed once per process into `shunya.data.market_data.settings.MarketDataSettings`; an unknown value raises `ValueError` naming the variable.
| `SHUNYA_TLS_VERIFY` | verify | Alpaca REST clients | `0`/`false`/`no`/`off` disables certificate verification (only behind corporate TLS inspection). |

## SEC

| Variable | Default | Used by | Purpose |
|----------|---------|---------|---------|
| `SHUNYA_SEC_USER_AGENT` | — (required) | `sync-reference`, `ingest-companyfacts` | SEC-required User-Agent, e.g. `"Shunya research you@example.com"`. |

## Research API (`SHUNYA_API_*`)

Pydantic settings in `api/settings.py`. Runtime tunables can also be overridden in the database via `PATCH /settings/app`.

| Variable | Default | Purpose |
|----------|---------|---------|
| `SHUNYA_API_ALPACA_ENABLED` | `false` | Alpaca probe in `GET /health`; direct-Alpaca fallback for the live bridge. |
| `SHUNYA_API_ADMIN_TOKEN` | — | Shared secret for `X-Shunya-Admin-Token` (`PATCH /settings/app`, `/live/*` bridge). The bridge is disabled when unset. |
| `SHUNYA_API_ALGORITHMS_DIR` | `algorithms` | Folder with the algorithm files ([Write algorithms](../how-to/write-algorithms.md)). Relative paths start at the repo root. |
| `SHUNYA_API_OLLAMA_HOST` | — | Ollama base URL for the AI review of backtests; off when unset. |
| `SHUNYA_API_OLLAMA_MODEL` | `llama3.2` | Ollama model id (tunable). |
| `SHUNYA_API_OLLAMA_TIMEOUT_SECONDS` | `120` | Ollama request timeout (tunable). |
| `SHUNYA_API_WORKER_POLL_INTERVAL_SECONDS` | `1.0` | Backtest worker poll interval (tunable). |
| `SHUNYA_API_BACKTEST_TIMEOUT_SECONDS` | `900` | A backtest running longer is killed and marked failed (tunable). |
| `SHUNYA_API_TRAINING_TIMEOUT_SECONDS` | `3600` | The same limit for a model of the Models page. |
| `SHUNYA_API_MAX_TARGET_HISTORY_POINTS` | `500` | Cap on serialized `target_history` rows (tunable). |
| `SHUNYA_API_MAX_GROUP_EXPOSURE_HISTORY_POINTS` | `500` | Cap on `group_exposure_history` rows (tunable). |
| `SHUNYA_API_MAX_EXPOSURE_HISTORY_POINTS` | `500` | Cap on `exposure_history` rows (tunable). |
| `SHUNYA_API_MAX_TRADE_EVENTS` | `2000` | Cap on `trade_events` (tunable). |
| `SHUNYA_API_HOST`, `SHUNYA_API_PORT` | `127.0.0.1`, `8000` | `python -m api` bind address. |
| `SHUNYA_CORS_ORIGINS` | — | Comma-separated browser origins when the UI is on another host (also read by `api.live_main`). |
| `SHUNYA_DASHBOARD_MAX_TICKERS` | — | Cap on symbols in `GET /data/dashboard`. |

## Live runner

| Variable | Default | Used by | Purpose |
|----------|---------|---------|---------|
| `SHUNYA_LIVE_TOKEN` | — | `api.live_main` (required), research API bridge | Shared secret for `X-Shunya-Live-Token`. |
| `SHUNYA_LIVE_URL` | — | research API bridge | Base URL of the hosted runner. |
| `SHUNYA_LIVE_HEARTBEAT_URL` | — | `shunya-live tick` | Optional dead-man's-switch ping after each tick. |
| `SHUNYA_LIVE_ALERT_URL` | — | `shunya-live tick`, `run` | Receives run errors, automatic halts and position drift as a `{\"text\": ...}` POST (Slack-compatible). |
| `SHUNYA_LIVE_ALLOW_REAL_MONEY` | — | `shunya-live`, `api.live_main` | Must be `1` to run with non-paper keys. |

## Docker Compose bootstrap

| Variable | Default | Purpose |
|----------|---------|---------|
| `SHUNYA_COMPOSE_AUTO_BOOTSTRAP` | `1` | `0` runs migrations only (no Alpaca ingest). |
| `SHUNYA_COMPOSE_BOOTSTRAP_MIN_SP100_BARS` | `50` | Probe threshold: SP100 members with `sip` bars needed to skip ingest. |
| `SHUNYA_COMPOSE_BOOTSTRAP_START`, `SHUNYA_COMPOSE_BOOTSTRAP_END` | `2016-01-01`, today | `ingest-bars` range. |
