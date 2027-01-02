# HTTP API

The `api` package is a [FastAPI](https://fastapi.tiangolo.com/) service shipped in the `shunya-py` wheel. Install the server extras with `pip install "shunya-py[api,timescale]"` (or `uv sync --extra api --extra timescale --extra ml` from a clone).

There are two ASGI apps:

| App | Command | Purpose |
|-----|---------|---------|
| `api.main:app` | `uv run uvicorn api.main:app --reload` | Research API used by the web UI: alphas, backtests, universes, data, market, instruments, live bridge, settings. |
| `api.live_main:app` | `uv run uvicorn api.live_main:app` | Hosted daily live runner control plane (`/live/*` only, token-protected). |

Request and response schemas are in the running server's OpenAPI: `/docs` (Swagger UI), `/redoc`, `/openapi.json`. This page lists the routes and the behaviour a schema does not show. Environment variables are in [Configuration](configuration.md).

## Health

| Route | Behaviour |
|-------|-----------|
| `GET /healthz` | Liveness, always `{"status": "ok"}`. Use for load balancers and Railway probes. |
| `GET /health` | Readiness: settings, Postgres `SELECT 1`, and Alpaca `get_account()` when `SHUNYA_API_ALPACA_ENABLED=true` (`skipped` otherwise). Alpaca failure → `degraded`; database or settings failure → `error`. |

## Alphas: `/alphas`

| Route | Purpose |
|-------|---------|
| `GET /alphas` | Scan the algorithms folder: every file with `alpha`, its settings, and `error` when it cannot run. |
| `GET /alphas/{alpha_id}` | One algorithm as its file is now; the last stored version when the file is gone. |
| `POST /alphas/{alpha_id}/backtest` | Queue the backtest described in the file. 422 when the file is broken, gone or has no `BACKTEST`. |
| `POST /alphas/assist-backtest-review` | Ollama review of a finished backtest. |

## Backtests: `/backtests`

| Route | Purpose |
|-------|---------|
| `POST /backtests` | Queue a job (`201`). |
| `GET /backtests` | List jobs (optional status filter). |
| `GET /backtests/{job_id}` | Status, error fields, `result_summary`. |
| `GET /backtests/{job_id}/logs` | Captured execution log lines. |
| `GET /backtests/{job_id}/result` | Full serialized result after `succeeded`; other statuses return `BACKTEST_RESULT_NOT_READY`. |
| `DELETE /backtests/{job_id}` | Delete one job. |
| `POST /backtests/delete-batch` | Delete several jobs. |

Behaviour of `POST /backtests`:

- **Window:** the simulation window is fixed to `[2020-01-01, 2026-01-01)` on daily bars; client `start_date` and `end_date` are overwritten. `fin_ts` must still have `start_date <= end_date` (else 422). `fin_ts.bar_spec` is no longer accepted; old stored payloads that carry it still validate (the key is ignored). `include_test_period_in_results=false` (default) drops the test slice from `2025-01-01` onward from stored metrics and series.
- **Coverage:** before resolution, the members (index, universe or `ticker_list`) plus `benchmark_ticker` are checked against what has been ingested for the window (`bar_ingest_windows`). Gaps return `409 DATA_INCOMPLETE`, and the UI offers to download them (see [Downloads](#downloads-downloads)).
- **Universe:** exactly one of `index_code` (members from `symbol_index_membership`), `universe_id` (members from `api_universe_members`), or an explicit `fin_ts.ticker_list`. Index and universe jobs force the Timescale provider and check that every member has daily bars in the window; `omit_index_members_missing_ohlcv` / `omit_universe_members_missing_ohlcv` drop members that have no bars after a download was attempted, instead of failing. Members are never filtered by current tradability.
- **Benchmark:** with `benchmark_ticker` (e.g. `SPY`) the result's `benchmark` block uses that ticker's bars (`kind: "ticker"`). Without it, the benchmark is the **cap-weighted total return of the job's own members** (`kind: "cap_weighted_universe"`): previous-session weights from point-in-time SEC `Shares_Outstanding` × close, adjusted-close returns. The block carries `label`, `correlation`, `n_overlap`, `benchmark_total_return_pct`, `benchmark_equity_curve`, and for the synthetic benchmark a `coverage` object; on failure it carries `error`.
- **Execution:** the default worker is an asyncio task inside the uvicorn process. It claims queued rows with `FOR UPDATE SKIP LOCKED`, runs `FinBTBacktestEngine` (which calls `FinBT`), and stores `result_summary` and `result_payload`. A second uvicorn worker process does not share in-process state.

## Models: `/models`

| Route | What it does |
| --- | --- |
| `GET /models/catalog` | Features, networks, losses and default settings. |
| `POST /models/experiments` | Queue one training job per network and loss. 409 `EXPERIMENT_NAME_TAKEN` for a used name. |
| `GET /models/experiments`, `GET /models/experiments/{id}` | Experiments with their models and metrics. The full report is in `training` of `GET /backtests/{id}/result`. |
| `DELETE /models/experiments/{id}` | Delete an experiment, its models and results. |

## Scenario suites: `/scenario-suites`

| Endpoint | Purpose |
|----------|---------|
| `POST /scenario-suites/check` | Which scenarios the alpha can run on with the stored data; queues nothing. |
| `POST /scenario-suites` | Queue one backtest per feasible scenario (`alpha_id`, `tier` = `top100`/`top200`/`top500`/`top1000`, `warmup_days`, `finbt`, `include_test_period`). |
| `GET /scenario-suites`, `GET /scenario-suites/{id}` | Suites with per-scenario results and a summary. |
| `DELETE /scenario-suites/{id}` | Delete a suite and its jobs. |

## Universes: `/universes`

| Route | Purpose |
|-------|---------|
| `POST /universes`, `GET /universes` | Create, list. |
| `GET /universes/{id}`, `PATCH /universes/{id}`, `DELETE /universes/{id}` | Read, rename/describe, delete. |
| `GET /universes/{id}/tickers` | Flat list of tradable member tickers. |
| `GET /universes/{id}/members` | Members with metadata. |
| `POST`, `PUT`, `DELETE /universes/{id}/members` | Add, replace, remove members. |
| `GET /universes/{id}/summary` | Sector/industry breakdown (SEC SIC via `symbol_reference`), `median_market_cap` and `market_cap_coverage_count` (SEC shares outstanding × latest close). |
| `GET /universes/{id}/return-analytics` | Correlations, cross-sectional volatility, PCA and cap-weight concentration from adjusted daily closes. |

`return-analytics` query parameters:

| Parameter | Default | Notes |
|-----------|---------|-------|
| `period` | `1y` | `1d`, `5d`, `1mo`, `3mo`, `6mo`, `1y`, `2y`, `5y`, `10y`, `ytd`, `max`. |
| `feed` | `SHUNYA_STORED_BAR_FEED` | `sip` or `iex`. |
| `max_members` | `500` | 2–5000. |
| `n_pca_components` | `5` | 1–15. |

The response's `alignment` string records the window, counts and thresholds used for sparse panels. Concentration falls back to equal weight when market caps are missing.

## Indices: `/indices`

`GET /indices` lists every `equity_indexes` row with its member count (US indexes only: DOWJONES, NASDAQ100, SP100, SP500, SP600). Memberships come from `shunya-timescale sync-index-memberships` (PyTickerSymbols, **current** constituents — not point-in-time).

## Data: `/data`

| Route | Purpose |
|-------|---------|
| `POST /data` | Panel diagnostics for a `FinTs` request (NaNs, volatility, Sharpe, Sortino). `409 DATA_INCOMPLETE` if stored bars do not cover the window. |
| `GET /data/dashboard` | Database-wide coverage heatmap and risk metrics from `alpaca_bars_daily`. |
| `GET /data/coverage?tickers=A,B&start=&end=` | `{complete, missing}`: per ticker, the inclusive date ranges ingest has not attempted yet. |

`/data/dashboard` query parameters: `feed` (`sip`/`iex`, default `SHUNYA_STORED_BAR_FEED`), `bucket` (`auto`, `day`, `week`, `month`; `auto` keeps columns within `max_buckets`), `max_buckets` (8–500, default 200). The reference window is the feed's global first-to-last session; completeness is the fraction of buckets with at least one bar; return, volatility, Sharpe and Sortino use adjusted closes. `SHUNYA_DASHBOARD_MAX_TICKERS` caps the symbol count.

## Instruments: `/instruments`

| Route | Purpose |
|-------|---------|
| `GET /instruments/search?q=` | Search the `symbols` table (SEC tickers + Alpaca assets) by ticker or name. |
| `GET /instruments/{symbol}/news` | Ticker news from the Alpaca News API. |
| `GET /instruments/{symbol}/ohlcv` | Bars with `provenance`. |

`/ohlcv` reads stored `alpaca_bars_daily` only and never calls Alpaca. Parameters: `interval` (`1d` default, or `1wk` / `1mo`, which are aggregated from daily bars) and `period` (default `1y`; `max` starts at 2016, the start of SIP history). If the period is not fully ingested, it returns `409 DATA_INCOMPLETE` instead of partial bars. `provenance` reports `read_path: "timescale"` and `upstream_source_id` (`alpaca_sip` or `alpaca_iex`).

## Downloads: `/downloads`

Downloads run the same ingest as `shunya-timescale ingest-bars --symbols …`: calendar, raw daily bars, then corporate actions for those tickers. They are started from the UI.

| Route | Purpose |
|-------|---------|
| `POST /downloads` | `{tickers, start, end}` (inclusive dates). Queues a job (`201`); `dataset: "preclose"` loads the bars of `close`-mode alphas. If a queued or running job already covers the request, that job is returned instead. |
| `GET /downloads` | Recent jobs, newest first (`limit`, default 50). |
| `GET /downloads/{job_id}` | One job; unknown ids return `404 INGEST_JOB_NOT_FOUND`. |

Each job carries `status` (`queued`, `running`, `succeeded`, `failed`), `phase` (`queued`, `calendar`, `bars`, `corporate_actions`, `done`), `done_symbols` / `total_symbols`, `bars_written` and `error_message`. A second in-process worker runs one job at a time, separately from backtests. Jobs still running when the API restarts are marked failed. Cancelling is not supported.

Coverage is tracked by what ingest **attempted**: every ingested window is recorded in `bar_ingest_windows` for each requested symbol, including symbols that returned no bars. A delisted or not-yet-listed symbol is therefore not offered for download again. Only closed sessions count, from 2016 onward.

## Market: `/market`

| Route | Purpose |
|-------|---------|
| `POST /market/snapshot` | Batched daily bars for a symbol list (last price, 1-day change, sparkline) from Alpaca. |
| `GET /market/movers?kind=gainers|losers|active` | Alpaca screener. |
| `GET /market/headlines` | Alpaca News headlines. |

These need Alpaca keys; provider failures return `502`.

## Settings: `/settings`

| Route | Purpose |
|-------|---------|
| `GET /settings/app` | Non-secret environment flags, effective runtime tunables (environment merged with the `api_runtime_config` overlay) and per-field `sources`. |
| `PATCH /settings/app` | Write tunables into the overlay. Requires `X-Shunya-Admin-Token` when `SHUNYA_API_ADMIN_TOKEN` is set. |
| `GET /settings/market-clock` | US and India listing-time lines and `us_listed_rth_open`. |

## Live runner

### Hosted runner (`api.live_main:app`)

Every route needs header `X-Shunya-Live-Token` equal to `SHUNYA_LIVE_TOKEN` (`503` when the server has none, `401` on mismatch).

| Route | Purpose |
|-------|---------|
| `GET /live/status` | Kill state, heartbeat, Alpaca clock/account/positions/orders, books, ledger drift. |
| `POST /live/kill`, `POST /live/resume` | Engage (`halt`, `cancel`, `flatten`) or clear the kill switch. |
| `GET /live/audit` | Audit log. |
| `GET`, `POST /live/strategy-versions` | List, create frozen strategy versions. |
| `GET`, `POST /live/books`; `PATCH /live/books/{book_id}` | Books. |
| `POST /live/books/{book_id}/sleeves`; `PATCH /live/books/{book_id}/sleeves/{sleeve_id}` | Sleeves. |
| `GET /live/runs`, `GET /live/runs/{run_id}` | Run history and detail. |
| `GET /live/trades` | Trade log: every fill from Alpaca with its order and slippage, plus orders whose recorded quantity differs. |

### Local bridge (`api.main:app`)

The research API proxies to the hosted runner at `SHUNYA_LIVE_URL` with `SHUNYA_LIVE_TOKEN`. Every route needs `X-Shunya-Admin-Token` equal to `SHUNYA_API_ADMIN_TOKEN` (`503` when unset).

| Route | Purpose |
|-------|---------|
| `GET /live/status` | Hosted status; when the runner is unreachable and `SHUNYA_API_ALPACA_ENABLED=true`, a read-only Alpaca view (account, positions, open orders, clock). |
| `POST /live/kill`, `POST /live/resume` | Forwarded; with `SHUNYA_API_ALPACA_ENABLED`, kill falls back to cancelling/flattening at Alpaca directly with local keys when the runner is unreachable. |
| `POST /live/deploy` | Validate an alpha for live use, freeze its source, FinStrat config, optional FinBT `constraints` and tradable tickers as a strategy version, optionally attach it as a sleeve. |
| `GET`, `POST /live/books`; `PATCH /live/books/{book_id}`; `PATCH /live/books/{book_id}/sleeves/{sleeve_id}` | Books and sleeves. |
| `GET /live/strategy-versions`, `GET /live/runs`, `GET /live/runs/{run_id}`, `GET /live/trades`, `GET /live/audit` | Read-through. |

## Errors

Domain errors return `{"detail": {"code": ..., "message": ..., "fields": ...}}` with an `ErrorCode` string. `DATA_INCOMPLETE` (409) `fields` are `{tickers, start, end, missing}`: `tickers`, `start` and `end` form the `POST /downloads` body that fills every gap, and `missing` maps each ticker to its uncovered `[start, end]` ranges. See [HTTP settings and errors](python/http-settings-errors.md).

## Source layout

| Path | Role |
|------|------|
| `api/main.py` | `create_app()`, CORS, routers, health, lifespan (backtest worker task). |
| `api/live_main.py` | Hosted live-runner app. |
| `api/routers/` | Route modules. |
| `api/services/` | Market, instrument and universe analytics logic. |
| `api/repositories/` | Postgres access (job queue, alphas, universes, runtime config). |
| `api/schemas/` | Pydantic request/response models. |
| `api/worker.py`, `api/worker_job.py`, `api/runner.py` | Backtest job loop and execution. |

Related: [Backtest from the web UI](../how-to/backtest-from-ui.md), [Daily live trading](../concepts/live-trading.md), [Deploy the daily live runner](../how-to/deploy-live-runner.md).
