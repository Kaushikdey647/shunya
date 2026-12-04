# HTTP API package (`api/`)

The **`api`** package is a **[FastAPI](https://fastapi.tiangolo.com/)** service: alphas, async backtest jobs, instruments, market dashboards, data coverage, optional **trade desk** routes (Alpaca), optional **Ollama**-backed alpha assist, and runtime settings.

It is **shipped inside the `shunya-py` wheel** alongside **`shunya`**. Runtime dependencies for the server (FastAPI, uvicorn, …) are **not** installed by `pip install shunya-py` alone — use **`pip install "shunya-py[api,timescale]"`** (or **`uv sync --extra api --extra timescale`** from a clone). See [Install](../install.md) and **[`api/README.md`](https://github.com/Kaushikdey647/shunya/blob/main/api/README.md)** for bootstrap, migrations, and the full environment table.

**Generated code reference** (docstrings in **`api.main`**): [HTTP API — `api.main`](api-library.md). Lifecycle and socket semantics: [HTTP behavior beyond OpenAPI](http-beyond-openapi.md). System diagram: [System overview](../documentation/system-overview.md).

## Interactive OpenAPI

When the server is running (for example `uv run uvicorn api.main:app --reload`):

- **`/docs`** — Swagger UI (try-it-out)
- **`/redoc`** — ReDoc
- **`/openapi.json`** — machine-readable OpenAPI 3 schema

There is no checked-in static OpenAPI export; generate clients from a running instance or saved `openapi.json`.

```bash
curl -sS "http://127.0.0.1:8000/openapi.json" -o openapi.json
```

Use that file with **[openapi-generator](https://openapi-generator.tech/)**, **[openapi-typescript](https://github.com/drwpow/openapi-typescript)**, or any OpenAPI-aware client generator.

## Architecture

- **HTTP process** — FastAPI app (`api.main:app`).
- **Background worker** — by default **not** a separate OS process: an **asyncio** task started from the app lifespan polls the Postgres job queue for backtests, using the same **`DATABASE_URL`** as the HTTP handlers. A dedicated worker process is optional for deployment isolation.
Hosted diagrams: [system overview](../documentation/system-overview.md), and [asynchronous backtest sequence](../documentation/backtest-sequence.md). [`api/README.md`](https://github.com/Kaushikdey647/shunya/blob/main/api/README.md) still has the longer environment table and table ER notes.

Typical backtest flow:

1. Client **`POST /backtests`** → API inserts a queued job in Postgres.
2. The in-process worker claims the job (`FOR UPDATE SKIP LOCKED`).
3. The worker runs **`BacktraderBacktestEngine`**, which calls **`FinBT`**, then writes `result_summary` and `result_payload`.
4. **`GET /backtests/{job_id}`** returns status and `result_summary`. **`GET /backtests/{job_id}/result`** returns the full JSON payload after `succeeded`.

## Health

- **`GET /healthz`** — fast liveness (**`{"status":"ok"}`**); safe for load balancers and Railway-style probes.
- **`GET /health`** — aggregate readiness: backend settings, Postgres **`SELECT 1`**, and **Alpaca** when **`SHUNYA_API_ALPACA_ENABLED`** is set (lightweight **`get_account()`**). The **`alpaca`** field is **`skipped`** when the trade desk is disabled. Alpaca failures set overall status to **`degraded`**; backend or database errors set **`error`**. No Yahoo/`yfinance` probe (#8).

## Route groups (outline)

| Prefix | Purpose |
|--------|---------|
| **`/alphas`** | CRUD on alpha definitions: optional inline **`source_code`** (executed in worker) or module **`import_ref`** (allow-listed). Stored **`finstrat_config`**. |
| **`/indices`** | Equity indexes from Timescale for benchmark / membership flows. |
| **`/universes`** | CRUD saved equity universes, membership, flat ticker list, sector/industry + median market cap summary, **`GET /universes/{id}/return-analytics`**. |
| **`/backtests`** | Enqueue async jobs, list/get status and `result_summary`, fetch the full payload at **`GET /backtests/{job_id}/result`** when `succeeded`. |
| **`POST /data`** | Panel diagnostics from `finTs` (NaNs, vol, Sharpe, Sortino, …). |
| **`GET /data/dashboard`** | Database-wide coverage metrics (per-ticker completeness, bucket flags, histograms), classification counts, and risk metrics for the UI data summary: each ticker includes **`return_pct`**, **`log_return_pct`** (`100 * ln(c_last / c_first)` when valid), annualized vol, Sharpe, and Sortino from adjusted closes. Daily bars from **`alpaca_bars_daily`**; optional **`feed`** (`sip`/`iex`), **`bucket`**, **`max_buckets`**. |
| **`/instruments/...`** | Search, news, OHLCV (optional **`route`** query; response includes **`provenance`**). Read-only: stored `alpaca_bars_daily` when coverage is complete; otherwise live Alpaca. No writeback. Daily-only research/execution — no L1 streaming (#16). |
| **`/market/...`** | **`POST /market/snapshot`**, **`GET /market/movers`**, **`GET /market/headlines`**, … |
| **`/live/...`** | Local bridge to the hosted daily live runner (requires trade-desk token). |
| **`GET /settings/app`** | Effective runtime tunables (env merged with optional DB overlay). |
| **`GET /settings/market-clock`** | Server-side market clock snapshot: formatted **US** and **India** listing-time lines and **`us_listed_rth_open`**. |
| **`PATCH /settings/app`** | Merge non-secret tunables into overlay (requires DB + migration; auth when trade-desk token is set). |

Semantics that affect every client (fixed backtest window, **index** vs **saved-universe** jobs, `include_test_period_in_results`): authoritative list in **[`api/README.md`](https://github.com/Kaushikdey647/shunya/blob/main/api/README.md)**.

## Universe return analytics

- **`GET /universes/{universe_id}/return-analytics`** — Builds an aligned **daily** adjusted close panel from **`alpaca_bars_daily`** for universe members (up to **`max_members`**, default **500**, max **5000**), then returns simple and log **return correlation** matrices, **cross-sectional volatility** of simple returns, **PCA** summaries (explained variance, component scores, loadings for scatter), and **cap-weight concentration** (HHI, CR5, CR10, top holdings) with equal-weight fallback when market caps (latest SEC shares outstanding × latest close) are missing.

**Query parameters**

| Parameter | Default | Notes |
|-----------|---------|--------|
| **`period`** | `1y` | Same allowlist as instrument OHLCV history: `1d`, `5d`, `1mo`, `3mo`, `6mo`, `1y`, `2y`, `5y`, `10y`, `ytd`, `max`. |
| **`feed`** | `SHUNYA_STORED_BAR_FEED` (`sip`) | Stored bar feed: `sip` or `iex`. |
| **`max_members`** | `500` | Integer **2–5000**; caps how many members enter the panel. |
| **`n_pca_components`** | `5` | Integer **1–15**; SVD truncation for PCA summaries. |

The JSON includes an **`alignment`** string (window, counts, thresholds) so clients can interpret sparse panels. The **Risk & structure** tab on the universe detail page uses this route; see [Studio → Risk & structure tab](../ui/studio.md#risk-structure-tab).

## Authentication and privileged headers

- **`PATCH /settings/app`** and **`/live/...`** (when **`SHUNYA_API_TRADE_DESK_TOKEN`** is set) require header **`X-Shunya-Trade-Desk-Token`** matching that secret exactly.
- **`GET /settings/app`** does not require the trade-desk token (read-only, no secrets in the payload design).

Alpaca routes require **`SHUNYA_API_ALPACA_ENABLED`** and broker keys at API startup.

## Environment variables (compact)

The API loads a repo-root **`.env`** (if present) and **pydantic-settings** with prefix **`SHUNYA_API_`**. Full table: **[`api/README.md` — Environment](https://github.com/Kaushikdey647/shunya/blob/main/api/README.md#environment)**.

| Variable | Role |
|----------|------|
| `DATABASE_URL` / `SHUNYA_DATABASE_URL` | Postgres for API tables + Timescale reads |
| `SHUNYA_CORS_ORIGINS` | Comma-separated browser origins when UI is cross-origin |
| `SHUNYA_API_ALPACA_ENABLED` | Enable Alpaca health probe / live-bridge kill fallback |
| `SHUNYA_API_TRADE_DESK_TOKEN` | Shared secret for settings patch and live bridge |
| `SHUNYA_API_OLLAMA_HOST` | Ollama base URL for alpha assist |
| `SHUNYA_API_OLLAMA_MODEL` | Default Ollama model id |
| `SHUNYA_DASHBOARD_MAX_TICKERS` | Optional cap for `/data/dashboard` |
| `SHUNYA_TLS_VERIFY` | **Unset** or truthy: verify TLS for Alpaca clients from `shunya.integration.alpaca_settings`. Falsy (`0` / `false` / `no` / `off`): disable verification (dev only). |


## Source layout (`api/`)

| Path | Role |
|------|------|
| **`api/main.py`** | `create_app()`, CORS, router includes, **`/health`** / **`/healthz`**, lifespan (backtest worker task). |
| **`api/routers/`** | HTTP route modules (`alphas`, `backtests`, `universes`, `instruments`, `data`, `market`, `live_bridge`, `app_settings`, `indices`, …). |
| **`api/services/`** | Business logic used by routers (Timescale queries, market snapshots, universe analytics, …). |
| **`api/repositories/`** | Postgres access patterns (jobs queue, universes CRUD, …). |
| **`api/schemas/`** | Pydantic request/response models shared with routers. |
| **`api/settings.py`** | **`SHUNYA_API_*`** pydantic-settings surface. |
| **`api/worker.py`** | Default async backtest job loop (in-process with uvicorn unless you split processes). |

## Related UI

The **[`ui/`](https://github.com/Kaushikdey647/shunya/tree/main/ui)** React app consumes these routes. See [Web application overview](../ui/overview.md) and [Configuration](../ui/configuration.md).

## Related

- [Reference overview](index.md)
- [Local development: API, worker, and UI](../how-to/local-dev-api-ui.md)
