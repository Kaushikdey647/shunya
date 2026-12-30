# Backtest from the web UI

Assumes [Local development](local-dev.md) works (API on :8000, UI running, database migrated) and the database has daily bars for your universe ([Load market and reference data](load-market-data.md)).

## 1. Pick an alpha

Open **Studio** (`/studio`) and an alpha workspace (`/studio/:alphaId`), or create one ([Write alphas in Alpha Studio](write-alphas-in-studio.md)). You can also start from **Backtests → New** (`/backtests/new`) and choose the alpha there.

## 2. Configure the run

The backtest panel (same form in the workspace and on `/backtests/new`):

| Setting | Meaning |
|---------|---------|
| **Index universe** | members from `symbol_index_membership` (needs `sync-index-memberships`). Only indexes with members are offered. Memberships are **current** constituents, not point-in-time |
| **Saved universe** | members of a universe from **Universes** (`/universe`) |
| **Benchmark ticker** | saved-universe runs only, optional. Empty = cap-weighted benchmark of the members |
| **Skip members with no OHLCV** | drop members without bars in the window instead of failing the job. Members never downloaded still prompt for a download first |
| **Include test period** | show results through the test slice (see below) |
| **Finstrat override** | optional JSON merged over the alpha's stored `finstrat_config` |
| **finbt.*** | `cash`, `costs.commission`, `costs.slippage_frac`, `constraints.sector_group_column`, `validate_finite_targets` (nested `costs` / `constraints` objects mirror `CostModel` / `ConstraintsConfig`) |

What the server does with the request (`POST /backtests`):

- **Fixed window:** daily bars over `[2020-01-01, 2026-01-01)`; any client dates or bar spec are overwritten.
- **Tune vs test:** with *Include test period* off (default), stored metrics and series stop before **2025-01-01**, so the last year stays out-of-sample.
- **Data source:** index and universe runs read stored bars only (`market_data_provider=timescale`) and fail up front if a member has no bars in the window, unless the skip option is on.
- **Benchmark:** without `benchmark_ticker`, the result compares against the cap-weighted total return of the run's own members (previous-session weights from point-in-time SEC shares × close). An explicit ticker such as `SPY` needs its own bars in the database. Index runs always use the member benchmark in the UI.
- **Fundamentals:** an alpha that references `fun.*` gets SEC fundamentals attached automatically.

## 3. Run and follow progress

Submit with **Run backtest** (⌘/Ctrl+Enter in the workspace). The job is queued in Postgres and picked up by the worker loop inside the API process.

- **Backtests** (`/backtests`) lists jobs and their status (`queued`, `running`, `succeeded`, `failed`).
- The detail page (`/backtests/:jobId`) polls `GET /backtests/{job_id}` and loads `GET /backtests/{job_id}/result` on success. The Studio workspace also shows the job's execution log (`GET /backtests/{job_id}/logs`).

## 4. Read the results

A metrics strip, a performance chart indexed to 100 against the benchmark, and tearsheets: monthly returns heatmap, turnover, sector exposure, return distribution, rolling Sharpe, target weights.

![Backtest detail: KPIs and performance](../backtest-1.png)

![Backtest detail: tearsheets](../backtest-2.png)

In Studio, **AI review** can summarize the numbers when Ollama is configured. What the metrics mean: [Alpha evaluation](../concepts/alpha-evaluation.md).

## Troubleshooting

| Symptom | Check |
|---------|-------|
| Job stays `queued` | the API process is running with the same `DATABASE_URL` as the UI's API; check its logs |
| "No daily bars in range" | ingest the missing tickers (`ingest-bars --symbols ...`), or enable the skip option |
| Index list empty | run `shunya-timescale sync-index-memberships` |
| Benchmark shows an error | for the member benchmark, members need SEC shares (`ingest-companyfacts`); for a ticker, ingest its bars |

## See also

- [Strategy and backtest](../concepts/strategy-and-backtest.md)
- [HTTP API](../reference/http-api.md)
