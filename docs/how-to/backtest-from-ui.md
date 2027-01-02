# Backtest from the web UI

Assumes [Local development](local-dev.md) works (API on :8000, UI running, database migrated) and the database has daily bars for your universe ([Load market and reference data](load-market-data.md)).

## 1. Pick an algorithm

Open **Studio** (`/studio`) and choose one. Algorithms are files; to add or change one, see [Write algorithms](write-algorithms.md).

## 2. Check its settings

The page shows the file, its `CONFIG` and its `BACKTEST` settings. Universe, benchmark, costs and test period are set in the file, not in the browser. An index uses **today's** members, so long runs have survivorship bias; [scenarios](#5-test-it-on-scenarios) do not.

What the server does with the request (`POST /alphas/{id}/backtest`):

- **Window:** daily bars from 2016-01-01 to the last session whose bars are due (four hours after its close).
- **Tune vs test:** without `include_test_period` (default), stored metrics and series stop before **2025-01-01**, so everything after stays out-of-sample.
- **Data source:** index and universe runs read stored bars only (`market_data_provider=timescale`) and fail up front if a member has no bars in the window, unless `skip_missing` is on.
- **Benchmark:** without `benchmark`, the result compares against the cap-weighted total return of the run's own members (previous-session weights from point-in-time SEC shares × close). An explicit ticker such as `SPY` needs its own bars in the database.
- **Fundamentals:** an alpha that references `fun.*` gets SEC fundamentals attached automatically.

## 3. Run and follow progress

Submit with **Run backtest** (⌘/Ctrl+Enter). The job is queued in Postgres and picked up by the worker loop inside the API process.

- **Backtests** (`/backtests`) lists jobs and their status (`queued`, `running`, `succeeded`, `failed`).
- The detail page (`/backtests/:jobId`) polls `GET /backtests/{job_id}` and loads `GET /backtests/{job_id}/result` on success. The Studio page also shows the job's execution log (`GET /backtests/{job_id}/logs`).

## 4. Read the results

A metrics strip, a performance chart indexed to 100 against the benchmark, and tearsheets: monthly returns heatmap, turnover, sector exposure, return distribution, rolling Sharpe, target weights, returns by calendar year and the return at higher trading costs.

![Backtest detail: KPIs and performance](../backtest-1.png)

![Backtest detail: tearsheets](../backtest-2.png)

In Studio, **AI review** can summarize the numbers when Ollama is configured. What the metrics mean: [Alpha evaluation](../concepts/alpha-evaluation.md).

## 5. Test it on scenarios

**Scenarios** (`/scenarios`) runs the alpha on 12 market events with a point-in-time universe ([how it works](../concepts/strategy-and-backtest.md#scenario-suites)). Judge an alpha there before a single long run: look for a positive excess return in most events, a similar result with changed parameters, and an edge that survives doubled costs.

## Troubleshooting

| Symptom | Check |
|---------|-------|
| Job stays `queued` | the API process is running with the same `DATABASE_URL` as the UI's API; check its logs |
| "No daily bars in range" | ingest the missing tickers (`ingest-bars --symbols ...`), or set `skip_missing` in the file |
| Index list empty | run `shunya-timescale sync-index-memberships` |
| Benchmark shows an error | for the member benchmark, members need SEC shares (`ingest-companyfacts`); for a ticker, ingest its bars |

## Limits on stored results

Metrics, the equity curve and the benchmark always cover the whole run. To keep results small, four detail histories keep only their latest rows: target weights, group exposure and exposure (500 rebalances each) and trade events (2,000). On a long run, those charts and tables therefore start later than the equity curve. The limits (`max_target_history_points`, `max_group_exposure_history_points`, `max_exposure_history_points`, `max_trade_events`) are on the Settings page and apply to new runs.

## See also

- [Strategy and backtest](../concepts/strategy-and-backtest.md)
- [HTTP API](../reference/http-api.md)
