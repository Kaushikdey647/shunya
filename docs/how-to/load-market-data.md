# Load market and reference data

Fill Timescale with the reference data, daily bars and SEC fundamentals that backtests and the live runner read. Backtests never call external APIs; everything they use is loaded here first.

## Prerequisites

- Postgres with the Timescale extension (`docker compose up -d timescaledb` from the repo root works).
- `uv sync --extra timescale` (add `--extra api` if you also run the API), or `pip install "shunya-py[timescale]"`.
- Environment (in `.env` or exported):

| Variable | Used by |
|----------|---------|
| `DATABASE_URL` (or `SHUNYA_DATABASE_URL`) | every command; `--database-url URL` anywhere on the command line overrides it for one run |
| `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY` | `sync-reference` (tradability), `ingest-bars`, `ingest-corporate-actions`, `update-daily`. Paper keys work: market data always goes to Alpaca's data endpoints |
| `SHUNYA_SEC_USER_AGENT` | `sync-reference`, `ingest-companyfacts` (SEC requires a contact, e.g. `"Shunya research you@example.com"`) |
| `SHUNYA_TLS_VERIFY=0` | only behind corporate TLS inspection that breaks Alpaca certificates |

## Order of operations

```bash
export DATABASE_URL=postgresql://postgres:postgres@localhost:5432/shunya

uv run shunya-timescale migrate                 # 1. schema
uv run shunya-timescale sync-reference          # 2. symbol master: SEC tickers + SIC, Alpaca flags
uv run shunya-timescale sync-index-memberships  # 3. index constituents (for index backtests)
uv run shunya-timescale ingest-bars --scope tradable --start 2016-01-01 --end 2026-01-01   # 4. daily bars
uv run shunya-timescale ingest-companyfacts --download-zip --tradable-only                 # 5. fun.* (optional)
```

Then keep it current with `update-daily` (below).

### 1. Migrate

`shunya-timescale migrate` upgrades the schema to the latest Alembic revision (a no-op when already current). Docker Compose runs it automatically (`bootstrap` and `api` with `RUN_MIGRATIONS=1`).

### 2. Symbol master: `sync-reference`

Loads SEC `company_tickers.json` (ticker ↔ CIK) and Alpaca `/v2/assets` (active and inactive), sets `symbols.is_alpaca_tradable`, then fetches SEC submissions for CIKs missing classification (`sic_codes`, `sec_companies`).

| Flag | Effect |
|------|--------|
| `--refresh` | re-fetch submissions for every CIK, not only missing ones |
| `--limit N` | at most N submissions this run (SEC is throttled to ≤10 req/s; the first full run is slow) |
| `--skip-submissions` | tickers and flags only |
| `--skip-alpaca` | leave `is_alpaca_tradable` untouched (no Alpaca keys needed) |

Re-run it to pick up new listings. `has_alpaca_data` is set later from what bar ingest actually stored.

### 3. Index memberships: `sync-index-memberships`

Fills `symbol_index_membership` from PyTickerSymbols for the US catalog (SP100, SP500, SP600, NASDAQ100, DOWJONES). No bars are downloaded. Tickers use Alpaca symbols (`BRK.B`), and each run replaces the previous member lists. Only needed for backtests with `index_code`. Membership is today's list, not point-in-time (survivorship bias in historical index runs).

### 4. Daily bars: `ingest-bars`

Stores raw Alpaca daily bars (`alpaca_bars_daily`), the trading calendar (`market_sessions`) and corporate actions with adjustment factors, then refreshes `symbol_data_coverage` and `has_alpaca_data`. Prices are adjusted at read time, so a later split or dividend never makes stored history stale.

```bash
# explicit tickers
uv run shunya-timescale ingest-bars --symbols "AAPL MSFT SPY" --start 2016-01-01 --end 2026-01-01
# current members of an index (needs sync-index-memberships): SP100, SP500, NASDAQ100, DOWJONES, SP600
uv run shunya-timescale ingest-bars --index SP500 --start 2016-01-01 --end 2026-01-01
# from the symbol master
uv run shunya-timescale ingest-bars --scope tradable --start 2016-01-01 --end 2026-01-01
```

| Flag | Effect |
|------|--------|
| `--symbols "A B"` / `--scope tradable\|data\|all` | one is required. `data` = symbols with `has_alpaca_data`; `all` also probes delisted names, which keeps their history for survivorship-free backtests |
| `--start`, `--end` | `YYYY-MM-DD`. SIP history starts in 2016; `--end` is clamped to 15 minutes before now and open sessions are skipped |
| `--feed sip\|iex` | default `sip` (all exchanges, official closes). `iex` only as a fallback; match it with `SHUNYA_STORED_BAR_FEED=iex` |
| `--skip-corporate-actions` | bars and calendar only |
| `--db-limit N`, `--db-offset N` | batch a `--scope` run |

With `--symbols`, corporate actions are requested for those tickers only; with `--scope`, they are requested for all symbols. Every run records the attempted window per symbol in `bar_ingest_windows`. Coverage checks in the API use that table (see below).

`ingest-corporate-actions --start --end [--feed]` re-pulls actions and recomputes factors on their own (run after bars).

Benchmarks: backtests without `benchmark_ticker` use a cap-weighted benchmark of their own members, so no index or ETF bars are required. If you want an ETF benchmark such as `SPY`, ingest it like any other ticker.

### 5. SEC fundamentals: `ingest-companyfacts`

Loads XBRL companyfacts into `sec_facts`, the source of `fun.*` ([Fundamentals](../concepts/fundamentals.md)). Run after `sync-reference` (it needs CIKs).

```bash
# bulk: SEC's companyfacts.zip, restricted to tradable symbols' CIKs
uv run shunya-timescale ingest-companyfacts --download-zip --tradable-only
uv run shunya-timescale ingest-companyfacts --zip-path ./companyfacts.zip --tradable-only
# incremental: per-CIK API calls for tradable symbols (or an explicit list)
uv run shunya-timescale ingest-companyfacts --limit 50
uv run shunya-timescale ingest-companyfacts --ciks "320193 789019"
```

## Download from the UI

When a chart, a backtest submit or `POST /data` asks for a period that has not been ingested, the API returns `DATA_INCOMPLETE`. The UI then asks whether to download the missing tickers and dates. On confirm it queues a job (`POST /downloads`) and opens **Downloads** (`/downloads`), where a progress bar follows each job through calendar, bars and corporate actions.

- The API process needs `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` for this. Jobs run inside the API process, one at a time.
- Use the CLI for bulk loads (`--scope tradable`), the first full backfill and the daily cron.

## Keep it current

```bash
uv run shunya-timescale update-daily            # after the close; --sessions 5 --feed sip by default
```

Re-fetches the last N closed sessions for tradable symbols (healing late corrections), pulls corporate actions for that window and refreshes factors and coverage. New tickers need an explicit `ingest-bars` backfill first. Scheduling this as a cron service is tracked in [issue #14](https://github.com/Kaushikdey647/shunya/issues/14); today you run it yourself or from your own scheduler.

## Check what is loaded

- UI: **Data summary** (`/data`) shows per-ticker coverage of `alpaca_bars_daily`.
- SQL: `SELECT feed, count(*), min(session_date), max(session_date) FROM alpaca_bars_daily GROUP BY feed;`

## Read it from Python

```python
from shunya import FinTsConfig, finTs, TimescaleAlpacaProvider
from shunya.data.timescale import SecCompanyfactsFundamentalProvider

cfg = FinTsConfig(
    start_date="2020-01-01", end_date="2024-01-01", ticker_list=["AAPL", "MSFT"],
    attach_fundamentals=True,
)
fts = finTs(
    cfg,
    TimescaleAlpacaProvider(),                               # feed from SHUNYA_STORED_BAR_FEED (default sip)
    fundamental_data=SecCompanyfactsFundamentalProvider(),
)
```

## See also

- [Data model](../concepts/data-model.md): tables, adjustment, flags
- [CLI](../reference/cli.md), [Database schema](../reference/database.md)
