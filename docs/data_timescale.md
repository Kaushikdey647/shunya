# Local TimescaleDB market store

Optional durable layer for OHLCV bars, fundamentals (EAV), and symbol classifications. Research code keeps using `MarketDataProvider` / `FundamentalDataProvider`; the database is the canonical copy after ingest, while Yahoo and other APIs remain **loaders only**.

## Prerequisites

- Docker (for the database)
- Python extra: `pip install 'shunya-py[timescale]'` (installs `psycopg` with binary wheels)

## Connection

Set **`DATABASE_URL`** (or **`SHUNYA_DATABASE_URL`**) to a Postgres URL, for example:

`postgresql://postgres:postgres@localhost:5432/shunya`

Do not commit secrets; use compose defaults locally or your own credentials.

## Bootstrap

1. Start the database:

   `docker compose up -d`

2. Apply SQL migrations (packaged under `shunya/data/timescale/migrations/`):

   `shunya-timescale migrate`

   or:

   `python -m shunya.data.timescale.cli migrate`

   When you run the API via **Docker Compose** in this repo, the **`api`** container runs **`migrate`** on startup by default (**`RUN_MIGRATIONS=1`**); you can still run the commands above from the host against **`localhost:5432`** when the **`timescaledb`** service is up.

   Migration **`016_ohlcv_bars_metadata.sql`** adds optional **`ohlcv_bars.metadata`** JSONB for feed/tier/adjustment flags (see **`docs/market_data_routing.md`**).

   **Reference data (one-time, re-run for new tickers):**

   `SHUNYA_SEC_USER_AGENT="Shunya research you@example.com" shunya-timescale sync-reference`

   - Loads SEC `company_tickers.json` (ticker → 10-digit CIK) into `symbols` / `sec_companies`.
   - Sets the indexed `symbols.is_alpaca_tradable` from Alpaca `/v2/assets` (active, tradable US equities; needs `APCA_*`). Inactive (delisted) assets are added as `active=false` rows with `alpaca_asset_id`, so their history stays joinable. A ticker that already has a row keeps it (reused tickers are not split yet).
   - Fetches `data.sec.gov/submissions/CIK##########.json` only for CIKs not fetched yet. It writes `sic_codes(sic, description, owner_org)` and the company profile; `filings` is ignored. The run is throttled to SEC's 10 req/s.
   - View `symbol_reference` gives one row per symbol: sector = `owner_org`, industry = SIC description.
   - Backtests, universes, `ingest-ohlcv --symbols-from-db` and live deploys use tradable symbols only. They never call SEC or Alpaca at run time.
   - Flags: `--refresh` re-fetches every CIK, `--limit N` caps one run, and `--skip-alpaca` / `--skip-submissions` skip those passes. An interrupted run resumes where it stopped.

   **Alpaca bar storage** (migration `018_alpaca_bars.sql`; filled by the Alpaca ingest):

   - `alpaca_bars_daily`: **raw** (unadjusted) daily bars per `(symbol_id, session_date, feed)` with `vwap` and `trade_count`. It is a hypertable with 1-year chunks.
   - `alpaca_corporate_actions`: every Alpaca action type, with per-event `price_factor` / `volume_factor` computed at ingest from the raw prior close.
     - Splits: `1/r` and `r`.
     - Stock dividends: `r = 1 + rate`.
     - Cash dividends: `1 − rate/prev_close`.
     - Spin-offs are not adjusted yet.
   - Adjusted series are built at read time by `shunya.data.adjustments.adjust_bars` (modes `raw` / `split` / `all`). A bar is scaled by the product of the factors of later actions, so the latest close is never scaled and stored history never goes stale.
   - `market_sessions`: Alpaca calendar. `symbol_data_coverage`: first/last session, bar count and calendar gaps per symbol and feed.
   - `SELECT refresh_symbol_data_coverage('sip')` recomputes coverage and sets `symbols.has_alpaca_data`.

   **Alpaca ingest** (`shunya/data/timescale/alpaca_ingest.py`; needs `APCA_*` keys):

   - `shunya-timescale ingest-bars (--symbols "AAPL MSFT" | --scope tradable|data|all) --start 2016-01-01 --end 2026-11-10 [--feed sip|iex]`: syncs the calendar, then fetches raw SIP daily bars in chunks of 100 symbols and upserts them (idempotent). Then ingests corporate actions and recomputes factors (`--skip-corporate-actions` to skip), and refreshes coverage and `has_alpaca_data`.
     - `--scope all` also probes delisted symbols. Symbols that return no bars are reported as `empty` in the JSON summary, not as errors.
     - The request end is clamped to 16 minutes ago. Bars of sessions not yet closed past that delay are dropped.
   - `shunya-timescale ingest-corporate-actions --start --end`: actions in 90-day windows, linked to `symbols` by ticker. Run it after the bars, because cash-dividend factors need the raw prior close.
   - `shunya-timescale update-daily [--sessions 5]`: the cron job. After the close it re-fetches the last N closed sessions for `is_alpaca_tradable` symbols, overwriting late corrections, then refreshes actions, factors and coverage. A new ticker needs one `ingest-bars` backfill first.

3. Ingest OHLCV (Yahoo path, normalized the same way as `finTs` defaults):

   `shunya-timescale ingest-ohlcv --symbols "AAPL MSFT" --start 2020-01-01 --end 2024-01-01`

4. Optional: SEC companyfacts → `sec_facts` (needs `SHUNYA_SEC_USER_AGENT`; run `sync-reference` first):

   `shunya-timescale ingest-companyfacts --limit 50`

   Bulk: `shunya-timescale ingest-companyfacts --zip-path /path/to/companyfacts.zip --tradable-only`

5. Optional: sector / industry snapshot:

   `shunya-timescale ingest-classifications --symbols "AAPL MSFT"`

Override the DSN per invocation with `--database-url ...` (the CLI also sets `DATABASE_URL` for the process).

### Docker Compose bootstrap

On **`docker compose up`**, a one-shot **`bootstrap`** service (same image as **`api`**) runs **before** **`api`**:

1. **`shunya-timescale migrate`**
2. If **`SHUNYA_COMPOSE_AUTO_BOOTSTRAP=0`**, it stops after migrate (no Yahoo traffic).
3. Otherwise it runs **`docker/compose_bootstrap_probe.py`**. If the probe exits **0**, **full OHLCV ingest scripts are skipped**, but **`scripts/gapfill_sp100_universe_metadata.py`** still runs so **`symbol_classifications`** and **`fundamentals_daily`** stay filled for the **SP100** universe overview.
4. If the probe exits **1**, it runs **`scripts/bootstrap_sp100_timescale.py --skip-migrate`**, then **`scripts/bootstrap_example_alphas.py`**, then **`scripts/bootstrap_ts_data.py`**, then **`scripts/gapfill_sp100_universe_metadata.py`** again as a safety net (idempotent upserts if a prior run stopped after OHLCV).

**Population heuristic:** at least one daily (**`interval = '1d'`**) OHLCV row for benchmark **`^OEX`** with **`source = 'yfinance'`**, and at least **`SHUNYA_COMPOSE_BOOTSTRAP_MIN_SP100_BARS`** distinct **SP100** members with at least one such bar (default **50**). This matches **`default_bar_spec()`** → **`bar_spec_to_interval_key`** and **`bootstrap_sp100_timescale`’s** Yahoo source label.

**Why `api` still migrates:** skipping **`migrate`** when data exists is unsafe if a later release adds SQL migrations. **`RUN_MIGRATIONS=1`** on **`api`** keeps schema upgrades automatic; SQL files are written to be re-runnable.

**`bootstrap_ts_data.py`** ingests the **union of PyTickerSymbols catalog indices**, not SP100-only; first boot can be very slow.

## Reading in `finTs`

Use the DB-backed providers with the same contracts as Yahoo:

```python
import os
from shunya.data import finTs
from shunya.data.timescale import TimescaleAlpacaProvider, TimescaleFundamentalDataProvider

os.environ["DATABASE_URL"] = "postgresql://postgres:postgres@localhost:5432/shunya"

fts = finTs(
    "2020-01-01",
    "2024-01-01",
    ["AAPL", "MSFT"],
    market_data=TimescaleAlpacaProvider(),  # required: finTs has no implicit data source
    fundamental_data=TimescaleFundamentalDataProvider(),  # optional
)
```

`TimescaleAlpacaProvider` reads `alpaca_bars_daily` (daily only, `end` exclusive, feed `sip` by default) and adjusts at read time (`adjustment="all"|"split"|"raw"`). The panel is an **outer join on `market_sessions`**: a symbol without a bar on a session (halt, pre-listing, delisting) gets an all-NaN row, so no date is dropped for the rest of the universe. Rows with a partly non-finite OHLC or negative volume are also blanked to gaps. Columns are `Open High Low Close Volume VWAP TradeCount`, with Alpaca's real VWAP. It never filters by current tradability and never calls an external API.

`finTs` keeps gap rows as NaN (`strict_ohlcv` rejects only partly-NaN rows). Technicals (`SMA_*`, `RSI_*`, …) are computed in memory from the stored OHLCV and are NaN where a window contains a gap. `FinStrat` skips non-finite names per date. `align_universe` is opt-in and still intersects dates.

## Tests

- Default `pytest` runs only unit tests (no DB).
- Integration tests are marked **`timescale`**:
  - With a running DB: set `DATABASE_URL` and run `pytest -m timescale`.
  - With Docker and no local DB: `SHUNYA_RUN_TIMESCALE_CONTAINER=1 pytest -m timescale` (pulls the Timescale image on first run).
- FastAPI HTTP API integration (`tests/test_api/test_api_integration.py`) uses the same marker and skips if Docker is unavailable when using the testcontainer path.

## Migrations directory override

Advanced: set **`SHUNYA_MIGRATIONS_DIR`** to a directory of `*.sql` files if you fork the schema.
