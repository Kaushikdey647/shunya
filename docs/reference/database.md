# Database schema

Shunya stores everything in one Postgres database with the [TimescaleDB](https://www.timescale.com/) extension.

- The schema is defined once in SQLAlchemy models (`shunya/db/models.py`). Alembic revisions live in `shunya/db/alembic/versions/`; `0001_baseline` creates every table plus what the models cannot express: the `timescaledb` extension, the `alpaca_bars_daily` hypertable, the `symbol_reference` view, the `refresh_symbol_data_coverage` function and the seed rows (5 US `equity_indexes`, the `api_runtime_config` singleton, the empty `SP100` universe, `live_control` / `live_heartbeat`). `0002_drop_non_us_equity_indexes` deletes any legacy non-US catalog rows (memberships cascade).
- `shunya-timescale migrate` and `shunya-live migrate` both run `shunya.db.migrate.upgrade()` (Alembic `upgrade head`). The live API runs it on startup when `RUN_MIGRATIONS=1`.
- Schema changes: edit the models, then `uv run alembic revision --autogenerate -m "..."` from the repo root (uses `alembic.ini` and `DATABASE_URL`) and review the generated file.
- There is no upgrade path from databases created by the pre-Alembic SQL migrations; create a new database.

The tables below are the state after all migrations. FKs cascade on delete unless noted.

## Reference data

Loaded by `shunya-timescale sync-reference` and `sync-index-memberships` (see [CLI](cli.md)). Backtests and order cycles read these from the DB only.

| Table | Key | Notable columns |
|-------|-----|-----------------|
| `symbols` | `id` bigserial; `ticker` unique | `name`, `cik` → `sec_companies`, `in_sec_tickers`, `is_alpaca_tradable`, `has_alpaca_data`, `alpaca_asset_id`, `alpaca_checked_at`, `active`. Partial indexes on `is_alpaca_tradable` and `has_alpaca_data`. |
| `sec_companies` | `cik` (10-digit, zero-padded) | `name`, `entity_type`, `sic` → `sic_codes`, `category`, `fiscal_year_end`, `state_of_incorporation`, `ein`, `exchanges` text[], `fetched_at`. |
| `sic_codes` | `sic` | `description` (SEC `sicDescription`), `owner_org` (SEC `ownerOrg`). |
| `equity_indexes` | `code` | `display_name` (unique). Seeded with 5 US indexes (DOWJONES, NASDAQ100, SP100, SP500, SP600). |
| `symbol_index_membership` | (`symbol_id`, `index_code`) | Current constituents from PyTickerSymbols (not point-in-time). |

**Table `symbol_classifications`** (`symbol_id`, `valid_from`): `name` and `sic` of a symbol from that date on. `sync-reference` adds a row when either changes; liquidity tiers read the row valid on their date. The first row applies from 2016, because SEC only publishes current classifications.

**View `symbol_reference`:** `symbols` LEFT JOIN `sec_companies` LEFT JOIN `sic_codes`. Columns: `symbol_id`, `ticker`, `name` (SEC name, else symbol name), `cik`, `is_alpaca_tradable`, `has_alpaca_data`, `sic`, `sector` (`owner_org`), `industry` (`description`), `entity_type`, `category`, `exchanges`. Universe summaries, dashboards and classification lookups read this view.

Trading paths (live runner, deploys, live universes) filter on `is_alpaca_tradable`. Historical reads never filter on current tradability, so delisted symbols with data stay usable in backtests.

## Daily bars

Loaded by `ingest-bars`, `ingest-corporate-actions` and the `update-daily` cron.

| Table | Key | Notable columns |
|-------|-----|-----------------|
| `alpaca_bars_daily` (hypertable on `session_date`, 1-year chunks) | (`symbol_id`, `session_date`, `feed`) | Raw (unadjusted) `open`, `high`, `low`, `close`, `volume`, `vwap`, `trade_count`; `feed` is `sip` or `iex`. |
| `alpaca_bars_preclose` | (`symbol_id`, `session_date`, `feed`) | Same columns, built from half-hour bars up to 30 minutes before the close. The signal bars of `close`-mode alphas; loaded with `ingest-bars --dataset preclose`. |
| `alpaca_corporate_actions` | `id` (Alpaca action id) | `action_type`, `symbol`, `symbol_id` (SET NULL on delete), `ex_date`, rates, `payload` jsonb, and the stored `price_factor` / `volume_factor` computed at ingest. |
| `market_sessions` | `session_date` | `open_at`, `close_at` from the Alpaca calendar. |
| `ff_factors_daily` | `session_date` | Fama-French factors from `sync-factors`. |
| `symbol_data_coverage` | (`symbol_id`, `feed`) | `first_session`, `last_session`, `n_sessions`, `missing_sessions`, `refreshed_at`. |

Bars are adjusted at read time (`TimescaleAlpacaProvider`): a bar on date `d` is multiplied by the factors of every action with `ex_date > d`, so the latest close is never scaled.

**Function `refresh_symbol_data_coverage(p_feed text, p_symbol_ids bigint[] DEFAULT NULL) RETURNS integer`:** recomputes `symbol_data_coverage` from `alpaca_bars_daily` and `market_sessions` (missing sessions counted against the calendar), then sets `symbols.has_alpaca_data`. Called by the ingest jobs.

## Fundamentals

Loaded by `ingest-companyfacts`.

| Table | Key | Notable columns |
|-------|-----|-----------------|
| `sec_facts` | unique (`cik`, `taxonomy`, `concept`, `unit`, `period_start_key`, `period_end`, `accn`) | `period_start` (NULL for instant facts), `period_end`, `val`, `fy`, `fp`, `form`, `filed`, `accn`. `period_start_key` is a stored generated column (`COALESCE(period_start, '0001-01-01')`). Indexes on (`cik`, `concept`, `filed`) and (`concept`, `filed`). |

A fact becomes visible on the first session after `filed`; restatements (later `accn`) apply from their own `filed` date. See [Fundamentals](../concepts/fundamentals.md).

## API state

| Table | Key | Notable columns |
|-------|-----|-----------------|
| `api_alphas` | `id` uuid; `name` unique | Id and last valid copy (`source_code`, `finstrat_config`, `description`) of each algorithm file. Written by the API when it scans the folder; edit the file, not the row. |
| `api_backtest_jobs` | `id` uuid | `alpha_id` → `api_alphas` (RESTRICT), `status` (`queued`, `running`, `succeeded`, `failed`), `request_payload`, `result_payload`, `result_summary`, `execution_log` jsonb, `error_message`, `error_code`, timestamps. Indexes on (`alpha_id`, `created_at`) and (`status`, `created_at`). |
| `api_scenario_suites` | `id` uuid | `alpha_id`, `tier`, `config`, `feasibility` jsonb. Its results are the `api_backtest_jobs` rows with this `suite_id`. |
| `api_universes` | `id` uuid; `name` unique | `description`. Seeded with an `SP100` row. |
| `api_universe_members` | (`universe_id`, `symbol_id`) | `added_at`. |
| `api_runtime_config` | `id` = 1 | `payload` jsonb overlay for runtime tunables (`PATCH /settings/app`). |
| `api_ingest_jobs` | `id` uuid | Download/ingest queue for the UI (`/downloads`): `status`, `tickers`, date range, `feed`, `phase`, progress counters, timestamps. |
| `bar_ingest_windows` | (`symbol_id`, `feed`, `start_date`, `end_date`) | Attempted bar fetch windows so delisted / late-listed symbols are not re-requested forever. |

## Live runner

Created by the Alembic baseline (`shunya-live migrate` or `shunya-timescale migrate`).

| Table | Key | Notable columns |
|-------|-----|-----------------|
| `live_control` | `id` = 1 | Kill switch: `state` (`armed`, `halted`), `level` (`halt`, `cancel`, `flatten`), `reason`, `actor`. |
| `live_heartbeat` | `id` = 1 | `last_tick_at`, `last_result`, `last_ingested_session` (a restarted scheduler does not ingest that session again). |
| `live_fills` | `id` (Alpaca activity id) | Append-only trade log: `alpaca_order_id`, `symbol`, `side`, `qty`, `price`, `filled_at`. Also holds trades that no run placed. |
| `live_audit` | `id` bigserial | `ts`, `actor`, `action`, `detail` jsonb. |
| `live_strategy_versions` | `id` uuid | Frozen `alpha_source`, `finstrat_config`, `constraints` jsonb (FinBT `ConstraintsConfig`), `tickers` text[], `lookback_days` (default 400). |
| `live_books` | `id` uuid; `name` unique | `status` (`active`, `inactive`); at most one active book (partial unique index). |
| `live_sleeves` | `id` uuid | `book_id` → `live_books`, `version_id` → `live_strategy_versions`, `status` (`active`, `paused`, `draining`, `retired`). |
| `live_runs` | `id` uuid; unique (`book_id`, `session_date`) | `status` (`running`, `submitted`, `reconciling`, `reconciled`, `failed`, `skipped`). |
| `live_sleeve_targets` | (`run_id`, `sleeve_id`, `symbol`) | Per-sleeve targets of a run. |
| `live_orders` | `id` uuid; `client_order_id` unique | `run_id` → `live_runs`, order status. |
| `live_sleeve_positions` | (`sleeve_id`, `symbol`) | Sleeve ledger. |
| `live_sleeve_snapshots` | (`sleeve_id`, `session_date`) | Daily sleeve snapshots. |

See [Daily live trading](../concepts/live-trading.md).
