# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

### Added

- **Models page:** train neural networks without code. Choose stocks, features, networks and loss functions; every network is trained with every loss and scored only on unseen years. Shows architecture, dataset, loss curves, IC, accuracy and a full backtest per model ([guide](docs/how-to/train-models.md)).
- **Backtests without survivorship bias:** `"tier": "top200"` in `BACKTEST` trades the most traded companies of each month, chosen from earlier bars only, instead of today's index members ([guide](docs/how-to/write-algorithms.md)).
- **Single-name cap:** it now cuts only the stock above the cap. One large position used to shrink every other position of the book too.
- **Holding cash:** `"exposure": "signal"` in `CONFIG` reads scores as portfolio fractions, so an algorithm can invest less than all its money. Until now every algorithm was always fully invested. `ctx.column("SPY")` finds a named asset.
- **Risk limit for the whole portfolio:** `"target_volatility"` in `CONFIG` shrinks all positions when the held stocks together move more than that, in backtests and live.
- **Complete baskets, further:** what an auction leaves unfilled is sent again up to three times, from 5 instead of 15 minutes after the open. Money for a stock Alpaca does not trade goes to the others, and an incomplete basket sends an alert.
- **`core_vol_target_open`:** SPY and gold, sized by their joint volatility ([research](docs/research/core-vol-target.md)).
- **Algorithms are files:** every `.py` file in `algorithms/` that defines `alpha(ctx)` is an algorithm, with its settings in `CONFIG` and `BACKTEST`. Studio finds new files by itself, shows what is wrong with broken ones, and runs them ([guide](docs/how-to/write-algorithms.md)).
- **Execution modes:** an alpha declares `execution_mode`. `open` fills at the next opening auction; `close` signals on pre-close bars (`alpaca_bars_preclose`, `ingest-bars --dataset preclose`) and fills at the same session's close, in backtests and live (CLS orders). Alembic `0005`.
- **Scenario suites:** `/scenario-suites` and the Scenarios page run an alpha on 12 market events with a point-in-time liquidity tier.
- **`shunya-live run`:** a scheduler loop that trades both auctions, ingests bars after each session, loads close-mode history ahead of the window and alerts on position drift (`SHUNYA_LIVE_ALERT_URL`). Docker Compose starts it with a local live service; `deploy/railway/live-scheduler.toml` replaces `live-cron.toml`.
- **Realistic costs:** SEC and FINRA fees by date, square-root market impact, a cost-sensitivity table; API default `ALPACA_COST_MODEL`.
- **`long_only`** in FinStrat, forced for live. **`report_start`** for backtests. Yearly returns, excess return and run info in results.
- **`ingest-bars --scope assets --top N`** for survivorship-free universes, and `sync-factors` for Fama-French factors.
- **Data sources by environment** page and an operations runbook.
- **Local `.env` for `shunya-live` and `shunya-timescale`**, and `shunya-live plan --now` to preview any session.
- **Fundamentals:** the fourth quarter of income fields is the full year minus nine months instead of the full-year figure; fields follow companies that switch SEC concepts; a restatement no longer hides the value first reported.
- **Short selling:** `"long_only": False` in an algorithm's `CONFIG` now also works live: only easy-to-borrow stocks, reversals in two steps, Backtests charge a borrow fee (`borrow_rate`). Deploying needs `long_only` to be set; versions already deployed stay buy only.
- **New listings:** `ts.regression` and `ts.rank` need data on 80% of the window. A stock listed two days ago used to get a "one-year" beta.
- **Scenario suites:** sending the same suite again while it is still running returns it instead of starting a second one.
- **Fundamentals:** `Total_Debt` and `Debt_To_Equity` are missing instead of 0 when a filing states no debt. When a filing gives a figure in several currencies, US dollars are used; before, it depended on the order of the database rows.
- **Faster panels:** a panel of 500 stocks over nine years loads in under half the time, and fundamentals in about a fifth. `finta` is no longer needed.
- **Missing scores:** `nan_policy="zero_fill"` gives a stock without a score no position. It used to get the score 0, which counts as a real score when other scores do not centre on 0. `cs.rank` gives missing values the middle rank, so algorithms that end in a rank were hardly affected.
- **SEC filings** load in batches of 2,000 rows per statement.
- **Whole-share backtests:** `"finbt": {"whole_shares": True}` in `BACKTEST` holds whole shares chosen as in live trading, so a small `cash` shows what a book of that size can really hold.
- **Best whole-share positions:** each live run chooses the whole shares that follow the ideal portfolio most closely for the book's capital, instead of rounding every stock on its own. Runs report the result as `position_fit`.
- **Complete baskets:** orders the opening auction leaves unfilled are sent once more as day market orders 15 minutes after the open. Share rounding now keeps names just below a full share instead of dropping them. A connection error while reconciling no longer blocks the book.
- **Trade log:** every Alpaca fill is stored in `live_fills` (Alembic `0009`) and checked against our orders: `shunya-live trades`, `GET /live/trades`, and the new **Alpaca account** section of the Live page, which also shows total value, cash and holdings with their gain or loss. Manual trades and kill-switch liquidations are included.
- **Dated classifications:** `symbol_classifications` keeps name and SIC changes, so liquidity tiers judge funds as of their date. Alembic `0008`.
- **Lint for the whole repo:** `ruff check .` now covers every package, with pyflakes rules; existing size findings carry a `noqa`.

- **Index baseline for bar ingest:** `shunya-timescale ingest-bars --index SP500` (members from `sync-index-memberships`); the Docker bootstrap ingests S&P 500 by default (`SHUNYA_COMPOSE_BOOTSTRAP_INDEX`, `all` = every tradable symbol).
- **Typed live boundaries (#38, partial):** `/live` routes and the local bridge return Pydantic models from `api/schemas/live.py` (same JSON shape); the live store returns `TypedDict` rows (`VersionMeta`, `AuditRow`, `Heartbeat`, `SleeveTargetRow`, `SnapshotRow`).
- **Live FinBT constraints (#37):** `live_strategy_versions.constraints` (JSONB, Alembic `0003_live_strategy_constraints`) stores `ConstraintsConfig`. Deploy (`POST /live/deploy`, `POST /live/strategy-versions`) accepts optional `constraints`; `plan_book` applies `apply_constraints_config` per active sleeve (group caps / turnover / ADV) before book risk vetting. Live panel loads Sector/Industry when `DATABASE_URL` is set. UI Deploy panel has an optional constraints JSON field.
- **Code-quality C (#37) structure splits:** Alpaca ingest is `alpaca_fetch` / `alpaca_write` / `alpaca_ingest` (orchestration + re-exports). Live persistence is package `shunya.live.store` (`control` / `books` / `ledger` mixins on `PostgresLiveStore`). API query/DTO split: `repositories/instruments.py`, `services/universe_summary.py`, `repositories/data_dashboard.py`.
- **Lint/type tooling (code-quality G):** `ruff` (`UP`, `B`, `SIM`, `BLE`, `PLR0913`, `C901`) and `mypy --strict` on `shunya/algorithm` + `shunya/time` via `[tool.ruff]` / `[tool.mypy]` in `pyproject.toml` (`ruff`, `mypy`, `pandas-stubs`, `scipy-stubs` in the `dev` extra). Enforced by `tests/test_lint_tooling.py`. `DEFAULT_COST_MODEL` / `DEFAULT_CONSTRAINTS` avoid mutable default calls in `FinBT`.
- **Architecture diagrams:** curated YAML models under `docs/diagrams/model/`, generator `scripts/diagrams/generate.py` (Graphviz `dot` or pure-Python layout), committed SVGs, multi-page `docs/diagram.drawio`, and the [Architecture diagrams](docs/concepts/architecture-diagrams.md) MkDocs page. `uv run python scripts/diagrams/generate.py --check` validates listed symbols.
- **Python reference:** [Live runner](docs/reference/python/live.md) mkdocstrings page for `shunya.live`.

### Fixed

- **Backtests stopped at 2026-12-31:** the end date was fixed. It now follows the calendar, and ends one session earlier until the evening's bars are stored, instead of refusing every backtest after the close.
- **Index members that Alpaca no longer trades** stay in the daily bar update; one such member blocked every backtest of its index after each new session.
- **The database, API and web app come back after a reboot** (`restart: unless-stopped`), like the scheduler already did.
- **The Docker stack did not build:** `ui/package-lock.json` lacked entries that `npm ci` needs on Linux.
- **Slow backtests:** the cost-sensitivity table rebuilt every chart and trade list per cost level. A 100-stock, 7-year run takes 13 s instead of 33 s under the profiler, with the same numbers.
- **Scheduler restarts** no longer re-ingest a session that is already complete.
- **Reused tickers kept the old company's name** after `sync-reference`.

- **Close-mode sleeves with a short look-back missed the auction:** the live loader now always asks for at least 320 days, enough for the panel features, and waiting for late pre-close bars no longer uses up a run's three attempts.
- **Most splits were missing.** `CorporateActionsRequest` stops after 1,000 actions in total, so each 90-day window lost everything after its first page: splits such as GOOG 2022 and CMG 2024 stayed unadjusted. Re-run `ingest-corporate-actions` on existing databases.
- **Stock dividends were over-adjusted:** Alpaca files the share multiplier (10% is 1.1), not the extra shares, and often repeats it as a cash dividend. Spin-offs are now adjusted too.
- **Bulk downloads:** paced to 190 calls a minute instead of stalling on rejected requests; dropped connections are retried, and a rerun of a pre-close load skips finished sessions.
- **A hung backtest no longer blocks the queue:** jobs run in their own process with a timeout.
- **Dark mode contrast** of tables and inputs; trade arrows no longer cover the performance chart.

- **Backtests accept partial histories:** one IPO, halt or delisting no longer fails the run (`missing OHLCV ... on common calendar`). Names without a bar are held at their last close; delisted positions close at the last close and are flagged (`TradeEvent.delisted`, `delisted_exits` in API results). Results for full-history universes are unchanged.
- **Index members use Alpaca symbols:** `sync-index-memberships` stored preferreds, foreign lines and retired tickers (`GS-PK`, `BRK-B`, `ASMLF`, `BLL`) and never removed old members. It now stores the primary symbol (`GS`, `BRK.B`, `ASML`, `BALL`) and replaces each index list; re-run it on existing databases.
- **One invalid symbol no longer fails a download:** bar ingest skips symbols Alpaca rejects, logs them, and lists them under `invalid`. Backtests with "skip members" can then run without them.
- **Saved-universe backtests and return analytics use every member**, not only those tradable today (survivorship bias). Live deploys and `GET /universes/{id}/tickers` still return tradable members only.
- **Backtests can be queued again:** `POST /backtests` returned `500` because `api_backtest_jobs.result_payload` / `result_summary` were `NOT NULL`. Alembic `0004_nullable_backtest_results` makes them nullable; run `shunya-timescale migrate` on existing databases.

### Changed

- **Removed, breaking:** the web editor and its strategy and backtest forms, `POST`/`PATCH`/`DELETE /alphas`, `/alphas/lint-body` and `/alphas/assist-body`. `GET /alphas` returns `{folder, algorithms}`. Alembic `0007` drops `api_alphas.default_universe_id`.
- **Renames, breaking:** `finTs` is `FinTs`; `sector_gross_cap_fraction`, `sector_cap_mode`, `sector_group_column` are `group_gross_cap_fraction`, `group_gross_cap_mode`, `group_column` (Alembic `0006` updates stored configs); `portfolio_manager` is `sleeve_netting`; `tsstddev` is `tsstd`.
- **The live runner reads bars from the database** through the same provider as backtests, after topping them up from Alpaca.
- **Unknown fields in API requests are rejected**, and alpha source is validated when saved.

- **Index catalog US-only (#30):** `equity_indexes` / `sync-index-memberships` keep DOWJONES, NASDAQ100, SP100, SP500, SP600. Alembic `0002_drop_non_us_equity_indexes` deletes legacy non-US rows (memberships cascade). Backtest UI and docs warn that index memberships are current constituents, not point-in-time.
- **One database URL and engine, breaking:** `shunya.db.engine` is the only place the DSN is resolved (`database_url()`: `DATABASE_URL`, then `SHUNYA_DATABASE_URL`; raises `RuntimeError` when unset). It also owns the process-wide SQLAlchemy engine (`get_engine()`, `pool_pre_ping`) and the `connect()` / `session_scope()` transaction helpers. Removed: `api/db.py` (`resolve_database_url`, `cursor_dict`), `shunya.data.timescale.dbutil` (`get_database_url`, also dropped from `shunya` / `shunya.data` exports), `shunya.live.store.live_database_url`, `SHUNYA_API_DATABASE_URL` (the `database_url` API setting) and `SHUNYA_LIVE_DATABASE_URL`. The `shunya-timescale` and `shunya-live` CLIs resolve the URL through it too (`--database-url` only sets `DATABASE_URL`).
- **Schema as SQLAlchemy models + Alembic, breaking:** every table is defined in `shunya.db.models` (one `DeclarativeBase`), and `shunya/db/alembic/versions/0001_baseline.py` creates the schema, hypertable, `symbol_reference` view, `refresh_symbol_data_coverage` function and seed rows. `shunya-timescale migrate`, `shunya-live migrate` and the live API startup call `shunya.db.migrate.upgrade()`. The SQL migration folders (`shunya/data/timescale/migrations/`, `shunya/live/migrations/`), `apply_migrations`, `apply_live_migrations`, `migration_files`, `iter_migration_sql`, `migrations_dir` and `SHUNYA_MIGRATIONS_DIR` are removed. Databases created by the old SQL files are not upgraded: create a new database. The SP100 universe members are now copied by `sync-index-memberships` instead of by a migration. `alembic` is part of the `timescale` extra; `alembic.ini` points at `shunya/db/alembic`.
- **SQLAlchemy everywhere, breaking:** the API repositories and services, the Timescale data layer, `PostgresLiveStore` and `docker/compose_bootstrap_probe.py` run SQLAlchemy Core statements on `shunya.db.models` through `shunya.db.engine`; no module outside the driver imports `psycopg`. Data-layer helpers that took a psycopg cursor now take a `Connection` (`missing_coverage`, `symbols_to_ingest`, `recompute_factors`, `tradable_symbols`, `upsert_sec_facts`, `tradable_ciks`, `latest_market_caps`, `ensure_symbols`, …). Jobs that commit per chunk take an `Engine` and open one transaction per chunk (`ingest_bars`, `ingest_corporate_actions`, `update_daily`, `run_ingest`, `sync_reference`, `ingest_companyfacts_for_ciks`, `ingest_companyfacts_zip`, `sync_symbol_index_memberships(engine, …)`). The `UPSERT_*_SQL` / `_BARS_SQL` constants are gone. New: `alpaca_ingest.upsert_actions` (links `symbol_id` by ticker), `alpaca_ingest.refresh_coverage` and `alpaca_provider.read_raw`. `get_engine()` raises `ImportError` with the `timescale` extra hint when the driver is missing.
- **Instrument search fix:** `GET /instruments/search` returned no quotes because it selected a non-existent `symbols.exchange` column; `exchange` is now the symbol's `mic`.
- **UI, breaking:** the `localStorage`-only Portfolios / Risk mock pages, the Add-to-portfolio modal and `tradeDeskStore` are removed; use **Live** (`/live`) for books and sleeves.
- **API schemas split:** `api/schemas/models.py` is replaced by domain modules `api/schemas/{alphas,universes,backtests,data,market}.py`; import from `api.schemas`. The OpenAPI document is unchanged.
- **`finTs` split:** feature engineering, alignment / QA and tensor building move to pure functions in `shunya.data.panel_features`, `shunya.data.panel_align` and `shunya.data.panel_tensors`; `finTs` keeps the same public methods as a facade. `PanelAlignReport`, `PanelQADiagnostics` and `ContextOhlcvTensorBundle` live in those modules (still importable from `shunya.data.fints`). `align_universe` checks each ticker vectorized instead of per-date row lookups. Removed: `finTs.execution_lag_bars` (alias of `execution_lag_calendar_date`) and the private `_add_features_*` / `_ingest_raw_ohlcv` / `_validate_*` methods. `shunya.data.FeatureMode` is re-exported from `shunya.enums`. Fixed: `align_universe` no longer fails with "cannot handle a non-unique multi-index" when a dropped ticker has duplicate rows.
- **Docs sync:** database migrations documented through `022_*` with `api_ingest_jobs` / `bar_ingest_windows`; ports index no longer mentions deleted CrossSection/NumPy/JAX adapters; fundamentals provider path points at `sec_facts_provider.py`; roadmap marks M1 (`vwap` / `trade_count`) as done; docs-site how-to covers the draw.io/SVG workflow.


- **Typed backtest results, breaking:** `FinBTResults.metrics` returns a frozen `BacktestMetrics` dataclass (was a dict); `raw_trade_events` holds `TradeEvent` (with `side: OrderSide`). `to_dict()` keeps its JSON-shaped dicts (`asdict` of both), so API payloads are unchanged. `simulator.simulate` returns a `SimOutput` NamedTuple instead of a string-keyed dict.
- **Import contracts:** `[tool.importlinter]` in `pyproject.toml` (`import-linter` in the `dev` extra), enforced by `tests/test_import_contracts.py`. `resolve_market_data_provider(mode, tickers)` takes plain values instead of `FinTsRequest`, so `shunya.data` no longer imports `shunya.algorithm` through `shunya.schemas`.
- **Market-data settings, breaking:** `SHUNYA_ALPACA_BAR_FEED`, `SHUNYA_ALPACA_BAR_ADJUSTMENT` and `SHUNYA_STORED_BAR_FEED` are parsed once into `shunya.data.market_data.settings.MarketDataSettings` (`market_data_settings()`); unknown values now raise instead of silently falling back to SIP. Removed: `default_alpaca_data_feed_from_env`, `default_alpaca_adjustment_from_env`, `env_alpaca_bar_upstream_id`, `stored_bar_feed`, `data_feed_for_alpaca_upstream`, the `bar_feed_upstream` argument of `AlpacaHistoricalMarketDataProvider`, and the unused `SHUNYA_MARKET_DATA_DEMO_RELAXED` / `MarketDataRouteContext.demo_relaxed` / `env_demo_relaxed`.
- **Injected fundamentals, breaking:** `default_fundamental_data_provider` is removed; `finTs(..., attach_fundamentals=True)` raises unless `fundamental_data` is passed. `shunya.live.signals.load_daily_fin_ts` takes required `market_data` and optional `fundamental_data`, and the runner's `load_fin_ts` is required; the `shunya-live` CLI builds both providers.
- **FinStrat params, breaking:** `FinStrat(fin_ts, alpha, params=FinStratParams(...))` replaces the nine keyword arguments. `FinStratConfig` and its legacy `neutralization="group"` → `"sector"` rewrite are removed; `finstrat_config` in `POST/PATCH /alphas` validates as `FinStratParams` (so `"group"` now means group neutralization). `merge_finstrat_runtime_dict` is replaced by `shunya.schemas.finstrat_params(stored, override)` / `finstrat_params_json`. `finstrat_override` on `POST /backtests` stays a partial JSON object, validated on its own.
- **`finbt` request shape, breaking:** `FinBtConfig` nests `costs` (`CostModel`: `commission`, `slippage_frac`) and `constraints` (`ConstraintsConfig`: `sector_*`, `group_net_cap_fraction`, `turnover_budget_fraction`, `adv_participation_fraction`, `constraints_mode`) instead of flat fields; the `.costs()` / `.constraints()` methods are gone. UI types updated.
- **Daily-only timeframes, breaking:** intraday and weekly/monthly/yearly bar specs are removed. Gone: `BarSpec`, `BarUnit`, `default_bar_spec`, `bar_spec_is_intraday`, `require_algorithm_bar_spec`, `bar_spec_to_storage_interval`, `bar_spec_to_alpaca_timeframe`, `resample_ohlcv_yearly`, `normalize_bar_timestamp`, `finTs.trading_session_key`, and `interval_key_to_bar_spec`. Also gone: `forbid_cross_session` on `execution_lag_*`, the intraday plot options `break_calendar_gaps` / `max_bar_gap` / `concat_intraday_sessions`, the `bar_spec` argument of `finTs`, `MarketDataProvider.download`, `FundamentalDataProvider.fetch` and `FinBTResults`, `MarketDataRouteContext.bar_spec`, and `UpstreamCapability.authoritative_intraday`. Calendar helpers (`build_trading_calendar`, `timestamp_is_on_trading_grid`, `trading_time_distance`, `normalize_history_index`) no longer take a spec. The `fin_ts.bar_spec` request field and the `BarSpecModel` / `BarUnitLiteral` schemas are removed; stored jobs that still carry `bar_spec` validate, and the key is ignored. Responses keep `bar_unit="DAYS"` / `bar_step=1`. Sharpe and volatility annualize with `TRADING_DAYS_PER_YEAR = 252` (`shunya.algorithm.equity_metrics`). The UI bar-spec picker is removed.
- **Example alphas removed:** `examples/` (bundled alphas and the yfinance benchmark notebook) is gone, with `scripts/bootstrap_example_alphas.py`, `local-dev-all.sh --seed-alphas`, the Compose bootstrap seeding step and the Dockerfile `COPY examples/`. Write alphas as inline `source_code` in Studio.
- **Plotting moved to `shunya.viz`, breaking:** `finTs.plot_correlation_heatmap` / `plot_component_returns` and `FinBTResults.plot` become `shunya.viz.plot_correlation_heatmap(fts)`, `plot_component_returns(fts)` and `plot_backtest(results)`. matplotlib and seaborn move to the new `viz` extra, so the API and live runner no longer install or import them.
- **`Future_1d_Ret` removed (lookahead), breaking:** `finTs` no longer adds the next-day log return column. `shunya.utils.indicators` is reduced to `OHLCV_FEATURES`, `ENGINEERED_FEATURES` and `STRATEGY_FEATURES`; `COL`, `IX`, `IX_LIVE`, `*_LIVE`, `FEATURE_TO_IDX*`, `feature_index`, `strategy_feature_indices`, `assert_engineered_columns_match_fints` and the module-level column aliases are gone.
- **Dead modules removed, breaking:** `shunya.ports.cross_section_ops`, `shunya.adapters.jax_cross_section_ops` / `numpy_cross_section` (unused backend DI) and `shunya.algorithm.decision` (`DecisionContext`, `DataSource`, `resolve_panel_timestamp`, `validate_panel_timestamp`; built for the removed `FinStrat.panel_at`). `finTs.aligned_calendar` is now public; `FinBT` uses it instead of the private attribute.
- **Admin token rename, breaking:** `SHUNYA_API_TRADE_DESK_TOKEN` → `SHUNYA_API_ADMIN_TOKEN` and header `X-Shunya-Trade-Desk-Token` → `X-Shunya-Admin-Token` (settings PATCH and `/live/*` bridge); `GET /settings/app` field `trade_desk_write_configured` → `admin_write_configured`. No alias: rename the variable in `.env`.
- **Notification hub removed:** `api.services.notification_hub` / `notify_background` were no-ops since push was removed; routes no longer take `BackgroundTasks` for them.
- **`import_ref` removed, breaking:** alphas are inline `source_code` only. `import_ref` is gone from `POST/PATCH /alphas` and `AlphaOut`; `source_code` is required and non-blank. Migration `022_drop_alpha_import_ref.sql` drops the column and makes `source_code` NOT NULL (it fails on rows without source). Removed `api.alpha_validation`, `api.resolver` and the `api.inline_alpha` re-export (use `shunya.algorithm.inline_alpha.resolve_alpha_from_source`). `run_backtest_job` / `run_backtest_from_payload` take `source_code` instead of `(import_ref, source_code)`. The Studio list drops its Import ref column.
- **HTTP errors:** `GET /indices` and `PATCH /settings/app` no longer echo database exception text in `503` details. `POST /alphas` and `POST /data` no longer turn unexpected server errors into `400 VALIDATION_ERROR`; they return `500`.
- **Date values:** `shunya.time.types` adds `DateLike`, `to_session_date` and a frozen `DateRange`. Loaders, providers, validation and decision helpers take `DateLike`; `finTs` raises `ValueError` on `start_date > end_date` before downloading. `to_session_date` keeps any timezone (normalizes to midnight in place) so tz-aware panels are not shifted.
- **Enums, breaking for direct callers:** `shunya.enums` adds `OrderSide`, `Feed`, `FeatureMode`, `TradingAxisMode`, `MarketDataMode`, `JobStatus`, `KillLevel`, `ControlState`, `BookStatus`, `SleeveStatus`, `RunStatus`, `TickStatus`, `DurationBucket` and `FundamentalSource` (all `StrEnum`, so JSON and DB values are unchanged). `orders.OrderSide` values are now lowercase `buy`/`sell` (was `BUY`/`SELL`). `FeatureModeLiteral`, `TradingAxisModeLiteral`, `MarketDataProviderLiteral`, `control.KILL_LEVELS` and `market_data.constants.upstream_to_feed` are removed. Live `Book`/`Sleeve`/`Run`/`Control`/`OrderRow` coerce their status fields to enums on construction.
- **FinBT config objects, breaking:** `FinBT(fin_strat, *, cash, costs, constraints, group_column, validate_finite_targets)`. `costs` is a frozen `CostModel(commission, slippage_frac)`; `constraints` is a frozen `ConstraintsConfig` holding the seven former constraint kwargs with their range checks. `simulator.Constraints` is removed; `simulate()` takes `costs`/`constraints`. `BacktestEngine.run_backtest` takes `config: FinBtConfig` instead of `finbt_kwargs`.
- **`finTs(config, market_data, *, classifications, fundamental_data, bar_index_policy)`, breaking:** the 13 load settings (dates, tickers, strict flags, `feature_mode`, `require_history_bars`, `trading_axis_mode`, fundamentals) move into a frozen pydantic `FinTsConfig` (`shunya.data.fints_config`, exported from `shunya`). `FinTsRequest` now subclasses it, adding only `schema_version` and `market_data_provider`. Dates accept `str`/`date`/`Timestamp` and are stored as ISO strings. Removed: the single-string `ticker_list` form, `fundamental_quarterly` and `fundamental_annual_fields` (no callers; annual columns use `fundamental_fields`). HTTP side effects: `fin_ts.start_date > fin_ts.end_date` is now a 422 at validation, and `fin_ts.fundamental_fields` is accepted.
- **`FinStratParams`:** `FinStrat`'s post-alpha settings are validated once into a frozen, hashable `FinStratParams` held as `fs.params`. The constructor keywords are unchanged; the passthrough properties `fs.decay`, `decay_mode`, `decay_window`, `signal_delay`, `neutralization`, `temporal_mode` and `truncation` are removed (breaking: read `fs.params.<name>`). The simulator scan takes `NamedTuple` bars/params/carry and one static `on` flag tuple.
- **`slippage_pct` renamed to `slippage_frac`, breaking:** in `FinBtConfig` (HTTP `finbt.slippage_frac`), the UI and `apply_slippage_to_fill_price`. The value was always a fraction (`0.0002` = 2 bps). Stored jobs that still carry `finbt.slippage_pct` re-validate with the old key ignored, i.e. zero slippage on rerun.
- **Validation fix:** `strict_trading_grid=True` no longer raises `NameError` on a complete grid (a misindented bounds check referenced an undefined variable).
- **FinStrat per-bar API removed, breaking:** `pass_`, `process_raw_scores`, `scores_at`, `scores_from_context`, `context_at`, `panel_at`, `tickers_at`, `group_labels_at`, `reset_pipeline_state`, and the `jit_algorithm` / `panel_columns` / `cross_section_ops` arguments are gone. Use `FinStrat.weights()` (whole-panel `SignalPanel`), `panel_context()` and `group_codes()`. `FinStrat` holds no per-run state. The `panel_columns` FinStrat config field is dropped (stored values are ignored).
- **Live signals:** `shunya.live.signals.sleeve_weights` reads the signal-date row of `FinStrat.weights(tickers=universe)` instead of replaying `pass_` bar by bar.
- **Backtest engine, breaking:** `FinBT` no longer uses backtrader. `run()` feeds `FinStrat.weights()` into a jitted `lax.scan` simulator (`shunya.algorithm.simulator`). Fills are at the next open with capped slippage and percent commission, as before, but in **fractional shares** and with no per-order cash rejection. Equity curves match the backtrader engine to about 1e-7 relative at large cash. A 1,500-bar × 100-ticker backtest went from about 470 s to under 1 s. `FinBT(fin_strat, *, ...)` drops the `fin_ts` argument (it uses `fin_strat.fin_ts`). `FinBTResults.to_dict()` drops `returns_analysis` / `drawdown_analysis` / `sharpe_analysis` and the `analyzer_*` metrics. `BacktraderBacktestEngine` is replaced by `shunya.adapters.finbt_engine.FinBTBacktestEngine`. The `backtrader` dependency is removed.
- **Alpha DSL, breaking:** `AlphaSeries.latest` and `AlphaSeries.__getitem__` are removed, and `ctx.cs.*` now applies to every row and returns a `(time, n_tickers)` `AlphaSeries` instead of the last bar's 1D vector. An alpha must return a `(time, n_tickers)` panel; returning `.latest`-style 1D output raises. `shunya.algorithm.cross_section` works along the last axis (per row, causal). The `ctx.cs` class is renamed `CrossSectionNamespace`.
- **Time-series operators:** `shunya.algorithm.time_series` (`ts.*`) and `logical.trade_when` are jitted JAX kernels (`lax.fori_loop` over window lags / `lax.scan`) instead of numpy loops. Outputs and NaN rules are unchanged, now computed in float32.
- **Backtest results, breaking:** `FinBT.run()` now returns a **`FinBTResults`** (`shunya.algorithm.finbt_results`), and the last one is kept on `FinBT.results`. `results(show=..., include_pre_execution=...)` is replaced by `.to_dict(include_pre_execution=...)` (same keys minus `figure`), `.metrics`, `.equity_curve` and `.plot()`. `FinBTResults` does not hold the cerebro run.
- **Alpha context fields (#6), breaking:** `ctx.adj_volume` is renamed to **`ctx.volume`** (SIP consolidated volume, split-adjusted). Saved alphas that use `ctx.adj_volume` must be edited. New **`ctx.vwap`** (adjusted daily VWAP) and **`ctx.trade_count`** (raw trades per session) come from the tensor bundle; they are NaN where the provider does not report them.
- **`cs.rank` NaN contract (#6):** ranks are computed over finite values only, and NaN inputs map to `0.5`. Previously NaN names got the top rank, and all-NaN warm-up bars received arbitrary ranks.
- **Live feed (#6):** `SHUNYA_ALPACA_BAR_FEED` now defaults to **`sip`**, matching stored backtest bars. The IEX volume deploy warning (`live_strategy_warnings`) and the `warnings` field of deploy responses are removed.

### Added

- **`FinStrat.weights()`** runs the alpha once over the whole panel and the post-alpha pipeline (decay as `lax.scan`, row-wise truncation, neutralization, gross scaling, per-name cap) as one jitted function. It returns a `SignalPanel` of gross-1 target weights per bar, plus the per-bar universe and rebalance mask.
- **SEC companyfacts → `fun.*` (#17):** Timescale **`sec_facts`** (migration `019`), **`shunya-timescale ingest-companyfacts`** (bulk zip / per-CIK), and **`SecCompanyfactsFundamentalProvider`** with filed-date / next-session visibility, `period_start` uniqueness, YTD cash-flow differencing, and first-known vs restatement semantics. Live strategies may use **`fun.*`** when `DATABASE_URL` is set.

- **Hosted architecture and reference:** system [HLD](docs/documentation/system-overview.md), [manual order sequence](docs/documentation/manual-order-sequence.md), and [asynchronous backtest sequence](docs/documentation/backtest-sequence.md). Reference nav adds domain Python pages plus HTTP settings, selected models, and [behavior beyond OpenAPI](docs/reference/http-beyond-openapi.md). `scripts/docstring_coverage.py` checks public `shunya`/`api` symbols and architecture-critical internals. Design-token source links point at GitHub, and `docs/internal/` stays out of the published site so the strict MkDocs build can succeed.

- **API + UI notifications:** **WebSocket** **`/notifications/stream`** (`api.services.notification_hub`, `api.routers.notifications_stream`) sends **`hello`** then **`notification`** JSON (`schema: 1`, `id`, `ts`, `level`, `message`, optional `code` / `title` / `context`); the in-process backtest worker publishes on job failure. The UI opens one socket (reconnect with backoff), shows Mantine notifications (top-right, 10s, close), keeps a capped session history, and lists it from the header bell; **`apiFetch`** HTTP errors are folded into the same client-side list without server broadcast.

- **Notification publishers (CRUD + jobs):** **`api.services.notify_background.schedule_notification`** lets sync routes enqueue **`publish_notification`** via **`BackgroundTasks`**. Backtest lifecycle: **`backtest.queued`** (enqueue), **`backtest.started`** / **`backtest.succeeded`** (worker), existing failure toast; **`backtest.deleted`** and batch-delete summaries. Alpha and universe mutations emit **`alpha.*`** and **`universe.*`** codes; **`PATCH /settings/app`** emits **`settings.app_patched`** with patched key names in **`context`**.

- **Market clock (library + API + UI):** **`shunya.time.market_clock`** exposes US (`America/New_York`) and India (`Asia/Kolkata`) listing-time formatting, **`us_listed_rth_open`**, and **`alpaca_l1_us_equities_stream_allowed`** (aligned with **`SHUNYA_ALPACA_L1_IGNORE_US_RTH`** for dev). **`GET /settings/market-clock`** returns a JSON snapshot. **`/instruments/{symbol}/stream/alpaca-l1`** rejects new sessions outside US regular hours with **`error`** / **`code: us_rth_closed`** unless the ignore flag is set.

- **UI:** header **MarketClockStrip** (US + IN lines) driven by **WebSocket** **`/settings/market-clock/stream`** (server ticks; reconnect with backoff); **Live Data** uses notifications for outside-RTH attempts instead of gating **Connect** from the clock.

### Changed

- **Synthetic backtest benchmark (#25):** without `benchmark_ticker`, every backtest benchmark is the **cap-weighted total return of its own members** (`shunya.data.timescale.benchmark`: previous-session weights from point-in-time SEC `Shares_Outstanding` × close in latest share units, adjusted-close returns). Replaces the Yahoo `^` index tickers (`api/index_catalog.py` removed, `EquityIndexOut.benchmark_ticker` dropped); `/indices` lists every `equity_indexes` row. Universe backtests no longer require `benchmark_ticker`. Result `benchmark` gains `kind` and `label`.

- **Retire Yahoo-era tables (#19):** migration **`020_drop_legacy.sql`** drops `ohlcv_bars`, `ohlcv_symbol_interval_refresh`, `instrument_yfinance_documents`, `fundamentals_{daily,quarterly,annual,field_values}`, `symbol_classifications`, legacy `corporate_actions`, `insider_transactions`, `earnings_dates` and `ingestion_runs`. Readers now use **`alpaca_bars_daily`** (adjusted at read time) and **`sec_facts`**. Removed: CLI `ingest-ohlcv` / `ingest-fundamentals` / `ingest-classifications` (use **`ingest-bars`**, **`update-daily`**, **`ingest-companyfacts`**, **`sync-reference`**); `TimescaleMarketDataProvider`, `TimescaleFundamentalDataProvider`, `TimescaleDailyFundamentalDataProvider`; `attach_fundamentals_daily` and `DAILY_FUNDAMENTAL_FIELDS` (`Shares_Outstanding` is now a regular SEC `fun.*` field); instrument OHLCV writeback, `defer_storage`, `storage_*` response fields and **`GET /instruments/ingestion-runs/{id}`**; tunables `market_data_cache_ttl_days` / `index_ohlcv_backfill_batch_size`. **`SHUNYA_STORED_OHLCV_SOURCE`** → **`SHUNYA_STORED_BAR_FEED`** (`sip` | `iex`). **`GET /data/dashboard`** and **`GET /universes/{id}/return-analytics`** take **`feed`** instead of `interval` / `source`; universe summary reports **`median_market_cap`** (SEC shares × latest close) and **`market_cap_coverage_count`** instead of P/E / beta. Compose bootstrap runs `ingest-bars --scope tradable`.

- **Provider purge (#7):** removed **yfinance**, **Kite**, **Tiingo**, and **Alpha Vantage** from the library (providers, CLI `--insecure-curl` / multi-provider ingest, bootstrap Yahoo scripts, deps `yfinance` / `kiteconnect` / `tiingo` / `curl-cffi`). Market routing and `ingest-ohlcv` are **Alpaca-only**; `DecisionContext.data_source` defaults to **`alpaca_bars`**; Compose bootstrap uses Alpaca ingest; **`SHUNYA_TLS_VERIFY`** remains for Alpaca only (no Compose default of `0`). Docs/CHANGELOG historical mentions of removed vendors are intentional outside `shunya/`.

- **API/UI — Alpaca market data (#8):** instrument detail keeps **Chart & news** only (Live Data later removed in #16) (removed Overview / Financials / Holders / Research / Options and legacy research helpers). Macro strip symbols are **`SPY` / `QQQ` / `IWM` / `GLD`** (no `^VIX`). Health UI drops the legacy vendor field. Search tolerates empty `news` / `nav_links`. Docs: `docs/ui/research.md`, `api/README.md`.

- **Fundamentals:** dropped legacy statement ingest (`ingest-fundamentals`). Use SEC **`ingest-companyfacts`** and `SecCompanyfactsFundamentalProvider`.

- **UI — quant research workstation:** **IDE-style** dark canvas (**`#0D1117`** / panels **`#161B22`**, text **`#E6EDF3`**) in resolver + legacy CSS + Mantine `other.dark*`; sidebar matches panels. **Alpha Studio:** **`Grid` ~7/5** split, **`calc`-based** editor height, **`AlphaSourceEditor`** tab bar (**`alpha_signal.py`**) + **unsaved** badge; **`FinStratConfigForm`** compact **inspector** rows (**`xs`** controls). **Universe risk:** lighter **Recharts** grids, borderless metric **Cards**, PCA tooltip **instant** + **open instrument** link + API note for sector; **empty** sector/industry placeholders with **Add tickers** / **Risk** actions + CSV roadmap copy. **Portfolio:** **Live / Risk** as **subtle** header actions; **compact** blend **`SegmentedControl`**; **dense** virtual ledger; toned **Go live** switch. **Instrument** financials/holders: **right-aligned** numeric columns, **tighter** table spacing. **Backtest results** / **movers** / **watchlist:** numeric **tabular** + **right** alignment where applicable. Docs: [`docs/ui/design-tokens.md`](docs/ui/design-tokens.md) persona + table rules.

- **UI — desk polish (dark, charts, data):** **cool-slate** dark surfaces and lighter borders ([`ui/src/mantine/cssVariablesResolver.ts`](ui/src/mantine/cssVariablesResolver.ts), [`ui/src/mantine/theme.ts`](ui/src/mantine/theme.ts), [`ui/src/theme.css`](ui/src/theme.css), [`ui/src/index.css`](ui/src/index.css)); **JetBrains-first** monospace stack + optional webfont ([`ui/index.html`](ui/index.html), [`ui/src/theme/typography.ts`](ui/src/theme/typography.ts)). **Recharts** line series default to **stepped** (`stepAfter`) instead of **`monotone`** where bucketed/discrete; **MacroStrip** uses a subtle **Area** under the sparkline; **L1** spread/mid chart shows **stepped bid/ask/mid** and a wider mid pane; bid/ask **bubble** chart splits **bid-heavy** vs **ask-heavy** scatters; live panel uses a **7/5 grid** and taller **OFI** strip. **Dashboard:** **`ApiErrorAlert`** outline/compact on macro strip; **HealthMiniCard** compact status row + outline errors. **Universes:** sector/industry empty states use **dashed** frames + **skeleton** silhouettes. **Portfolio** workspace: **live cockpit** as **teal light** fill, **risk** as **gray outline**. **Instrument:** underline-style **Tabs**, **compact** financial/holder number formatting ([`ui/src/lib/formatCompact.ts`](ui/src/lib/formatCompact.ts)). **Execution tracer:** **Grid** layout (progress vs microstructure), smaller **Progress**, larger bid/ask readout, static **demo OFI** strip. Docs: [`docs/ui/design-tokens.md`](docs/ui/design-tokens.md).

- **Market clock delivery:** **`GET /settings/market-clock`** remains for point-in-time reads; live updates use **WebSocket** **`/settings/market-clock/stream`** (**`hello`** then **`tick`** frames, same fields as GET). The UI header subscribes to this stream instead of HTTP polling. In-process subscribers use **`api.services.market_clock_hub.create_market_clock_subscription`** / **`release_market_clock_subscription`**. Tick interval **`SHUNYA_MARKET_CLOCK_TICK_SECONDS`** (default **1**, clamped **0.25–60**); a background task in **`api.main`** lifespan drives the hub alongside the backtest worker.

- **Instrument L1 — US RTH:** when **`us_rth_closed`** is returned on **`/instruments/.../stream/alpaca-l1`**, the API also **`publish_notification`** to **`/notifications/stream`**. The Live Data tab no longer shows a static “market closed” banner or disables **Connect** from the clock; it still warns if **`/settings/market-clock`** fails to load.

- **TLS / HTTP clients:** **`SHUNYA_TLS_VERIFY`** is the single switch for certificate verification on **Alpaca** clients built via **`shunya.integration.alpaca_settings`** (REST and trading WebSocket). **Unset** or **`1`** / **`true`** / **`yes`** / **`on`** verifies certificates. **`0`** / **`false`** / **`no`** / **`off`** disables verification (Alpaca patches `requests` and passes an insecure SSL context to the trading stream).

- **Instrument OHLCV API:** **`GET /instruments/{symbol}/ohlcv`** responses no longer include **`data_source`**; clients should use **`provenance`** (`read_path`, `upstream_source_id`, `route_rule_id`, …). TypeScript types updated accordingly.

- **Instrument live WebSocket:** **`/instruments/{symbol}/stream/alpaca-bars`** no longer streams minute bars; it returns **`error`** with **`code: deprecated_stream`** and **`replacement_path`** to **`/instruments/{symbol}/stream/alpaca-l1`**, then closes. Clients must use **`alpaca-l1`** for IEX BBO quotes and trades.

- **Alpaca L1 WebSocket:** browser sessions are multiplexed onto a **single** shared **`StockDataStream`** per API key per API process (**`api.services.alpaca_l1_feed_hub`**), with **`SHUNYA_ALPACA_L1_MAX_SYMBOLS`** (default **30**) limiting distinct symbols; **`symbol_limit`** error when exceeded. Multiple uvicorn workers or replicas still open **one stream per process** each unless coordinated externally.

- **FinTs market data:** **`resolve_market_data_provider`** delegates to **`shunya.data.market_data.fints_bridge`** so eligibility matches **`resolve_market_route`** before choosing **`TimescaleAlpacaProvider`** / **`AlpacaHistoricalMarketDataProvider`**. **`resolve_market_route`** accepts **`timescale`** as a FinTs-oriented mode (stored Alpaca upstream in Timescale).

- **UI routing:** **`/`** is a **static landing page** (Matrix-style marketing, no app shell, no API calls from that screen). The research **dashboard** moved to **`/dashboard`** with sidebar label **Dashboard**, command palette entry, and header brand link targeting the desk. Docs: `docs/ui/overview.md`, `docs/ui/research.md`, `docs/ui/keyboard-shortcuts.md`.

- **UI — Data summary (`/data`):** replaced per-ticker coverage heatmap and instruments table with a **missing-coverage pie** (inverted completeness, top ten tickers in the legend); **risk vs log total return** scatter uses **`log_return_pct`** from the API, with **1st–99th percentile winsorization** on each axis for display (tooltips keep raw vol and log return). Docs: `docs/ui/research.md`, `docs/reference/http-api-package.md`.

- **Docker Compose:** the **`api`** service is **image-based** (no bind-mount + runtime **`uv sync`**); **`docker compose up`** builds and runs **TimescaleDB**, a one-shot **`bootstrap`** job, **`api`**, and **`UI`** (see `docs/quickstart.md`). Repo-root **`.env`** is passed into **`api`** via **`env_file`** (**`required: true`**); inline **`DATABASE_URL`** still overrides `.env` so the DB host stays **`timescaledb`** inside the network.
- **Onboarding:** new [Quickstart](https://kaushikdey647.github.io/shunya/quickstart/) doc (`docs/quickstart.md`) with paths for library-only, `./scripts/local-dev-all.sh`, and Docker Compose; MkDocs nav + docs home map row; README “above the fold” bullets and bootstrap copy; aligned “worker” wording with the in-process backtest loop in `api/main.py` across how-to and HTTP API docs; `docker-compose.yml` comment clarifying no separate worker container.
- **READMEs:** root `README.md` and `ui/README.md` trimmed to a short intro, quickstart, single documentation-site link, contributing, and license; detailed material moved to the published docs site.
- **GitHub Pages:** the published site must use **GitHub Actions** (MkDocs `site/` artifact). **Deploy from a branch** runs **Jekyll** on Markdown and drops the Material **sidebar**; the workflow adds **`site/.nojekyll`**. Step-by-step and recovery: **`docs/how-to/documentation-site-github-pages.md`**.
- **`scripts/local-dev-all.sh`:** optional **`--seed-alphas`** (runs `bootstrap_example_alphas.py` after migrate) and **`--help`**.
- **`scripts/bootstrap_example_alphas.py`:** **`--database-url`** for explicit Postgres URL (sets `DATABASE_URL` before API repository imports).
- **Packaging:** the **`api`** package is included in the **`shunya-py`** wheel (`pyproject.toml` → **`[tool.hatch.build.targets.wheel]`** `packages = ["shunya", "api"]`). The **`[api]`** optional extra still installs FastAPI, uvicorn, and related **runtime** libraries required to run **`uvicorn api.main:app`**.

- **UI:** backtest index empty-state hint points at Compose / `shunya-timescale` Alpaca ingest rather than removed bootstrap scripts.
- MkDocs math: load **MathJax** via `extra_javascript` and `docs/javascripts/mathjax.js` so **Arithmatex** `\(…\)` / `\[…\]` renders (previously only the extension was enabled).
- MathJax config: use **`ignoreHtmlClass: ".*"`** (per PyMdown Arithmatex docs); **`".*|"`** breaks scanning so TeX stayed visible.
- MkDocs Mermaid: register **`pymdownx.superfences` → `custom_fences` → `mermaid2.fence_mermaid_custom`** so ` ```mermaid ` blocks are not converted to generic Pygments code fences (which prevented **mkdocs-mermaid2** from running).

### Fixed

- **Alpaca data 401 with paper keys:** `build_stock_historical_data_client` no longer targets the sandbox data host (`sandbox=settings.paper`), which rejected paper keys with an nginx 401 (market snapshot, `AlpacaDailyProvider`). Removes the `replace(paper=False)` workaround in `alpaca_clients`.
- **`sync-reference` crash on new exchanges (`TXSE`):** `/v2/assets` is read as raw JSON instead of through alpaca-py's closed `Exchange` enum.
- **UI — Trade account:** Alpaca-backed queries use an **applied** token only (separate draft input + **Apply token**); React Query no longer refetches on every keystroke or spams notifications.

- **Alpaca L1 hub:** Alpaca **control-stream** messages with **`T: error`** (previously only **`log.error`** in `alpaca-py`) are forwarded to every attached browser as **`error`** with **`code: alpaca_upstream`**. **`T: subscription`** acks are forwarded as **`type: subscription`** with a JSON-safe **`alpaca`** payload. **`ShunyaL1StockDataStream`** overrides **`_dispatch`** to invoke the hub hook before the default handler; **`INFO`** logs when the shared market-data WebSocket is up (**`endpoint=…`**) and on the **first** quote or trade fanout.

- **Alpaca L1 hub:** fatal Alpaca market-data errors (**connection limit exceeded**, **insufficient subscription**) no longer spin a tight reconnect loop in `alpaca-py`; the shared stream exits and browsers receive **`error`** / **`code: alpaca_market_data_stopped`**. **`build_stock_data_stream(..., stream_cls=...)`** injects **`ShunyaL1StockDataStream`**. Subscribe/unsubscribe while the stream is live runs in **`asyncio.to_thread`** so **`run_coroutine_threadsafe(...).result()`** never blocks the uvicorn event loop; **`detach`** yields before Alpaca unsubscribe so a quick re-attach for the same symbol is not torn down by mistake. After teardown, opening a **new** shared Alpaca session waits **`SHUNYA_ALPACA_L1_RECONNECT_COOLDOWN_SEC`** (default **5**; **`0`** in hub unit tests) so Alpaca can release the prior TCP slot; extra browser tabs joining an **already live** stream are not delayed by that wait.

- **UI — Live Data:** IEX L1 mid/spread **lightweight-charts** panes no longer throw **`Value is null`** (black screen) when multiple quotes share the same **UTCTimestamp** after second-level time bucketing; charts dedupe to one sample per UTC second and validate finite BBO fields before ingest.

### Deprecated

- **`YFINANCE_TLS_VERIFY`** — replaced by **`SHUNYA_TLS_VERIFY`** for yfinance and Alpaca together; it is no longer read.

### Removed

- **Price-linked `fun.*` stubs (#29):** `Free_Cash_Flow_Yield` and `Price_To_Earnings` from `FUNDAMENTAL_FIELDS`, the Alpha Studio catalog / stubs, and fundamentals docs (they were always NaN; derive from `fun.*` × `ctx.close` in the alpha).
- **Unused order and risk layers, breaking:** `shunya.algorithm.orders` (`OrderBuilder`, `OrderSpec`, `OrderType`, `OrderVariety`, `RiskPolicy`, `ExecutionAdapter`, `OpenOrderView`), `order_manager` (`OrderManager`, `ManagedOrderBatch`) and `execution` (`AlpacaExecutionAdapter`, `ExecutionReport`, `OrderAttempt`); the live runner submits through `shunya.live.broker`. `PortfolioRiskEngine.vet` keeps only the checks the live runner uses (gross fraction, single-name fraction, buying power) and drops the `prices` argument; removed `RiskEngineState`, `register_execution_feedback`, `DrawdownSentinel`, `ShortabilityMode`, volatility targeting, the CVXPY QP, sector/turnover/ADV/shortability/fat-finger checks, `max_gross_book_usd`, `cvxpy_available`, `ledoit_wolf_available` and the `risk` extra (cvxpy, osqp, scikit-learn). `OrderSide` is still exported (from `shunya.enums`).
- **Strategy blending:** `PortfolioManager`, `AlphaBlendPortfolioManager`, `PortfolioConstructionService` and their configs, registry, ledger and Sharpe tracker are removed from `shunya.algorithm.portfolio_manager`, along with `combine_weighted_targets`, `inverse_vol_weights` and `mark_to_market_strategy_pnl_usd`. The live book keeps `sum_target_maps` / `allocate_proportional_by_request`.
- **Realtime stack (#16):** Alpaca L1 / market-clock / notifications **WebSockets**, trade-desk & OMS/EMS (`shunya/oms`, `shunya/ems`, blotter UI, paper desk), OMS Alembic revisions, and algorithm-facing intraday session isolation. Kept daily **`shunya-live tick`**, live bridge REST, **`GET /settings/market-clock`**, and client-side Mantine toasts (`publish_notification` is a no-op).
- `shunya.streaming` (Alpaca-oriented websocket helpers, micro-bars, rectangular snapshots).
- `StreamingRunner`, `StreamingContextBuilder`, and `StreamingDecision`.
- `FinTrade` (`shunya/algorithm/fintrade.py`).
- `tests/test_streaming_pipeline.py` and `tests/test_fintrade.py`.
- **Instrument live minute bars over WebSocket:** **`/instruments/{symbol}/stream/alpaca-bars`** (superseded then removed with L1 in #16).

### Added

- **Instrument Alpaca L1 (IEX):** **`WebSocket /instruments/{symbol}/stream/alpaca-l1`** when **`SHUNYA_API_ALPACA_ENABLED`** and Alpaca keys are configured — **`StockDataStream`** **IEX** **`subscribe_quotes`** + **`subscribe_trades`**, plus trade correction/cancel forwarding; JSON via **`api.services.alpaca_l1_payload`**, router **`api.routers.instrument_l1_stream`**, process-wide multiplexing in **`api.services.alpaca_l1_feed_hub`** (one Alpaca TCP session per key per API process; **`SHUNYA_ALPACA_L1_MAX_SYMBOLS`** default 30). UI **Live Data** tab uses **`LiveL1Provider`**, ring buffers, stepped mid/spread (lightweight-charts **`LineType.WithSteps`**), Recharts bubble + histogram, tape. Stocks and ETFs only.

- **Market data routing:** `shunya.data.market_data` (pure `resolve_market_route` + `MarketRouteDecision`), `shunya.data.market_router.try_timescale_then_live_ohlcv`, explicit Alpaca **`StockBarsRequest.feed`** (`SHUNYA_ALPACA_BAR_FEED` / `bar_feed_upstream`), **`GET /instruments/{symbol}/ohlcv?route=`**, **`provenance`** on instrument OHLCV and market snapshot rows, FinTs **`market_data_provider`** **`alpaca`** / **`best_effort`**, **`FinTsRequest.schema_version`**, migration **`016_ohlcv_bars_metadata.sql`**, **`STORED_OHLCV_DEFAULT_UPSTREAM_ID`** for stored Yahoo **`ohlcv_bars.source`**, and **`shunya.integration.yahoo_public.YahooPublicAdapter`** for non-router Yahoo HTTP reads. Doc: **`docs/market_data_routing.md`**.

- **Docker Compose / bootstrap:** one-shot **`bootstrap`** runs **`migrate`**, **`docker/compose_bootstrap_probe.py`**, then **`scripts/gapfill_sp100_universe_metadata.py`** when OHLCV is already present, or **`scripts/bootstrap_sp100_timescale.py --skip-migrate`**, **`bootstrap_example_alphas.py`**, **`bootstrap_ts_data.py`**, and **`gapfill_sp100_universe_metadata.py`** on a fresh/partial DB. **`api`** **`depends_on`** **`bootstrap`** (**`service_completed_successfully`**). Probe: **`SHUNYA_COMPOSE_BOOTSTRAP_MIN_SP100_BARS`**. **`Dockerfile`** copies **`scripts/`** and **`examples/`**. Docs: **`docs/data_timescale.md`**, **`docs/how-to/bootstrap-scripts.md`**.

- **Scripts:** **`scripts/gapfill_sp100_universe_metadata.py`** — Yahoo backfill for **`symbol_classifications`** + **`fundamentals_daily`** on SP100 members (saved universe overview); skips when counts show no gaps unless **`--force`**.
- **`scripts/diag_alpaca_l1_ws.py`** — CLI WebSocket client for **`/instruments/{symbol}/stream/alpaca-l1`** (prints `hello`, `quote`, `subscription`, `error`, …). See **`docs/reference/http-api-package.md`**.

- **Docker full stack:** repo-root **`Dockerfile`** (FastAPI + `shunya` via **`uv sync --frozen`** with **`api`** and **`timescale`** extras), **`docker/api-entrypoint.sh`** (optional **`RUN_MIGRATIONS=1`** → **`shunya-timescale migrate`** before uvicorn), **`docker/compose-bootstrap.sh`** + **`docker/compose_bootstrap_probe.py`**, **`ui/Dockerfile`** (Vite build + **nginx** proxying **`/api/`** to the **`api`** service), **`.dockerignore`** files, and **`docker-compose.yml`** services **`timescaledb`**, **`bootstrap`**, **`api`**, **`ui`** (UI on host port **8080**, API on **8000**). **`ui/vite.config.ts`** reads **`API_PROXY_TARGET`** for the dev proxy (defaults to **`http://127.0.0.1:8000`**) so a future Vite-in-container setup can target **`http://api:8000`**.

- **API:** **`log_return_pct`** on **`TickerRiskRow`** (and dashboard ticker rows): log total return over the window as **`100 * ln(c_last / c_first)`** when both endpoint closes are strictly positive and finite; otherwise **`null`**. Computed in **`api.risk_metrics.per_bar_return_stats_with_ppy`** and returned from **`POST /data`** and **`GET /data/dashboard`**.

- **UI (keyboard):** **⇧Space** focuses ticker search (replaces ⌘Space for macOS Spotlight compatibility); **⇧↑⇧↓** cycles primary sidebar routes and moves highlights in the command palette, ticker list, and data tables (skipped in modals / inputs / Monaco where applicable); **⌘/Ctrl+Enter** on tables and Alpha Studio **Run backtest**. User doc: `docs/ui/keyboard-shortcuts.md` (MkDocs **Web application** nav). Details in `ui/CHANGELOG.md`.

- **API + UI:** **`GET /universes/{id}/return-analytics`** — Timescale daily OHLCV panel for members: simple and log return **correlation matrices**, **cross-sectional volatility** time series, **PCA** (variance share, PC1 scores, PC1–PC2 loadings scatter), and **HHI / CR5 / CR10** from latest market-cap weights (equal-weight fallback). Universe detail page adds **Risk & structure** tab (period 1y / 2y / 5y).

- **Timescale:** migration **`015_api_universe_sp100.sql`** seeds saved universe **`SP100`** in **`api_universes`** and fills **`api_universe_members`** from **`symbol_index_membership`** where **`index_code = 'SP100'`** (idempotent). Run **`sync-index-memberships`** before or after migrate so membership rows exist; re-run **`migrate`** after sync to attach constituents.

- **Documentation:** [Documentation site & GitHub Pages](https://kaushikdey647.github.io/shunya/how-to/documentation-site-github-pages/) (`docs/how-to/documentation-site-github-pages.md`) — local **`mkdocs`** commands, why the **Material sidebar disappears** when Pages is set to **Deploy from a branch**, and that **GitHub Actions** + the **`Deploy documentation`** workflow (with **`site/.nojekyll`**) is required. Linked from [Install](https://kaushikdey647.github.io/shunya/install/) and the docs home map; MkDocs nav entry under How-to guides.
- **Documentation:** [Reference → HTTP API (overview + `api.main`)](https://kaushikdey647.github.io/shunya/reference/http-api-package/) — merged former top-level **`docs/http-api.md`** into **Reference** (includes [**universe return analytics**](https://kaushikdey647.github.io/shunya/reference/http-api-package/#universe-return-analytics)); added **mkdocstrings** [`api.main`](https://kaushikdey647.github.io/shunya/reference/api-library/) page. **`api`** is included in the **`shunya-py`** wheel (`hatch` `packages`). Docs CI uses **`uv sync --group docs --extra api`**. Cross-links updated across how-tos and UI docs; [Studio → Risk & structure](https://kaushikdey647.github.io/shunya/ui/studio/#risk-structure-tab) documents the tab.
- **Documentation:** embed UI screenshots from `docs/*.png` in the root and `ui/` READMEs, [Web application overview](docs/ui/overview.md), [Research](docs/ui/research.md), [Studio](docs/ui/studio.md), [Trade](docs/ui/trade.md), [Backtest from the web UI](docs/how-to/backtest-from-ui.md), and [Execution: OMS, EMS](docs/documentation/oms-ems.md).
- **Custom universes (Timescale + API + UI):** migration **`014_api_universes.sql`** (`api_universes`, `api_universe_members`, `api_alphas.default_universe_id`); **`/universes`** CRUD, members, flat tickers, summary analytics; **`POST /backtests`** supports **`universe_id`** + **`benchmark_ticker`** (mutually exclusive with **`index_code`**); job list exposes **`universe_id`**; yfinance OHLCV backfill treats index and saved-universe jobs the same; **`POST /trade/paper/cycle`** accepts optional **`universe_resolution_note`** echoed in **`messages`**.
- **Documentation site:** split **Concepts** (quant finance + how it maps to Shunya) vs **Documentation** (code, types, APIs); new pages under `docs/concepts/` and `docs/documentation/`; MkDocs **Mermaid** via `mkdocs-mermaid2-plugin` with vendored `docs/javascripts/mermaid.min.js` for strict/offline-friendly builds; **MathJax** via `pymdownx.arithmatex` and `theme.features: content.math.mathjax`.
- **`scripts/local-dev-all.sh`** — single entrypoint for local dev: prerequisite checks, root **`.env`** bootstrap, Docker **TimescaleDB**, **`uv sync`**, **`shunya-timescale migrate`**, API + Vite UI (see [Local development: API, worker, and UI](docs/how-to/local-dev-api-ui.md)).
- **OMS / EMS (institutional execution split):**
  - `shunya/oms` — share-based reconciliation (`required_delta_shares`), `ParentOrder` FSM via `transitions`, `InMemoryLedger`, `InstitutionalOMS`, Alpaca trade stream bridge (`AlpacaOMSTradeStream`), REST position snapshot (`rest_snapshot`), SQLAlchemy persistence (`shunya/oms/db`), Alembic migration `001_oms_tables`, and `risk_bridge` helpers for `PortfolioRiskEngine` outputs.
  - `shunya/ems` — `BrokerGateway` / `AlpacaBrokerGateway`, TWAP/VWAP schedulers (`twap_slice_quantities`, `vwap_slice_quantities`, optional `smooth_volume_profile_jax`), micro-pricing (`limit_price_for_child`), child `client_order_id` scheme (`child_client_order_id`), and async `EMSParentRunner` (limit submit, timeout, cancel, urgency escalation).
  - Tests: `tests/test_oms.py`, `tests/test_ems.py`, optional Docker `tests/test_oms_db.py`.
- **Pre-trade risk:** `shunya/algorithm/risk_engine.py` — `PortfolioRiskEngine`, `RiskVetConfig` / `RiskVetResult`, `RiskEngineState`, `DrawdownSentinel`, `ShortabilityMode`, optional Ledoit–Wolf / CVXPY integration when the **`[risk]`** extra is installed (`pip install "shunya-py[risk]"` or `uv sync --extra risk`).
- Repo-root **Alembic** layout (`alembic.ini`, `alembic/env.py`, `alembic/versions/001_oms_tables.py`) for OMS SQL migrations alongside existing Timescale CLI migrations.
- Dependencies: `transitions`, `sqlalchemy`; dev: `alembic`, `psycopg[binary]`.
- `PortfolioConstructionService`, `PortfolioConstructionResult`, `TargetBlendConfig`, `AlphaBlendConfig`, `BlendModeKind`, `TickerUniversePolicy`, `StrategyReturnFeed`, and `mark_to_market_strategy_pnl_usd` in `shunya/algorithm/portfolio_manager.py`. Alpha-blend **correlation dampening** applies a **capital haircut** to the master (`active_capital`) instead of renormalizing convictions (previous `z` scaling was a no-op). `PortfolioManager` / `AlphaBlendPortfolioManager` delegate to the shared service; they join `RollingSharpeTracker`, `combine_weighted_targets`, `sum_target_maps`, and `PORTFOLIO_PERF_KEY` in the same module.
- `tests/test_portfolio_manager.py`.
- Broker-neutral open-order snapshot surface:
  - `OpenOrderView`
  - `ExecutionAdapter.list_open_orders()`
  - `AlpacaExecutionAdapter.list_open_orders()`
  - `KiteExecutionAdapter.list_open_orders()`
- Context-based alpha authoring API in `shunya.algorithm.alpha_context`:
  - `AlphaContext` with canonical series fields (`open`, `high`, `low`, `close`, `adj_volume`)
  - `AlphaSeries` wrapper for history tensors
  - namespaced operators via `ctx.ts.*` and `ctx.cs.*`
- New example alpha package under `examples/alphas`:
  - `sma_ratio_50`
  - `mean_reversion_5`
  - `breakout_20`
- New research notebook `examples/alpha_benchmark_oex.ipynb` to compare example alpha returns/correlations/metrics against `^OEX` and against each other.
- `BarIndexPolicy` and `default_bar_index_policy()`: market data indices default to **America/New_York** (session-stable intraday labels across US DST), with optional `timezone`, `naive`, and `daily_anchor` (`"timezone"` vs legacy `"utc"` for daily-like bars).
- `finTs(..., bar_index_policy=...)`, `finTs.bar_index_policy`, and `MarketDataProvider.download(..., bar_index_policy=...)`.
- `bounds_for_validation()` for timezone-consistent `start_date` / `end_date` windows.
- Trading-time axis primitives in `shunya.data.timeframes`:
  - `build_trading_calendar(...)` for canonical US-equities bar grids across minute/hour/day cadences.
  - `timestamp_is_on_trading_grid(...)` and `trading_time_distance(...)` for grid membership and trading-time deltas.
- **BRAIN-style pipeline parity (math + data hygiene):**
  - `finTs.align_universe(...)` — intersect trading calendars, drop or raise on incomplete tickers, dense `(Ticker, Date)` reindex; returns `PanelAlignReport`; sets `_aligned_calendar`.
  - `finTs.get_trading_calendar()` / `finTs.execution_lag_calendar_date(..., lag=)` — calendar-aware **Delay1**-style lag.
  - `PanelAlignReport` (exported from `shunya` / `shunya.data`).
  - `FinStrat`: `decay_mode` (`"ema"` or `"linear"`), `decay_window`, `signal_delay`, `nan_policy`, `panel_date_for_execution()`, linear decay on raw scores.
  - `FinBT`: OHLCV feeds reindexed to a shared calendar; `validate_finite_targets` (default on).
- `cross_section`: finite-safe `neutralize_market` / `neutralize_groups` / `winsorize`; `rank` sorts non-finite last.
- Notebook examples: `vwap_close_rank_backtest_yfinance.ipynb` and `vwap_close_rank_backtest.ipynb` call `align_universe` after `finTs(...)`.
- yfinance-based classification mapping for `Sector`, `Industry`, and `SubIndustry` with deterministic fallback labels.
- New `finTs` controls:
  - `classifications=...`
  - `attach_yfinance_classifications=True`
- Group defaults and validation improvements for neutralization paths in backtest/trading flows.
- Paper-safe execution status observation fields in `OrderAttempt` / `ExecutionReport`:
  - initial/final status
  - fill quantity and average fill price
  - status polling errors
- Optional sector gross cap enforcement in shared target helpers and integration in `FinBT`.
- Session-aware decision-time guardrails:
  - weekend and future-date checks
  - strict same-session option
  - staleness warnings
- Data QA diagnostics in `finTs`:
  - duplicate row detection
  - missing ticker/date coverage checks
  - stale panel checks
  - invalid OHLCV row checks
- New `finTs` controls:
  - `trading_axis_mode` (`"observed"` or `"canonical"`) for calendar/lag helpers.
  - `strict_trading_grid` for off-grid/holey timestamp validation when strict loading is enabled.
- Richer backtest analytics:
  - turnover history and summary metrics
  - concentration metrics
  - group exposure snapshots
- Reconciliation loop and remediation hooks in live/paper trading:
  - `warn_only`
  - `retry_once`
  - `cancel_and_retarget`
- Additional shared constraints:
  - group net caps
  - turnover budget enforcement
  - ADV participation caps
- New documentation:
  - `CONTRIBUTING.md` (contributor guide; previously `CONTRIBUTION.md`)
  - expanded `README.md` sections for controls, diagnostics, and roadmap status

### Changed

- **Breaking:** removed `FinTrade`, the entire `shunya.streaming` package, `StreamingRunner`, and related public exports; use `PortfolioManager` plus `AlpacaExecutionAdapter` / `OrderManager` from your own scheduler.
- `FinStrat` now exposes reusable seams for non-`finTs` runners:
  - `scores_from_context(ctx)`
  - `process_raw_scores(raw_scores, capital, ...)`
- `README.md` documents portfolio construction and explicitly calls out removed streaming / `FinTrade` orchestration.
- **Breaking:** `FinStrat` now executes context-style alpha callables (`algorithm(ctx)`), replacing legacy panel-index authoring (`algorithm(panel)` / `IX_*` flow).
- `FinBT` routes signal execution through context-based alpha evaluation while preserving downstream sizing/neutralization controls.
- **Breaking:** `normalize_history_index` and bundled providers align Yahoo/Alpaca timestamps to `BarIndexPolicy` (default **America/New_York**), not forced UTC-naive. Use `BarIndexPolicy(timezone="UTC")` and `daily_anchor="utc"` to recover older daily-like alignment.
- `validate_core_ohlcv_coverage(..., bar_index_policy=...)` interprets coverage windows in the policy timezone for intraday and daily-like bars.
- **Breaking:** The installable Python package is published on PyPI as **`shunya-py`** (the name `shunya` was already registered by another project). Import the library as **`shunya`** (`from shunya import finTs`, etc.), not `src`.
- `FinStrat.__init__` includes `decay_mode`, `decay_window`, `signal_delay`, `nan_policy`; temporal smoothing requires `tickers` in `pass_` when EMA or multi-day linear decay is active.
- `FinStrat` adds `temporal_mode` (`"bar_step"` or `"elapsed_trading_time"`). Elapsed mode advances decay by trading-time gaps rather than one-step-per-observed-bar.
- `FinStrat.pass_` accepts optional `execution_date`; `FinBT` passes execution timestamps for trading-time-aware decay.
- `FinStrat.panel_at` / `group_labels_at` respect `signal_delay` (execution date → lagged panel date on `get_trading_calendar()`).
- `FinBT._ohlcv_frames` uses `finTs._aligned_calendar` or the intersection of per-ticker indices.
- Public exports updated in `shunya/__init__.py` and `shunya/algorithm/__init__.py` (`PanelAlignReport`, helpers, diagnostics types).

### Documentation

- **Web UI install:** documented **`ui/`** setup (**Node.js 20+**, **`npm ci`**, **`npm run dev`**) in `docs/install.md`, root `README.md` (Requirements), `api/README.md` (under Install), `docs/how-to/local-dev-api-ui.md` (prerequisites + section title), and `docs/ui/overview.md`; `docs/index.md` install row now mentions the web UI.

### Testing

- Added tests:
  - `tests/test_risk_engine.py`
  - `tests/test_portfolio_manager.py`
  - `tests/test_fints_classification.py`
  - `tests/test_data_qa.py`
  - `tests/test_execution_adapter.py`
  - `tests/test_constraints.py`
  - `tests/test_integration_rebalance.py`
  - `tests/test_panel_align.py`
  - `tests/test_brain_pipeline.py`
  - `tests/test_timeframes.py`
  - `tests/test_fints_validation.py`
  - `tests/test_providers.py`
- Expanded tests:
  - `tests/test_decision.py`
  - `tests/test_finbt.py`
  - `tests/test_finstrat.py`
  - `tests/test_targets.py`
  - `tests/test_execution_adapter.py`
  - `tests/test_kite_execution.py`
- Added trading-time coverage:
  - canonical calendar generation and weekend gap handling
  - strict trading-grid validation on off-grid timestamps
  - elapsed-trading-time decay weighting vs bar-step mode
  - intraday lag parity checks across minute/hour bars

### Not Yet Implemented

- No in-repo websocket market-data client; refresh panels or marks on your own schedule.
- `OrderManager` remains an in-memory helper for open-order snapshots unless you mirror it externally; OMS **parent/child** rows are optional via SQLAlchemy + Alembic when you provide `DATABASE_URL` and run migrations — there is still no turnkey multi-process event bus or hosted OMS service in this repository.
