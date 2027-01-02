# Reliability & accuracy roadmap

Engineering backlog for **trustworthy backtests** and **broker-faithful execution** on the Alpaca-centric path (see `shunya/integration/alpaca_settings.py`, `shunya/algorithm/finbt.py`, `shunya/live/`). Treat items as candidates to prioritize; link PRs when started.

---

## Principles

- **Parity**: Every assumption used in backtest (timing, prices, costs, constraints) should be traceable to a documented rule or a broker/API contract.
- **Evidence**: Prefer paper → small-live checks, reconciliation diffs, and golden tests over “feels right.”
- **Single source of truth**: Account, positions, and open orders should reconcile to Alpaca (or be explicitly marked stale with reason).

---

## Backtest fidelity (`FinBT`, `FinStrat`, `FinTs`)

- [x] **Document the simulation contract** — done for `open` mode in `docs/concepts/strategy-and-backtest.md` (targets sized at T's close, fills at T+1 open, fractional, no cash rejection, last-bar orders never fill). Extend with `close` mode alongside #12: `open` = signal on T's full bar, fill at T+1 open; `close` = signal on T's pre-close bar, fill at T's close ([#10](https://github.com/Kaushikdey647/shunya/issues/10), [#12](https://github.com/Kaushikdey647/shunya/issues/12)).
- [x] **Execution-mode contract** ([#10](https://github.com/Kaushikdey647/shunya/issues/10)) — done: `FinStratParams.execution_mode` (`open`/`close`), in the API, UI and strategy versions.
- [x] **Mode-aware fills in `FinBT`** ([#12](https://github.com/Kaushikdey647/shunya/issues/12)) — done: `close` alphas see pre-close bars and fill at the official close of the same session.
- [x] **Align default costs with Alpaca** — done: no commission, dated SEC and FINRA fees (`regulatory_fees.py`), `ALPACA_COST_MODEL` as API default.
- [x] **Slippage model** — done: fixed bps plus square-root impact in `CostModel`; every API result has a `cost_sensitivity` table.
- [x] **Price basis** — done: documented per mode in `docs/concepts/strategy-and-backtest.md` and `docs/reference/data-sources.md`.
- [x] **Corporate actions** — documented: raw bars + Alpaca corporate actions stored, prices adjusted at read time (`docs/how-to/load-market-data.md`, `docs/concepts/data-model.md`).
- [x] **Constraint semantics** — live applies stored `ConstraintsConfig` per sleeve (`apply_constraints_config`); dict helpers ↔ JAX remain golden-tested. Edge cases (empty universe / single name) still thin.
- [x] **Determinism** — done: `run_info` in each result records library versions, code revision and data state.
- [x] **Point-in-time universe over a full run** — done: `"tier"` in `BACKTEST` (`monthly_members`).
- [ ] **Live trading on a tier** — a tier backtest re-picks its members monthly, but a live book trades a fixed universe (`shunya/live/runner.py`). Refresh a book's members from `tier_members` on the first session of a month.
- [x] **Benchmark path** — done: benchmark is aligned to the strategy's equity index.

---

## Live & paper execution accuracy (`shunya/live/`, `alpaca-py` REST)

- [x] **Order idempotency** — deterministic `client_order_id(book, session, symbol)` (`shunya/live/runner.py`) and an idempotent `tick`, so re-runs and restarts don't double-submit. Add the execution mode to the id with CLS ([#13](https://github.com/Kaushikdey647/shunya/issues/13)).
- [x] **CLS (market-on-close) path** ([#13](https://github.com/Kaushikdey647/shunya/issues/13)) — done: netted per mode, submitted 15:45:10–15:49 ET. See the paper checks below.
- [x] **Single-name cap scales the whole book** — done: only the names above the cap are cut.
- [x] **Partial fills & cancels** — done: tested in `tests/test_live/test_runner.py`; confirmed on paper (3 of 23 OPG orders filled, 20 expired, ledger consistent).
- [x] **Fractional vs whole shares** — done: live rounds to whole shares because the auctions require it; backtests stay fractional (documented).
- [x] **Buying power & PDT** — done: reject reasons are stored per order; targets are scaled to buying power before submit.
- [x] **Clock & timezone** — done: DST, half-day and holiday windows tested for both modes.

---

## Reconciliation & observability

- [x] **Startup reconciliation** — `reconcile_book` records fills after the open and verifies sleeve ledgers sum to Alpaca positions; `shunya-live status` reports ledger drift.
- [x] **Periodic reconcile job** — done: `shunya-live run` compares ledgers with Alpaca positions and alerts on drift.
- [x] **Structured execution audit log** — done: `GET /live/runs/{id}` returns targets, orders and fills of a run.
- [x] **Metrics** — done: fill rate, rejections and slippage in the run detail and on the Live page.
- [x] **Alerting hooks** — done: `SHUNYA_LIVE_ALERT_URL` (errors, halts, drift) and `SHUNYA_LIVE_HEARTBEAT_URL` (missed ticks).

---

## Market data accuracy (routing, bars)

- [x] **Provenance everywhere** — done: OHLCV, snapshot and movers responses carry `provenance`.
- [x] **Backtest data vs live data** — done: `docs/reference/data-sources.md`; the runner reads the same rows as backtests.
- [x] **Close-mode dataset** ([#11](https://github.com/Kaushikdey647/shunya/issues/11)) — done: `alpaca_bars_preclose`: bars up to 30 minutes before the close, readable 15 minutes before it.
- [x] **Price-linked `fun.*` stubs** ([#29](https://github.com/Kaushikdey647/shunya/issues/29)) — `Free_Cash_Flow_Yield` / `Price_To_Earnings` removed from `FUNDAMENTAL_FIELDS`, UI catalog and stubs (were always NaN; never computed).
- [x] **Index catalog US-only + survivorship caveat** ([#30](https://github.com/Kaushikdey647/shunya/issues/30)) — sync/seed keep DOWJONES/NASDAQ100/SP100/SP500/SP600; Alembic `0002` drops non-US rows; UI + docs warn memberships are current, not point-in-time.

---

## Testing & validation

- [x] **Golden backtest** — `tests/test_golden_backtest.py` pins FinStrat+FinBT metrics on a fixed synthetic panel (also counted under G / [#41](https://github.com/Kaushikdey647/shunya/issues/41)).
- [ ] **Paper soak tests** — `shunya-live run` on a paper book is the soak. The local Docker stack runs it since 2027-01-01. Open: let it run for several weeks and compare fills and slippage with the backtest ([#15](https://github.com/Kaushikdey647/shunya/issues/15)).
- [x] **Mock Alpaca** — done: partial, expired, rejected and cancelled auction orders in `tests/test_live`.
- [x] **Property or fuzz tests** — weight sum / gross-net in `tests/test_finstrat.py`; vector↔dict constraint helper parity in `tests/test_constraints.py` (also under G / [#41](https://github.com/Kaushikdey647/shunya/issues/41)).

---

## API & worker reliability

- [x] **Backtest job idempotency** — done: queueing an identical queued or running job returns the existing one.
- [x] **Timeouts** — done: each job runs in its own process and is killed after `backtest_timeout_seconds`.
- [x] **Serialization limits** — done: metrics use the full run; the effect on histories is documented in `docs/how-to/backtest-from-ui.md`.

---

## Documentation & runbooks

- [x] **“Truth table” doc** — done: `docs/reference/data-sources.md`.
- [ ] **Railway crons + runbook** ([#14](https://github.com/Kaushikdey647/shunya/issues/14)) — `deploy/railway/live-scheduler.toml` (always-on `shunya-live run`, which also ingests bars) and the runbook exist. Not needed for local use: `docker compose up -d` runs the same scheduler. Open only if hosting is wanted: a Postgres service with TimescaleDB on Railway, and one real deployment.
- [x] **Config reference** — `docs/reference/configuration.md` (Alpaca keys, paper flag, bar feed/adjustment, `SHUNYA_TLS_VERIFY`, API settings).

---

## Research ↔ execution bridge (optional but high leverage)

- [x] **Declared handoff format** — done: decided: the frozen strategy version (source, config, constraints, tickers) is the contract. The runner recomputes targets from it, so stale target files cannot be traded.
- [x] **Pre-trade checks** — done: live and backtest share `ConstraintsConfig` (`shunya.algorithm.targets`); `PortfolioRiskEngine` adds account limits that a backtest does not have.

---

## Scenario backtests ([#18](https://github.com/Kaushikdey647/shunya/issues/18))

- [x] **Scenario suites** — done: 12 events, liquidity tiers, feasibility check, API and UI.

---

## ORM & migrations (M6: [#20](https://github.com/Kaushikdey647/shunya/issues/20)–[#24](https://github.com/Kaushikdey647/shunya/issues/24))

Replaces raw `psycopg` (~20 modules) with SQLAlchemy models + Alembic. Do this before the `api/` repository/service split and the `Cursor` Protocol item in the code-quality backlog below; both touch the same code.

- [x] **Models + Alembic baseline + migrate CLI** ([#20](https://github.com/Kaushikdey647/shunya/issues/20)) — done: `shunya/db/{models,engine,migrate}.py`, single `0001_baseline` revision; SQL migration folders and `apply_migrations` deleted. Fresh DBs only (no path from the old SQL schema).
- [x] **Engine / session layer** ([#21](https://github.com/Kaushikdey647/shunya/issues/21)) — done: `shunya/db/engine.py` (`database_url`, `get_engine`, `connect`, `session_scope`); `api/db.py`, `dbutil.py`, `live_database_url`, `SHUNYA_API_DATABASE_URL` and `SHUNYA_LIVE_DATABASE_URL` removed.
- [x] **Port API repositories and services** ([#22](https://github.com/Kaushikdey647/shunya/issues/22)) — done: Core statements on `shunya.db.models`; the `list_members` alias bug and the instrument-search `exchange` column bug are fixed.
- [x] **Port the Timescale data layer** ([#23](https://github.com/Kaushikdey647/shunya/issues/23)) — done: `Connection` for single-transaction helpers, `Engine` for per-chunk commits; fake-connection tests in `tests/sa_fake.py`. Real-DB checks live in `tests/test_timescale_integration.py` (pending a Docker run).
- [x] **Port the live store, probes, final sweep** ([#24](https://github.com/Kaushikdey647/shunya/issues/24)) — done: no `psycopg` import remains in `shunya`, `api`, `scripts` or `docker`.

---

## Future / non-blocking (revisit if venue or engine strategy changes)

- [ ] **Re-evaluate NautilusTrader** if/when a **maintained first-party Alpaca adapter** exists — then reassess backtest/live parity vs cost of owning `alpaca-py` stack.
- [ ] **Interactive Brokers** or other venues — only if product expands; Nautilus adapter coverage differs by venue.
- [ ] **Parquet / Arrow catalog** — optional storage format for bar replay without committing to a full engine migration.

---

## Code quality & refactor backlog

Evidence: survey of `shunya/` + `api/` (~19k LOC Python) + follow-up audit (2026-12-18) for design patterns, naming, and readability. Order = suggested priority (cheap + high payoff first). GitHub milestone [Code Quality and Refactor Backlog](https://github.com/Kaushikdey647/shunya/milestone/8): A [#35](https://github.com/Kaushikdey647/shunya/issues/35) / B [#36](https://github.com/Kaushikdey647/shunya/issues/36) / G [#41](https://github.com/Kaushikdey647/shunya/issues/41) closed; open C–F as [#37](https://github.com/Kaushikdey647/shunya/issues/37)–[#40](https://github.com/Kaushikdey647/shunya/issues/40).

### A. Typed value objects & enums
- [x] **`DateLike` → one parser.** 34 signatures take `str | pd.Timestamp` (`fints.py`, `providers.py`, `validation.py`, `timeframes.py`, `fundamentals.py`, `sec_facts_provider.py`, `decision.py`). Add `shunya/time/types.py`: `DateLike` alias + `to_session_date(x) -> pd.Timestamp` (normalized, tz-naive) and a frozen `DateRange(start, end)` that validates `start <= end` once. Public APIs accept `DateLike`, convert at the boundary, and internals take `DateRange`. Removes scattered `pd.Timestamp(x).normalize()` (`decision.py`, `companyfacts_derive.py`).
- [x] **`StrEnum`s replacing `Literal`/bare `str`** — all closed vocabularies live in `shunya/enums.py`: `Neutralization`, `DecayMode`, `NanPolicy`, `TemporalMode`, `BreachMode`, `OrderSide` (lowercase, shared by `orders.py` and live), `Feed`, `FeatureMode`, `TradingAxisMode`, `MarketDataMode`, `JobStatus`, `KillLevel`, `ControlState`, `BookStatus`, `SleeveStatus`, `RunStatus`, `TickStatus`, `DurationBucket`, `FundamentalSource`. Live row dataclasses coerce DB strings in `__post_init__`.
  - Not done on purpose: `GroupColumn` (group columns are user-named, not a closed set); `OrderStatus` / `TimeInForce` (Alpaca-owned values stored verbatim; only OPG is used); `ExecutionMode` / `LiquidityTier` (add with the close-mode and scenario features, not before).
- [x] **Single source of truth for enums** — API schemas (`api/schemas/`) and `fints_models.py` import the core enums instead of redefining Literals (`NeutralizationLiteral` and siblings removed).
- [x] **Parse, don't validate** — drop the repeated `if x not in ("rescale","raise")` blocks (`finbt.py`, `finstrat.py`); `Enum(x)` raises on construction.

### B. Config objects instead of long parameter lists
- [x] **`ConstraintsConfig` frozen dataclass** (sector gross cap, group net cap, turnover budget, ADV participation, breach mode) with `__post_init__` range checks. Shared by `FinBT.__init__`, the simulator and the API request model (`FinBtConfig.constraints()`).
  - Not done on purpose: `risk_engine.RiskVetConfig` stays separate; its live limits (gross, single-name, vol, buying power) are a different set from the backtest caps.
- [x] **`CostModel(commission, slippage_frac)`** — also the natural home for the Alpaca cost parity item above.
- [x] **`finTs.__init__` (17 params)** → `finTs(config: FinTsConfig, market_data, ...)`; `FinTsRequest` subclasses `FinTsConfig`.
- [x] **`risk_engine.vet` (236 lines, 14 params)** — resolved by deletion: `vet` keeps the three checks the live runner uses (gross, single-name, buying power); `orders.py` / `order_manager.py` / `execution.py` had no production caller and are removed.
- [x] **`simulator._scan` (18 params)** → pytree/NamedTuple carry + params (also cleaner for JAX jit static args).
- [x] **Finish the config splat.** `FinStrat(fin_ts, alpha, params: FinStratParams)`. The remaining long signatures take arrays, not config (`simulate`, `AlphaContext`, `_build_results`); `_post_alpha_pipeline` keeps separate kwargs on purpose, so sweeping `decay` / `max_weight` (traced) doesn't recompile, unlike the static keys.
- [x] **Collapse parallel schema twins.** `FinStratConfig` is deleted; the API validates `FinStratParams` directly. `FinBtConfig` nests `costs: CostModel` / `constraints: ConstraintsConfig`.

### C. Structure & dependency direction ([#37](https://github.com/Kaushikdey647/shunya/issues/37))
- [x] **Split `finTs` (~981 lines, god class).** Done: `finTs` is a ~366-line facade over pure `panel_features` / `panel_align` / `panel_tensors` functions; `align_universe`'s ticker×date loop is vectorized.
- [x] **Move plotting out of the data model** — `shunya/viz.py`, `viz` extra (lazy import; matplotlib not required for API/cron runner).
- [x] **Delete intraday support** (CLAUDE.md: daily minimum). `BarSpec` / intraday units / session-isolation branches removed from `timeframes.py`.
- [x] **Shrink other kitchen-sink modules** (same SRP problem as `finTs`):
  - [x] `data/timescale/alpaca_ingest.py` — split into `alpaca_fetch.py` (network), `alpaca_write.py` (DB), `alpaca_ingest.py` (orchestration + re-exports). Public imports unchanged.
  - [x] `live/store.py` — package `shunya/live/store/` by aggregate: `control`, `books`, `ledger` (+ `types` / `base`); `PostgresLiveStore` composes the mixins.
  - Under the 500-line budget (no split): `live/runner.py` (~475), `api/alpha_assist.py` (~463).
  - [x] `api/schemas/models.py` (~771) — split into `api/schemas/{alphas,universes,backtests,data,market}.py`; import from `api.schemas`.
- [x] **Dependency inversion at the data edge.** Done: `MarketDataSettings` (one cached env parse); `finTs` requires injected `fundamental_data`; `shunya-live` CLI is the composition root for `load_daily_fin_ts`.
- [x] **Package-level layering check.** Done: three import-linter contracts (`shunya ↛ api`, layers `live > algorithm > data`, `live ↛ data.timescale` except the CLI composition root), checked by `tests/test_import_contracts.py`.
- [x] **Repository/service split in `api/`.** `repositories/instruments.py` + thin `services/instrument_search.py`; `fetch_universe_summary_inputs` + `services/universe_summary.py`; `repositories/data_dashboard.py` for dashboard SQL (bucketing/risk stay in `db_dashboard.py`). `data_service.compute_data_summary` was already compute-only. `universe_return_analytics` still loads caps/OHLCV inline (acceptable; further extraction optional).
- [x] **Dead / ceremonial CrossSection DI.** Deleted (port, both adapters, contract test, docs). `ports/cross_section_ops.py` + `adapters/jax_cross_section_ops.py` + `adapters/numpy_cross_section.py` (~82 lines of reimplemented math) are unused by production `FinStrat` (hard-imports `cross_section`; CHANGELOG removed the inject arg). Only `tests/test_cross_section_backend_contract.py` consumes them. **Either delete the adapters/port or re-wire injection** — do not maintain dual numpy/JAX math for a dead path. If kept: one registry (`name → fn`) shared with `time_series` / `alpha_context` and a parametrized contract test.
- [x] **Unify constraint semantics (triple stack).** Dict helpers ↔ JAX kernels remain pinned by `test_vector_*_match_dict_helpers`. Live applies the same `ConstraintsConfig` via `apply_constraints_config` per sleeve in `plan_book` (stored on `live_strategy_versions.constraints` at deploy); book-level `PortfolioRiskEngine` still does gross / single-name / buying power after that. Group caps need classifications on the live panel.
- [x] **Stop private-attr reach-across.** `finTs.aligned_calendar` property. `FinBT` reads `ts._aligned_calendar` — expose a public calendar API on `finTs` instead.
- [x] **Encapsulation cleanup in `finTs`.** Defensive `getattr`s removed; test stubs set every attribute. Drop defensive `getattr(self, "_trading_axis_mode", …)` (and siblings) where `__init__` always sets the attrs; indicates partial-init / pickle debt.
- [x] **Delete empty `shunya/streaming/`** (only `__pycache__`, untracked) and the empty `__all__` stubs in `adapters/`, `ports/`, `api/`.
- [x] **Scrub ghost `oms` / `ems` references** — removed from `scripts/docstring_coverage.py` and this file's live/reconcile/market-data sections (streaming, L1 hub, micro-price, warm-up items dropped). CHANGELOG history left as is.
- [x] **#28 leftovers** ([#28](https://github.com/Kaushikdey647/shunya/issues/28)) — token renamed to `SHUNYA_API_ADMIN_TOKEN` / `X-Shunya-Admin-Token`; notification hub deleted. The UI `tradeDeskStore` mock (Portfolios / Risk pages, Add-to-portfolio modal) is deleted. Was: rename the trade-desk token (`SHUNYA_API_TRADE_DESK_TOKEN` / `X-Shunya-Trade-Desk-Token` in `api/settings.py`, `.env.example`, `SettingsPage.tsx`, configuration/http-api/glossary docs) and delete the dead notification hub (`api/services/notification_hub.py`, `notify_background.py`, its `api/worker.py` calls).

### D. Correctness & robustness ([#38](https://github.com/Kaushikdey647/shunya/issues/38))
- [x] **`except Exception` audit.** Every remaining catch-all is a fault boundary with a `# noqa: BLE001 — reason` (kill switch fails closed, per-book/per-CIK isolation, workers, health checks, user alpha `exec`, provider calls re-raised as typed errors). Narrowed `fints` index check, DB-URL lookup, runtime-config read; removed the `tls_env` bare pass and the two routes that mapped any error to 400; HTTP 503s no longer echo exception text; kill-switch failures log tracebacks.
  - Not done on purpose: a `DataError`/`ConstraintBreach`/`BrokerError` hierarchy — no caller catches them distinctly yet; add one with its first `except`. Enforce with ruff `BLE` (G, done).
- [x] **Module-level mutable caches** — `ff_factors` uses `lru_cache` keyed by URL; tunables cache is one atomically swapped `(time, value)` tuple.
- [ ] **`Dict[str, Any]` / `Any` hotspots** Status: typed `simulate` / `SimOutput`, `FinBTResults` metrics / trade events, schema twins and env settings are done; M6 ORM (#20–#24) replaced cursor `Any`. Live routers/bridge now return Pydantic models (`api/schemas/live.py`) and the live store returns `TypedDict` rows (`live/store/types.py`). Bars are a `RawBar` `TypedDict` in `alpaca_fetch.py`. Still open at boundaries: `serializer.py`, `api/runner.py`, `alpha_assist.py`; `bridge_status` / `build_status` stay free-form dicts (broker snapshot). `PanelAlignReport` / `PanelQADiagnostics.as_dict` stay custom (`DatetimeIndex`). Replace remaining boundary dicts with `TypedDict`/dataclasses / Pydantic response models.
- [x] **Typed `FinBTResults`.** Done: `TradeEvent` / `BacktestMetrics` dataclasses, `_build` split into pure helpers; `simulate` returns a `SimOutput` NamedTuple. `to_dict()` stays the JSON-shaped boundary. Original note: `trade_events: List[Dict[str, Any]]`, metrics/`to_dict` → `Dict[str, Any]`, fat `_build` (~141 lines) — replace the untyped bag + mega-builder with dataclasses / smaller pure helpers.
- [x] **Money/qty types** — resolved by renaming `slippage_pct` (a fraction, `0.0002` = 2 bps) to `slippage_frac` in `CostModel`; no `NewType`s.
- [x] **Validated Pydantic/`attrs` at trust boundaries only** (done with the B twin collapse: API models embed `FinStratParams` / `CostModel` / `ConstraintsConfig`); plain frozen dataclasses internally. Avoid double validation (API model + constructor) by making constructors accept the already-validated config objects (see B).
- [x] **Private-attr passthrough properties** (`FinStrat`: `_decay_mode` + `decay_mode` property ×N) → frozen dataclass `FinStratParams` held as one attribute; also fixes immutability and makes `jit` static args hashable in one place.
- [x] **Isolate lookahead features.** `Future_1d_Ret` deleted (nothing read it); `indicators.py` shrunk to name lists. Default full featurize adds `Future_1d_Ret` via `Close.shift(-1)` (`fints.py`); documented in `utils/indicators.py` but still easy silent leak if anything reads engineered columns. Keep off default research/live feature sets or gate behind an explicit opt-in.
- [x] **Stale API surface / docs coupling.** `decision.py` deleted (no production caller); `finstrat` error text no longer points at an API doc path. `decision.py` still documents / resolves removed `FinStrat.panel_at`; `finstrat.py` error text points at `api/alpha_dsl_reference.md` (library → API docs path). Refresh or delete.
- [x] **`import_ref` removed** — alphas are inline `source_code` only (migration 022; resolver/validator modules deleted).

- [x] **Benchmark ignores the tune window.** — done.
- [x] **Cap-weighted benchmark without SEC shares reports 0%.** — done: the result carries an error instead.
- [x] **Warm-up is counted in metrics.** — done.
- [x] **Spin-offs are unadjusted** — done: valued at the new security's first open, or by the overnight drop when it has no bars.
- [x] **Dividends are missed near the window end and by `update-daily`.** — done: actions are fetched by process date 90 days past the window. The 1,000-row SDK limit that silently dropped most splits is also gone.
- [x] **Adjusted price levels leak future splits and dividends.** — done: `ctx.raw_close`, a lint warning and a new default alpha.
- [x] **Database tests rot unnoticed.** — done: `.github/workflows/python.yml` runs them (not executed yet).
- [x] **Jobs do not snapshot the alpha.** — done.
- [x] **Silent input acceptance.** — done.
- [x] **Factor fetch during runs.** — done: `sync-factors` loads `ff_factors_daily`.
- [x] **Hanging test on Windows.** — done.

- [x] **Pre-close bars are slow to load.** — closed as an Alpaca limit: about 3,100 symbol-sessions a minute whatever the worker count, so the top 500 since 2016 take about 7.5 hours; reruns resume. Deriving the bar from the daily bar was measured on 1,169 rows and rejected: daily volume includes extended hours (6% off at the median, over 50% at the 95th percentile). Load only the symbols and windows you need.
- [x] **Liquidity tiers judge funds by today's name and SIC code** — done: `symbol_classifications` records changes from now on. Changes before 2027 stay unknown, because SEC only serves the current classification.
- [x] **Scheduler restarts re-ingest.** — done: `live_heartbeat.last_ingested_session`.
- [x] **Ruff is strict on two packages only.** — done: `ruff check .` is enforced by `tests/test_lint_tooling.py`.
- [ ] **Oversized functions.** 40 `noqa: PLR0913` / `C901` markers in `shunya` and `api` mark functions with too many parameters or branches; the worst are `validate_core_ohlcv_coverage`, `compute_data_dashboard`, `plan_book` and `run_ingest`. Split them when they next change. `mypy --strict` still covers `shunya/algorithm` and `shunya/time` only.

- [ ] **Share counts of multi-class companies** (`shunya/data/companyfacts_derive.py`): SEC companyfacts leaves out per-class figures, so counts (Mastercard: last in 2010) are carried forward for years, also in `latest_market_caps` and the cap-weighted benchmark. Fix: expire instant facts older than about 200 days, or derive shares from net income / diluted EPS.
- [ ] **Fundamentals after a CIK change** (`sec_facts_provider._load_raw_facts`): facts are joined on the current CIK, so a company that got a new one (XOM) has no older history. Fix: keep earlier CIKs per symbol and load all of them.
- [ ] **Companies that only file in another currency** (`sec_facts_provider._load_raw_facts`, 7 in the database): their figures are compared with US dollar prices, e.g. in an earnings yield, and for companies that file in both, quarters can be in another currency than years. Fix: convert at the period's exchange rate, or drop figures that are not in dollars.
- [ ] **Cash-flow quarters** (`_difference_ytd_quarters`): still fall back to the cumulative figure when the previous one is missing, and keep only the latest restatement. Fix: reuse `_known_at` and drop underivable quarters, as the income fields do.
- [ ] **No trailing-four-quarter fields:** algorithms add values 63 sessions apart (`last_four_quarters`), which can repeat or skip a quarter when filing dates shift. Fix: build `<Name>_TTM` columns in `build_periodic_panel`.
- [ ] **Creating a scenario suite takes 30 to 70 s** (`api/scenario_suites.create_suite`). Fix: speed up `tier_members` / `missing_coverage`, or create the suite first and check feasibility in the worker.
- [ ] **Model lab borrows algorithm tables** (`api/repositories/experiments.py`). An experiment is an `api_alphas` row named `Model lab: …` with its JSON in `source_code`, and its models are `api_backtest_jobs`. This avoided a migration while older containers share the database. Add an `api_experiments` table and a foreign key from the jobs.
- [ ] **One worker for everything** (`api/worker.py`). A large experiment holds up every other backtest. Give model training its own queue, or let short jobs go first.
- [ ] **Every model rebuilds the same panel** (`api/runner.py`, `shunya/ml/dataset.py`). The models of one experiment share their dataset, and building it is a large part of a short run. Cache the built dataset per experiment.

- [ ] **Containers install packages at every start** (`docker/compose-bootstrap.sh`, `docker/*entrypoint*`, `Dockerfile` `CMD`): plain `uv run` syncs the environment, so each start downloads the dev tools (mypy, ruff, debugpy) and rebuilds the project. It is slow, needs the network, and the running environment is not the one that was built. Set `UV_NO_SYNC=1` in the image, or call `/app/.venv/bin/...` directly as `live` and `scheduler` do.
- [ ] **Each service builds its own copy of the same image** (`docker-compose.yml`: `bootstrap`, `api`, `live`, `scheduler`): one shared `image:` name would save time and disk; a rebuild filled the drive and stopped Docker on 2027-01-01.

### E. Performance ([#39](https://github.com/Kaushikdey647/shunya/issues/39))
- [x] **Jit cache hygiene:** documented on `_post_alpha_pipeline`; `decay`/`max_weight` are traced; static args use hashable `StrEnum`s.
- [x] **Avoid repeated `pd.Timestamp(...).normalize()` and `DataFrame` copies in hot loops** — done: profiled on a real 100-stock run; `FinBTResults` builds tables only for `to_dict()`, and `cost_sensitivity` reuses the main run. What remains is mostly the per-ticker indicators in `panel_features.add_full_features` (about 3 s).
- [x] **Cache the `ContextOhlcvTensorBundle`** — done: not needed: only two methods change the panel, and both clear the cache.
- [x] **Batch SQL:** — done: `ensure_symbols` is one statement per 5,000 tickers.
- [x] **Deduplicate hot-path helpers.** — done: `panel_tensors.require_group_labels`.

### F. Naming, readability & consistency ([#40](https://github.com/Kaushikdey647/shunya/issues/40))
- [x] **Rename class `finTs` → `FinTs`** — done: no alias.
- [x] **Rename misleading `sector_*` constraint fields** — done: `group_gross_cap_fraction`, `group_gross_cap_mode`, `group_column`; Alembic `0006` renames stored configs.
- [x] **Align DSL vs kernel names** — done: kernel name = `ts` + DSL name (`tsstddev` is now `tsstd`).
- [x] **Rename or shrink `portfolio_manager.py`** — done: now `sleeve_netting.py`.
- [x] **Logger / typing hygiene** — done.
- [x] **Re-export enums from the owning module** — `data/__init__.py` re-exports `FeatureMode` from `shunya.enums`.
- [x] **No inline imports on hot paths** — done: remaining inline imports load `alpaca-py` lazily on purpose.

### G. Tooling to keep it clean ([#41](https://github.com/Kaushikdey647/shunya/issues/41))
- [x] `ruff` (rules: `UP`, `B`, `SIM`, `BLE` for blind except, `PLR0913` max-args, `C901` complexity) + `mypy --strict` on `shunya/algorithm` and `shunya/time` first (`py.typed` already shipped). Scoped clean on those packages (`tests/test_lint_tooling.py`); `shunya.algorithm.*` still disables a JAX/stub friction set in `[tool.mypy.overrides]` — tighten per module in follow-ups on #41.
- [x] Golden/property tests — `tests/test_golden_backtest.py` pins FinStrat+FinBT metrics; `tests/test_constraints.py` / `tests/test_finstrat.py` cover weight sum / gross-net / vector↔dict helper parity (landed before the `finTs` facade split).
- [x] Import-linter contracts: `api ↛ shunya` reverse banned; `live ↛ data.timescale` (after DI); ports/adapters only depend downward.

---

## How to use this file

- Pick a **small vertical slice** (e.g. “reconciliation + one golden backtest”) per milestone.
- When an item ships, move it to `CHANGELOG.md` / `docs/` per repo conventions and strike it here or remove it.
