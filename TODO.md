# Reliability & accuracy roadmap

Engineering backlog for **trustworthy backtests** and **broker-faithful execution** on the Alpaca-centric path (see `shunya/integration/alpaca_settings.py`, `shunya/algorithm/finbt.py`, `shunya/live/`). Treat items as candidates to prioritize; link PRs when started.

---

## Principles

- **Parity**: Every assumption used in backtest (timing, prices, costs, constraints) should be traceable to a documented rule or a broker/API contract.
- **Evidence**: Prefer paper → small-live checks, reconciliation diffs, and golden tests over “feels right.”
- **Single source of truth**: Account, positions, and open orders should reconcile to Alpaca (or be explicitly marked stale with reason).

---

## Backtest fidelity (`FinBT`, `FinStrat`, `finTs`)

- [x] **Document the simulation contract** — done for `open` mode in `docs/concepts/strategy-and-backtest.md` (targets sized at T's close, fills at T+1 open, fractional, no cash rejection, last-bar orders never fill). Extend with `close` mode alongside #12: `open` = signal on T's full bar, fill at T+1 open; `close` = signal on T's pre-close bar, fill at T's close ([#10](https://github.com/Kaushikdey647/shunya/issues/10), [#12](https://github.com/Kaushikdey647/shunya/issues/12)).
- [ ] **Execution-mode contract** ([#10](https://github.com/Kaushikdey647/shunya/issues/10)) — per-alpha `execution: open|close` in `FinStrat` config, API/OpenAPI schema, UI and strategy versions; add the `ExecutionMode` enum to `shunya/enums.py` then (deferred in A below).
- [ ] **Mode-aware fills in `FinBT`** ([#12](https://github.com/Kaushikdey647/shunya/issues/12)) — today the simulator only fills at the next bar's open; add same-bar close fills for `close` alphas, run on the matching dataset.
- [ ] **Align default costs with Alpaca** — commission schedule, regulatory fees (SEC fee on sells, FINRA TAF per share; [#12](https://github.com/Kaushikdey647/shunya/issues/12)), and whether backtest uses the same assumptions as paper/live (configurable, versioned defaults). Add them to `CostModel`.
- [ ] **Slippage model** — explicit model (fixed bps, spread fraction, volume participation) and sensitivity runs; avoid implicit “perfect mid” unless documented.
- [ ] **Price basis** — define and test: last vs bid/ask vs bar close for notionals and fills; match what the live runner (`shunya/live/runner.py`) uses for `prices` inputs. For `close` mode the signal price is the pre-close bar, the fill is the closing auction ([#11](https://github.com/Kaushikdey647/shunya/issues/11)).
- [x] **Corporate actions** — documented: raw bars + Alpaca corporate actions stored, prices adjusted at read time (`docs/how-to/load-market-data.md`, `docs/concepts/data-model.md`).
- [x] **Constraint semantics** — live applies stored `ConstraintsConfig` per sleeve (`apply_constraints_config`); dict helpers ↔ JAX remain golden-tested. Edge cases (empty universe / single name) still thin.
- [ ] **Determinism** — seed or fix any stochastic paths; record library versions in backtest job metadata for reproducibility.
- [ ] **Benchmark path** — ensure benchmark series uses same calendar and return definition as portfolio equity (`api/runner.py` benchmark block).

---

## Live & paper execution accuracy (`shunya/live/`, `alpaca-py` REST)

- [x] **Order idempotency** — deterministic `client_order_id(book, session, symbol)` (`shunya/live/runner.py`) and an idempotent `tick`, so re-runs and restarts don't double-submit. Add the execution mode to the id with CLS ([#13](https://github.com/Kaushikdey647/shunya/issues/13)).
- [ ] **CLS (market-on-close) path** ([#13](https://github.com/Kaushikdey647/shunya/issues/13)) — live runner aggregates all deployed alphas per mode, nets per mode, and submits CLS orders before Alpaca's close-auction cutoff on a close-mode schedule (OPG path unchanged). `needs-paper-verification`.
- [ ] **Partial fills & cancels** — reconcile tests against every Alpaca order status the runner reads (partially filled, canceled, expired OPG/CLS).
- [ ] **Fractional vs whole shares** — explicit policy per book (OPG/CLS orders must be whole shares); reject or round with documented rules before submit.
- [ ] **Buying power & PDT** — surface Alpaca reject reasons to logs/metrics; optional pre-flight using account config APIs where available.
- [ ] **Clock & timezone** — submit windows come from Alpaca's calendar/clock; DST and early-close edge tests.

---

## Reconciliation & observability

- [x] **Startup reconciliation** — `reconcile_book` records fills after the open and verifies sleeve ledgers sum to Alpaca positions; `shunya-live status` reports ledger drift.
- [ ] **Periodic reconcile job** — optional cron/worker task: DB vs Alpaca positions for paper/live accounts.
- [ ] **Structured execution audit log** — signal → target → order → fill chain per run id in one queryable shape.
- [ ] **Metrics** — fill rate, cancel/reject counts, auction fill price vs signal price.
- [ ] **Alerting hooks** — missed tick/heartbeat, unfilled auction orders, unexpected position drift.

---

## Market data accuracy (routing, bars)

- [ ] **Provenance everywhere** — ensure OHLCV and snapshots always carry `provenance` / upstream id for debugging mismatches (`market_router`, instrument APIs).
- [ ] **Backtest data vs live data** — document which provider feeds FinTs for jobs vs what Alpaca paper uses for execution prices; flag “research bar ≠ execution bar” scenarios.
- [ ] **Close-mode dataset** ([#11](https://github.com/Kaushikdey647/shunya/issues/11)) — pre-close bars aggregated from minute data (e.g. `alpaca_bars_preclose`) plus the auction close, so `close` backtests see what the live runner sees at the cutoff. Blocked on a decision: cutoff vs the SIP 15-minute delay (options in the issue comment).
- [x] **Price-linked `fun.*` stubs** ([#29](https://github.com/Kaushikdey647/shunya/issues/29)) — `Free_Cash_Flow_Yield` / `Price_To_Earnings` removed from `FUNDAMENTAL_FIELDS`, UI catalog and stubs (were always NaN; never computed).
- [x] **Index catalog US-only + survivorship caveat** ([#30](https://github.com/Kaushikdey647/shunya/issues/30)) — sync/seed keep DOWJONES/NASDAQ100/SP100/SP500/SP600; Alembic `0002` drops non-US rows; UI + docs warn memberships are current, not point-in-time.

---

## Testing & validation

- [x] **Golden backtest** — `tests/test_golden_backtest.py` pins FinStrat+FinBT metrics on a fixed synthetic panel (also counted under G / [#41](https://github.com/Kaushikdey647/shunya/issues/41)).
- [ ] **Paper soak tests** — scripted `shunya-live tick` cycles against paper API in CI nightly or weekly (gated by secrets). Until then, the user-run checklist in [#15](https://github.com/Kaushikdey647/shunya/issues/15) is the gate (OPG + CLS fills, reconcile, kill switch; CLS items wait on #13).
- [ ] **Mock Alpaca** — expand REST fakes for order lifecycle edges (partial fill, reject, expired auction order).
- [x] **Property or fuzz tests** — weight sum / gross-net in `tests/test_finstrat.py`; vector↔dict constraint helper parity in `tests/test_constraints.py` (also under G / [#41](https://github.com/Kaushikdey647/shunya/issues/41)).

---

## API & worker reliability

- [ ] **Backtest job idempotency** — duplicate job enqueue, worker retry: safe outcomes, no double broker calls if any future live hook exists in worker.
- [ ] **Timeouts** — worker kill hung backtests; API returns consistent job state.
- [ ] **Serialization limits** — tune `max_*_points` and document truncation impact on metrics (`api/runner.py`).

---

## Documentation & runbooks

- [ ] **“Truth table” doc** — one page: data source × environment (backtest / paper / live) × symbol type.
- [ ] **Railway crons + runbook** ([#14](https://github.com/Kaushikdey647/shunya/issues/14)) — `deploy/railway/live-web.toml` / `live-cron.toml` and `docs/how-to/deploy-live-runner.md` exist. Missing: a daily ingest cron (`shunya-timescale update-daily`), a Postgres service definition, and runbook sections for a missed window, mass reject, reconcile drift and re-ingest.
- [x] **Config reference** — `docs/reference/configuration.md` (Alpaca keys, paper flag, bar feed/adjustment, `SHUNYA_TLS_VERIFY`, API settings).

---

## Research ↔ execution bridge (optional but high leverage)

- [ ] **Declared handoff format** — versioned JSON/schema for “targets as of T” from research lane consumed by the live runner (weights, notionals, valid_until).
- [ ] **Pre-trade checks** — same risk rules callable from backtest post-pass and live `PortfolioRiskEngine` where possible (shared module, two callers).

---

## Scenario backtests ([#18](https://github.com/Kaushikdey647/shunya/issues/18))

- [ ] **Scenario suites** — catalog of event windows (±5 months, 2016 onward), point-in-time liquidity tiers (top 100/200/500/1000; add the `LiquidityTier` enum then), feasibility pre-check (coverage + warm-up), suite runner with one result per scenario, API + UI. Depends on #10/#12; sub-issues not filed yet.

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
- [ ] **`Dict[str, Any]` / `Any` hotspots** Status: typed `simulate` / `SimOutput`, `FinBTResults` metrics / trade events, schema twins and env settings are done; M6 ORM (#20–#24) replaced cursor `Any`. Live routers/bridge now return Pydantic models (`api/schemas/live.py`) and the live store returns `TypedDict` rows (`live/store/types.py`). Still open at boundaries: `alpaca_ingest.py` / `alpaca_fetch.py` (Alpaca JSON rows), `serializer.py`, `api/runner.py`, `alpha_assist.py`; `bridge_status` / `build_status` stay free-form dicts (broker snapshot). `PanelAlignReport` / `PanelQADiagnostics.as_dict` stay custom (`DatetimeIndex`). Replace remaining boundary dicts with `TypedDict`/dataclasses / Pydantic response models.
- [x] **Typed `FinBTResults`.** Done: `TradeEvent` / `BacktestMetrics` dataclasses, `_build` split into pure helpers; `simulate` returns a `SimOutput` NamedTuple. `to_dict()` stays the JSON-shaped boundary. Original note: `trade_events: List[Dict[str, Any]]`, metrics/`to_dict` → `Dict[str, Any]`, fat `_build` (~141 lines) — replace the untyped bag + mega-builder with dataclasses / smaller pure helpers.
- [x] **Money/qty types** — resolved by renaming `slippage_pct` (a fraction, `0.0002` = 2 bps) to `slippage_frac` in `CostModel`; no `NewType`s.
- [x] **Validated Pydantic/`attrs` at trust boundaries only** (done with the B twin collapse: API models embed `FinStratParams` / `CostModel` / `ConstraintsConfig`); plain frozen dataclasses internally. Avoid double validation (API model + constructor) by making constructors accept the already-validated config objects (see B).
- [x] **Private-attr passthrough properties** (`FinStrat`: `_decay_mode` + `decay_mode` property ×N) → frozen dataclass `FinStratParams` held as one attribute; also fixes immutability and makes `jit` static args hashable in one place.
- [x] **Isolate lookahead features.** `Future_1d_Ret` deleted (nothing read it); `indicators.py` shrunk to name lists. Default full featurize adds `Future_1d_Ret` via `Close.shift(-1)` (`fints.py`); documented in `utils/indicators.py` but still easy silent leak if anything reads engineered columns. Keep off default research/live feature sets or gate behind an explicit opt-in.
- [x] **Stale API surface / docs coupling.** `decision.py` deleted (no production caller); `finstrat` error text no longer points at an API doc path. `decision.py` still documents / resolves removed `FinStrat.panel_at`; `finstrat.py` error text points at `api/alpha_dsl_reference.md` (library → API docs path). Refresh or delete.
- [x] **`import_ref` removed** — alphas are inline `source_code` only (migration 022; resolver/validator modules deleted).

- [ ] **One partial-history member fails the whole backtest.** `FinBT._sim_grid` treats the provider's all-NaN gap rows as rows and raises (e.g. PLTR in SP100), although `FinStrat` already handles untradable names. Let the simulator hold / liquidate names without a bar.
- [ ] **Index symbols do not match Alpaca.** `index_membership_sync.preferred_listing_symbol` stores `BRK-B` and `GS-PK` (should be `BRK.B`, `GS`). One invalid symbol fails the whole `fetch_daily_bars` chunk, which aborts the compose bootstrap and UI downloads. Normalize against `/v2/assets` and isolate bad symbols.
- [ ] **Index and universe runs resolve members differently.** `universes.constituent_tickers` filters on *current* `is_alpaca_tradable` (survivorship, against CLAUDE.md rule 4); `index_universe.constituent_tickers` does not. `omit_*_members_missing_ohlcv` runs after `require_coverage`, so it cannot skip members that fail to download.
- [ ] **Benchmark ignores the tune window.** `_benchmark_block` (`api/runner.py`) computes `benchmark_total_return_pct` to 2025-12-31 even when test results are hidden. Clip to the strategy's equity index.
- [ ] **Cap-weighted benchmark without SEC shares reports 0%.** `cap_weighted_index` returns a flat series when no member has shares; return an error instead, as `backtest-from-ui.md` says.
- [ ] **Warm-up is counted in metrics.** `cs.rank` maps warm-up NaN to 0.5, so bars are flagged as rebalances with zero weight and `execution_start` is the first bar. Start at the first non-zero target.
- [ ] **Spin-offs are unadjusted** (`adjustments.event_factors`; RTX's 2020-04-03 spin-offs are not stored at all). They appear as large false losses.
- [ ] **Dividends are missed near the window end and by `update-daily`.** Alpaca filters corporate actions by process date (median 22 days after ex-date), but `alpaca_ingest` requests the bar window and `recompute_factors` only updates ex-dates inside it. Fetch past `end` (longest lag seen: 52 days) and recompute factors for the actions just upserted.
- [ ] **Adjusted price levels leak future splits and dividends.** Alphas only see back-adjusted prices, so level signals such as Studio's default `cs.rank(ctx.close)` use later corporate actions. Expose raw close as `ctx.raw_close`, lint cross-sectional use of price levels, and change `DEFAULT_ALPHA_BODY`.
- [ ] **Database tests rot unnoticed.** `test_api_integration.py` and `test_timescale_integration.py` had been failing but are skipped or excluded by default, which hid the backtest queueing bug. Run them in CI with `SHUNYA_RUN_TIMESCALE_CONTAINER=1`. In `test_app_settings.py`, `test_patch_app_settings_503_when_runtime_row_unreadable` and `test_patch_app_settings_persists_merge` hang on Windows (the first in a real DB connect during lifespan); stub that connect.
- [ ] **Jobs do not snapshot the alpha.** `worker_job.py` reads the current source at run time, so editing an alpha changes queued jobs and detaches past results from their code. Store source and config on the job.
- [ ] **Silent input acceptance.** `POST /alphas` accepts source without `alpha(ctx)`; `finstrat_override` and `BacktestCreate` ignore unknown keys. Validate on create and set `extra="forbid"`.
- [ ] **Factor fetch during runs.** `compute_ff_single_factor` downloads Fama-French data per process (against CLAUDE.md rule 4). Load it into the DB.
- [ ] **Hanging test on Windows.** `test_patch_app_settings_503_when_runtime_row_unreadable` blocks in a real DB connect from the API lifespan; stub `reconcile_stale_running_jobs` or set `connect_timeout`.

### E. Performance ([#39](https://github.com/Kaushikdey647/shunya/issues/39))
- [x] **Jit cache hygiene:** documented on `_post_alpha_pipeline`; `decay`/`max_weight` are traced; static args use hashable `StrEnum`s.
- [ ] **Avoid repeated `pd.Timestamp(...).normalize()` and `DataFrame` copies in hot loops** (`align_universe` was vectorized but other paths / `finbt_results._build` / `api/result_tune_filter.py` still need profiling; convert once to NumPy at the boundary).
- [ ] **Cache the `ContextOhlcvTensorBundle`** keyed by an explicit panel version hash rather than invalidation calls scattered across methods (`_invalidate_context_ohlcv_tensor_cache` still present on `finTs`).
- [ ] **Batch SQL:** bulk upserts use SQLAlchemy executemany. Still per row: `ingest_lib.ensure_symbols` (one `INSERT … RETURNING id` per ticker) — replace with one multi-row upsert `RETURNING ticker, id`. Consider `COPY` for the full-history bar backfill if it is slow.
- [ ] **Deduplicate hot-path helpers.** neutralization column map / missing-label checks appear in both `FinStrat.weights` and `FinBT`.

### F. Naming, readability & consistency ([#40](https://github.com/Kaushikdey647/shunya/issues/40))
- [ ] **Rename class `finTs` → `FinTs`** (PEP8; peers are `FinBT` / `FinStrat` / `FinTsConfig`). Module stays `fints.py`; keep a temporary alias if needed for one release. Align exports in `shunya/__init__.py` / `data/__init__.py`. Verified: still `class finTs`.
- [ ] **Rename misleading `sector_*` constraint fields** (`sector_gross_cap_fraction`, `sector_cap_mode`, `sector_group_column`) — they apply to arbitrary group columns, not only sectors; pair with `group_net_cap_fraction` naming.
- [ ] **Align DSL vs kernel names** — kernels `tsdelay` / `tsstddev` vs facade `ctx.ts.delay` / `ctx.ts.std`; pick one vocabulary (or document the mapping once and stop growing both).
- [ ] **Rename or shrink `portfolio_manager.py`** — two free functions (`allocate_proportional_by_request`, `sum_target_maps`), no manager object; name oversells the role.
- [ ] **Logger / typing hygiene** — unify `_log` vs `_LOG` vs `logger`; migrate remaining `typing.Dict`/`List` in live/`fints`/ingest to builtin `dict`/`list`; prefer `exc` over mixed `as e` in `live_bridge`.
- [x] **Re-export enums from the owning module** — `data/__init__.py` re-exports `FeatureMode` from `shunya.enums`.
- [ ] **No inline imports on hot paths** (team rule) — `live/signals.py`, fundamentals factory, universe market-cap helpers still import inside functions without a documented circular-dep reason.

### G. Tooling to keep it clean ([#41](https://github.com/Kaushikdey647/shunya/issues/41))
- [x] `ruff` (rules: `UP`, `B`, `SIM`, `BLE` for blind except, `PLR0913` max-args, `C901` complexity) + `mypy --strict` on `shunya/algorithm` and `shunya/time` first (`py.typed` already shipped). Scoped clean on those packages (`tests/test_lint_tooling.py`); `shunya.algorithm.*` still disables a JAX/stub friction set in `[tool.mypy.overrides]` — tighten per module in follow-ups on #41.
- [x] Golden/property tests — `tests/test_golden_backtest.py` pins FinStrat+FinBT metrics; `tests/test_constraints.py` / `tests/test_finstrat.py` cover weight sum / gross-net / vector↔dict helper parity (landed before the `finTs` facade split).
- [x] Import-linter contracts: `api ↛ shunya` reverse banned; `live ↛ data.timescale` (after DI); ports/adapters only depend downward.

### Suggested sequencing
1. ~~Delete dead code (intraday, `streaming/`)~~ — done.
2. ~~`DateLike`/`DateRange` + enums (A / #35)~~ — done.
3. ~~Config objects (B / #36)~~ — done.
4. ~~`except Exception` audit + ghost scrub + `import_ref` + #28 leftovers (D)~~ — done (Dict/Any hotspots still open on #38).
5. ~~Delete CrossSection adapters; isolate `Future_1d_Ret`; public calendar API~~ — done.
6. ~~Tooling + golden/property pins (G / #41)~~ — done.
7. ~~`finTs` split + viz + ports/Settings + import-linter + kitchen-sink/api splits + live ConstraintsConfig (C / #37)~~ — done.
8. Naming pass (F / [#40](https://github.com/Kaushikdey647/shunya/issues/40)) once facades stabilize (`finTs` → `FinTs`, `sector_*` → group_*).
9. Perf items (E / [#39](https://github.com/Kaushikdey647/shunya/issues/39)) after profiling.

---

## How to use this file

- Pick a **small vertical slice** (e.g. “reconciliation + one golden backtest”) per milestone.
- When an item ships, move it to `CHANGELOG.md` / `docs/` per repo conventions and strike it here or remove it.
