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
- [ ] **Constraint semantics** — sector/group caps, turnover budget, ADV participation: unit tests for edge cases (empty universe, single name, all NaN scores).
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
- [ ] **Index catalog** ([#30](https://github.com/Kaushikdey647/shunya/issues/30)) — `index_membership_sync.py` still seeds non-US indexes (DAX, FTSE 100, MDAX, …) with no Alpaca data; drop them or filter `/indices` + UI on `has_alpaca_data`. Memberships are current, not point-in-time: surface the survivorship caveat where index universes are picked (today only in `docs/concepts/alpha-evaluation.md`).
- [ ] **Price-linked `fun.*` fields are always NaN** ([#29](https://github.com/Kaushikdey647/shunya/issues/29)) — `Free_Cash_Flow_Yield`, `Price_To_Earnings` (`shunya/data/fundamentals.py`, `ui/src/alphaEditor/alphaDslCatalog.ts`); compute from SEC facts × close price point-in-time, or remove from the catalog.

---

## Testing & validation

- [ ] **Golden backtest** — small fixed panel + alpha → committed expected metrics hash or narrow bounds (CI-friendly).
- [ ] **Paper soak tests** — scripted `shunya-live tick` cycles against paper API in CI nightly or weekly (gated by secrets). Until then, the user-run checklist in [#15](https://github.com/Kaushikdey647/shunya/issues/15) is the gate (OPG + CLS fills, reconcile, kill switch; CLS items wait on #13).
- [ ] **Mock Alpaca** — expand REST fakes for order lifecycle edges (partial fill, reject, expired auction order).
- [ ] **Property or fuzz tests** — target weights sum, gross/net bounds after `FinStrat` + caps.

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

Evidence: survey of `shunya/` + `api/` (~19k LOC Python) + follow-up audit (2026-12-18) for design patterns, naming, and readability. Order = suggested priority (cheap + high payoff first). Phases A–B done; Phase 4 (exceptions) is next per `.cursor/plans/code-quality-backlog.md`.

### A. Typed value objects & enums
- [x] **`DateLike` → one parser.** 34 signatures take `str | pd.Timestamp` (`fints.py`, `providers.py`, `validation.py`, `timeframes.py`, `fundamentals.py`, `sec_facts_provider.py`, `decision.py`). Add `shunya/time/types.py`: `DateLike` alias + `to_session_date(x) -> pd.Timestamp` (normalized, tz-naive) and a frozen `DateRange(start, end)` that validates `start <= end` once. Public APIs accept `DateLike`, convert at the boundary, and internals take `DateRange`. Removes scattered `pd.Timestamp(x).normalize()` (`decision.py`, `companyfacts_derive.py`).
- [x] **`StrEnum`s replacing `Literal`/bare `str`** — all closed vocabularies live in `shunya/enums.py`: `Neutralization`, `DecayMode`, `NanPolicy`, `TemporalMode`, `BreachMode`, `OrderSide` (lowercase, shared by `orders.py` and live), `Feed`, `FeatureMode`, `TradingAxisMode`, `MarketDataMode`, `JobStatus`, `KillLevel`, `ControlState`, `BookStatus`, `SleeveStatus`, `RunStatus`, `TickStatus`, `DurationBucket`, `FundamentalSource`. Live row dataclasses coerce DB strings in `__post_init__`.
  - Not done on purpose: `GroupColumn` (group columns are user-named, not a closed set); `OrderStatus` / `TimeInForce` (Alpaca-owned values stored verbatim; only OPG is used); `ExecutionMode` / `LiquidityTier` (add with the close-mode and scenario features, not before).
- [x] **Single source of truth for enums** — API schemas (`api/schemas/`) and `fints_models.py` import the core enums instead of redefining Literals. Note existing drift: `NeutralizationLiteral` omits `"group"` while `finstrat.Neutralization` has it.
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

### C. Structure & dependency direction
- [x] **Split `finTs` (~981 lines, god class).** Done: `finTs` is a ~370-line facade over pure `panel_features` / `panel_align` / `panel_tensors` functions; `align_universe`'s ticker×date loop is vectorized. Original note: Pieces: loading/validation (`_validate_provider_output`, `_ingest_raw_ohlcv`), feature engineering (`_add_features_*`), enrichment (`_attach_classifications`, `_attach_fundamentals`), calendar/alignment (`get_trading_calendar`, `align_universe` ~134 lines, `trading_distance`, `execution_lag_*`), tensor cache, QA (`qa_diagnostics` ~90), plotting. Make features/alignment pure functions on frames; keep `finTs` as thin facade.
- [x] **Move plotting out of the data model** — `shunya/viz.py`, `viz` extra. (`plot_correlation_heatmap`, `plot_component_returns`; top-level `import matplotlib` / `seaborn` in `fints.py`; also `FinBTResults.plot`) → `shunya/viz/` (lazy import; matplotlib not required for API/cron runner).
- [x] **Delete intraday support** (CLAUDE.md: daily minimum). `timeframes.py` (428 lines: `BarSpec`, units SECONDS/MINUTES/HOURS, `bar_spec_is_intraday`, session isolation, `__monthly_then_year_resample`), `BarUnitLiteral`, `intraday_session_isolated_lag`, `BarIndexPolicy` branches. Large simplification; do before introducing the new date types so they aren't built around dead cases.
- [ ] **Shrink other kitchen-sink modules** (same SRP problem as `finTs`):
  - `data/timescale/alpaca_ingest.py` (~620; SQL ported in M6, module not split) — clients, calendar, bars, inactive assets, corp actions, factors, multi-mode sync. Split into Alpaca fetch (network only), DB writes (calendar / bars / actions / coverage statements) and orchestration (`ingest_bars`, `update_daily`, `run_ingest`).
  - `live/store.py` (~510; SQL ported in M6) — entire live persistence surface in one class. Split by aggregate: control/audit/heartbeat, books/sleeves/versions, runs/orders/ledger.
  - Under the 500-line budget, split only if they grow: `live/runner.py` (~479) — plan + submit + reconcile + control in one module (`plan_book` ~124, `tick` ~76).
  - [x] `api/schemas/models.py` (~771) — split into `api/schemas/{alphas,universes,backtests,data,market}.py`; import from `api.schemas`.
  - Under budget too: `api/alpha_assist.py` (~463) — prompting, JSON extract, lint glue, review.
- [x] **Dependency inversion at the data edge.** Done: `MarketDataSettings` (one cached env parse) replaces the per-module readers; `finTs` requires an injected `fundamental_data`; `shunya-live` CLI is the composition root that injects providers into `load_daily_fin_ts`. Original note: `finTs` falls back to concrete `default_fundamental_data_provider()`; define/keep `BarProvider`/`FundamentalsProvider` `Protocol`s in `shunya/ports/` and inject. Remove `os.environ` lookups inside `providers.py` / `market_data/resolve.py` / `market_data/constants.py` — read env once in a `Settings` object (`integration/alpaca_settings.py` already does this for Alpaca) and pass it in. Deduplicate feed parsing (`default_alpaca_data_feed_from_env` vs `env_alpaca_bar_upstream_id`).
- [x] **Package-level layering check.** Done: three import-linter contracts (`shunya ↛ api`, layers `live > algorithm > data`, `live ↛ data.timescale` except the CLI composition root), checked by `tests/test_import_contracts.py`. Original note: `api/` imports `shunya` and never the reverse today — lock that in with an import-linter contract in CI. Also: `shunya/live/` should depend on `algorithm` + `ports`, not on `data.timescale` (`live/store.py` → `apply_migrations` (removed in #20) / `AlpacaHistoricalMarketDataProvider`; `live/signals.py` → `SecCompanyfactsFundamentalProvider` + DSN via `os.environ`).
- [ ] **Repository/service split in `api/`.** Mix SQL + aggregation + response shaping in: `api/db_dashboard.py::compute_data_dashboard` (~240), `services/universe_return_analytics.py` (~176), `services/instrument_search.py`, `repositories/universes.py::universe_summary`, `data_service.compute_data_summary`. Split query / compute / DTO.
- [x] **Dead / ceremonial CrossSection DI.** Deleted (port, both adapters, contract test, docs). `ports/cross_section_ops.py` + `adapters/jax_cross_section_ops.py` + `adapters/numpy_cross_section.py` (~82 lines of reimplemented math) are unused by production `FinStrat` (hard-imports `cross_section`; CHANGELOG removed the inject arg). Only `tests/test_cross_section_backend_contract.py` consumes them. **Either delete the adapters/port or re-wire injection** — do not maintain dual numpy/JAX math for a dead path. If kept: one registry (`name → fn`) shared with `time_series` / `alpha_context` and a parametrized contract test.
- [ ] **Unify constraint semantics (triple stack).** Status: dict helpers ↔ JAX kernels are pinned by `test_vector_*_match_dict_helpers` (the dict helpers are now only test oracles). Open and needs a product decision: the live runner never applies the alpha's `ConstraintsConfig` (group caps, turnover, ADV), only `PortfolioRiskEngine`'s gross / single-name / buying-power checks, so live can trade what the backtest would have capped. Options: store `finbt.constraints` on the deploy and apply the JAX kernels per sleeve, or reject deploys whose backtest used constraints. Original note: Dict helpers in `targets.py` (`apply_group_gross_cap`, `apply_group_net_cap`, `enforce_turnover_budget`, `cap_deltas_by_adv`) ↔ JAX twins in `simulator.py` (comment admits they “mirror”) ↔ live `PortfolioRiskEngine.vet` (different caps: gross / single-name / buying power). Shared typed pipeline or golden parity tests so the three cannot drift silently.
- [x] **Stop private-attr reach-across.** `finTs.aligned_calendar` property. `FinBT` reads `ts._aligned_calendar` — expose a public calendar API on `finTs` instead.
- [x] **Encapsulation cleanup in `finTs`.** Defensive `getattr`s removed; test stubs set every attribute. Drop defensive `getattr(self, "_trading_axis_mode", …)` (and siblings) where `__init__` always sets the attrs; indicates partial-init / pickle debt.
- [x] **Delete empty `shunya/streaming/`** (only `__pycache__`, untracked) and the empty `__all__` stubs in `adapters/`, `ports/`, `api/`.
- [x] **Scrub ghost `oms` / `ems` references** — removed from `scripts/docstring_coverage.py` and this file's live/reconcile/market-data sections (streaming, L1 hub, micro-price, warm-up items dropped). CHANGELOG history left as is.
- [x] **#28 leftovers** ([#28](https://github.com/Kaushikdey647/shunya/issues/28)) — token renamed to `SHUNYA_API_ADMIN_TOKEN` / `X-Shunya-Admin-Token`; notification hub deleted. The UI `tradeDeskStore` mock (Portfolios / Risk pages, Add-to-portfolio modal) is deleted. Was: rename the trade-desk token (`SHUNYA_API_TRADE_DESK_TOKEN` / `X-Shunya-Trade-Desk-Token` in `api/settings.py`, `.env.example`, `SettingsPage.tsx`, configuration/http-api/glossary docs) and delete the dead notification hub (`api/services/notification_hub.py`, `notify_background.py`, its `api/worker.py` calls).

### D. Correctness & robustness
- [x] **`except Exception` audit.** Every remaining catch-all is a fault boundary with a `# noqa: BLE001 — reason` (kill switch fails closed, per-book/per-CIK isolation, workers, health checks, user alpha `exec`, provider calls re-raised as typed errors). Narrowed `fints` index check, DB-URL lookup, runtime-config read; removed the `tls_env` bare pass and the two routes that mapped any error to 400; HTTP 503s no longer echo exception text; kill-switch failures log tracebacks.
  - Not done on purpose: a `DataError`/`ConstraintBreach`/`BrokerError` hierarchy — no caller catches them distinctly yet; add one with its first `except`. Enforce with ruff `BLE` (G).
- [x] **Module-level mutable caches** — `ff_factors` uses `lru_cache` keyed by URL (the old cache ignored the URL); tunables cache is one atomically swapped `(time, value)` tuple. (`ff_factors._cache`, `api/tunable_config._cache_value` TTL) → `functools.lru_cache`/explicit cache object with invalidation; check thread-safety for the API workers.
- [ ] **`Dict[str, Any]` / `Any` hotspots** Status: typed `simulate` output, `FinBTResults` metrics / trade events, schema twins and env settings are done. The rest (store rows, `routers/live.py` responses, ingest) rides on SQL rows and lands with the M6 ORM models (#20–#24); `PanelAlignReport` / `PanelQADiagnostics.as_dict` stay custom because the report carries a `DatetimeIndex`. Original note: (~164 dict-Any, ~353 `Any` tokens in audited trees). Worst: `alpaca_ingest.py` (~30), `live/store.py` (~21), `serializer.py`, `live_bridge.py`, `api/runner.py`, `alpha_assist.py`. Replace boundary dicts with `TypedDict`/dataclasses: `PanelAlignReport.as_dict`, `PanelQADiagnostics.as_dict` → `dataclasses.asdict`; DB rows → row dataclasses; live HTTP (`routers/live.py`) return Pydantic models instead of `Dict[str, Any]`; `Any` cursor params → ORM sessions via M6 (#20–#24) rather than a hand-written `Cursor` Protocol; typed `simulate` / `_scan` outputs (today `Dict[str, jnp.ndarray]` / `Dict[str, np.ndarray]` with string keys).
- [x] **Typed `FinBTResults`.** Done: `TradeEvent` / `BacktestMetrics` dataclasses, `_build` split into pure helpers; `simulate` returns a `SimOutput` NamedTuple. `to_dict()` stays the JSON-shaped boundary. Original note: `trade_events: List[Dict[str, Any]]`, metrics/`to_dict` → `Dict[str, Any]`, fat `_build` (~141 lines) — replace the untyped bag + mega-builder with dataclasses / smaller pure helpers.
- [x] **Money/qty types** — resolved by renaming `slippage_pct` (a fraction, `0.0002` = 2 bps) to `slippage_frac` in `CostModel`; no `NewType`s.
- [x] **Validated Pydantic/`attrs` at trust boundaries only** (done with the B twin collapse: API models embed `FinStratParams` / `CostModel` / `ConstraintsConfig`); plain frozen dataclasses internally. Avoid double validation (API model + constructor) by making constructors accept the already-validated config objects (see B).
- [x] **Private-attr passthrough properties** (`FinStrat`: `_decay_mode` + `decay_mode` property ×N) → frozen dataclass `FinStratParams` held as one attribute; also fixes immutability and makes `jit` static args hashable in one place.
- [x] **Isolate lookahead features.** `Future_1d_Ret` deleted (nothing read it); `indicators.py` shrunk to name lists. Default full featurize adds `Future_1d_Ret` via `Close.shift(-1)` (`fints.py`); documented in `utils/indicators.py` but still easy silent leak if anything reads engineered columns. Keep off default research/live feature sets or gate behind an explicit opt-in.
- [x] **Stale API surface / docs coupling.** `decision.py` deleted (no production caller); `finstrat` error text no longer points at an API doc path. `decision.py` still documents / resolves removed `FinStrat.panel_at`; `finstrat.py` error text points at `api/alpha_dsl_reference.md` (library → API docs path). Refresh or delete.
- [x] **`import_ref` removed** — alphas are inline `source_code` only (migration 022; resolver/validator modules deleted).

### E. Performance
- [x] **Jit cache hygiene:** (documented on `_post_alpha_pipeline`; `decay`/`max_weight` are traced) `finstrat` jit has `static_argnames=(decay_mode, …, neutralization, …)` as strings — with enums, ensure they are hashable ints/`str`-enums so cache keys are stable; avoid recompiles from varying `num_groups`/`decay_window` (bucket or document).
- [ ] **Avoid repeated `pd.Timestamp(...).normalize()` and `DataFrame` copies in hot loops** (`align_universe` ~134 lines with ticker×calendar Python row lookups, `finbt_results._build` ~141 lines, `api/result_tune_filter.py` recomputes metrics — profile; convert once to NumPy at the boundary).
- [ ] **Cache the `ContextOhlcvTensorBundle`** keyed by an explicit panel version hash rather than invalidation calls scattered across methods (`_invalidate_context_ohlcv_tensor_cache`).
- [ ] **Batch SQL:** bulk upserts now run as SQLAlchemy executemany (insertmanyvalues batching). Still per row: `ingest_lib.ensure_symbols` (one `INSERT … RETURNING id` per ticker) — replace with one multi-row upsert `RETURNING ticker, id`. Consider `COPY` for the full-history bar backfill if it is slow.
- [ ] **Deduplicate hot-path helpers.** neutralization column map / missing-label checks appear in both `FinStrat.weights` and `FinBT`.

### F. Naming, readability & consistency
- [ ] **Rename class `finTs` → `FinTs`** (PEP8; peers are `FinBT` / `FinStrat` / `FinTsConfig`). Module stays `fints.py`; keep a temporary alias if needed for one release. Align exports in `shunya/__init__.py` / `data/__init__.py`.
- [ ] **Rename misleading `sector_*` constraint fields** (`sector_gross_cap_fraction`, `sector_cap_mode`, `sector_group_column`) — they apply to arbitrary group columns, not only sectors; pair with `group_net_cap_fraction` naming.
- [ ] **Align DSL vs kernel names** — kernels `tsdelay` / `tsstddev` vs facade `ctx.ts.delay` / `ctx.ts.std`; pick one vocabulary (or document the mapping once and stop growing both).
- [ ] **Rename or shrink `portfolio_manager.py`** — two free functions (`allocate_proportional_by_request`, `sum_target_maps`), no manager object; name oversells the role.
- [ ] **Logger / typing hygiene** — unify `_log` vs `_LOG` vs `logger`; migrate remaining `typing.Dict`/`List` in live/`fints`/ingest to builtin `dict`/`list`; prefer `exc` over mixed `as e` in `live_bridge`.
- [x] **Re-export enums from the owning module** — `data/__init__.py` re-exports `FeatureMode` from `fints` though the enum lives in `enums.py`.
- [ ] **No inline imports on hot paths** (team rule) — `live/signals.py`, fundamentals factory, universe market-cap helpers still import inside functions without a documented circular-dep reason.

### G. Tooling to keep it clean
- [ ] `ruff` (rules: `UP`, `B`, `SIM`, `BLE` for blind except, `PLR0913` max-args, `C901` complexity) + `mypy --strict` on `shunya/algorithm` and `shunya/time` first (`py.typed` already shipped).
- [ ] Golden/property tests (see Testing above) before the finTs split so the refactor is behaviour-pinned.
- [x] Import-linter contracts: `api ↛ shunya` reverse banned; `live ↛ data.timescale` (after DI); ports/adapters only depend downward.

### Suggested sequencing
1. ~~Delete dead code (intraday, `streaming/`)~~ — done.
2. ~~`DateLike`/`DateRange` + enums (A)~~ — done.
3. ~~Config objects (B)~~ — done; leftover splat/twins still open under B.
4. ~~`except Exception` audit (D) on `live/` first; scrub ghost `oms`/`ems` refs + dead `examples` import_ref + #28 leftovers~~ — done.
5. Delete or re-wire CrossSection adapters; isolate `Future_1d_Ret`; public calendar API.
6. Tooling + golden/property pins (G) before structural splits.
7. `finTs` split + viz move + other god-module shrinks + ports/Settings (C). The `api/` repository split and `live/store.py` shrink ride on the ORM port (M6).
8. Naming pass (F) once facades stabilize (`finTs` → `FinTs`, `sector_*` → group_*).
9. Perf items (E) after profiling.

---

## How to use this file

- Pick a **small vertical slice** (e.g. “reconciliation + one golden backtest”) per milestone.
- When an item ships, move it to `CHANGELOG.md` / `docs/` per repo conventions and strike it here or remove it.
