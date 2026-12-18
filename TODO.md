# Reliability & accuracy roadmap

Engineering backlog for **trustworthy backtests** and **broker-faithful execution** on the Alpaca-centric path (see `shunya/integration/alpaca_settings.py`, `shunya/algorithm/finbt.py`, `shunya/oms/`, `shunya/ems/`). Treat items as candidates to prioritize; link PRs when started.

---

## Principles

- **Parity**: Every assumption used in backtest (timing, prices, costs, constraints) should be traceable to a documented rule or a broker/API contract.
- **Evidence**: Prefer paper → small-live checks, reconciliation diffs, and golden tests over “feels right.”
- **Single source of truth**: Account, positions, and open orders should reconcile to Alpaca (or be explicitly marked stale with reason).

---

## Backtest fidelity (`FinBT`, `FinStrat`, `finTs`)

- [ ] **Document the simulation contract** — bar timestamps (open vs close), rebalance moment vs bar boundary, and how `FinStrat.weights()` rows map to fills (see `docs/concepts/pipeline-alpha-to-execution.md`, extend if gaps).
- [ ] **Align default costs with Alpaca** — commission schedule, regulatory fees, and whether backtest uses the same assumptions as paper/live (configurable, versioned defaults).
- [ ] **Slippage model** — explicit model (fixed bps, spread fraction, volume participation) and sensitivity runs; avoid implicit “perfect mid” unless documented.
- [ ] **Price basis** — define and test: last vs bid/ask vs bar close for notionals and fills; match what live `AlpacaExecutionAdapter` / desk uses for `prices` inputs.
- [ ] **Corporate actions** — document current behavior (none vs simplistic); if excluded, state impact on long-held backtests.
- [ ] **Intraday vs daily** — if `bar_spec_is_intraday` paths differ, add tests for session boundaries and `intraday_session_isolated_lag` behavior (`finbt.py`).
- [ ] **Constraint semantics** — sector/group caps, turnover budget, ADV participation: unit tests for edge cases (empty universe, single name, all NaN scores).
- [ ] **Determinism** — seed or fix any stochastic paths; record library versions in backtest job metadata for reproducibility.
- [ ] **Benchmark path** — ensure benchmark series uses same calendar and return definition as portfolio equity (`api/runner.py` benchmark block).

---

## Live & paper execution accuracy (`live/desk`, OMS, EMS, `alpaca-py`)

- [ ] **Order idempotency** — client order IDs: uniqueness, retries, and worker restarts without duplicate submissions.
- [ ] **Partial fills & cancels** — OMS state machine tests against Alpaca statuses; ensure `AlpacaOMSTradeStream` covers all relevant event types you rely on.
- [ ] **Fractional vs whole shares** — explicit policy per strategy/desk; reject or round with documented rules before submit.
- [ ] **Buying power & PDT** — surface Alpaca reject reasons to logs/metrics; optional pre-flight using account config APIs where available.
- [ ] **Extended hours** — if supported, explicit flag on orders and in risk checks; if not supported, block with clear errors.
- [ ] **Limit price / micro-price** — audit `ems/micro_price.py` and gateway rounding vs Alpaca tick constraints; add regression tests.
- [ ] **Warmup & race windows** — document `stream_warmup` and any sleep between subscribe and submit; reduce or replace with readiness signals where possible (`live/desk.py`).
- [ ] **Clock & timezone** — all scheduled cycles use market timezone explicitly; DST edge tests.

---

## Reconciliation & observability

- [ ] **Startup reconciliation** — on process start: pull positions + open orders from Alpaca; diff vs local OMS ledger; repair or alert (pattern similar to Nautilus “reconciliation_lookback” idea, implemented natively).
- [ ] **Periodic reconcile job** — optional cron/worker task: DB vs Alpaca positions for paper/live accounts.
- [ ] **Structured execution audit log** — intent → parent → child → fill chain with correlation_id (already partially there; ensure full trace in one queryable shape).
- [ ] **Metrics** — submit latency, fill rate, cancel/reject counts, slippage vs arrival mid (where L1 exists).
- [ ] **Alerting hooks** — stuck parent, unexpected position drift, stream disconnect > N seconds.

---

## Market data accuracy (routing, L1, bars)

- [ ] **Provenance everywhere** — ensure OHLCV and snapshots always carry `provenance` / upstream id for debugging mismatches (`market_router`, instrument APIs).
- [ ] **Backtest data vs live data** — document which provider feeds FinTs for jobs vs what Alpaca paper uses for execution prices; flag “research bar ≠ execution bar” scenarios.
- [ ] **L1 hub** — monitor `SymbolLimitExceeded` and hub health; document multi-tab limits (`SHUNYA_ALPACA_L1_MAX_SYMBOLS`).
- [ ] **Stale quotes** — optional max age for L1-driven UI or execution guardrails.

---

## Testing & validation

- [ ] **Golden backtest** — small fixed panel + alpha → committed expected metrics hash or narrow bounds (CI-friendly).
- [ ] **Paper soak tests** — scripted `shunya-paper` cycles against paper API in CI nightly or weekly (gated by secrets).
- [ ] **Mock Alpaca** — expand HTTP/WS mocks for order lifecycle edges (partial fill, replace, reject).
- [ ] **Property or fuzz tests** — target weights sum, gross/net bounds after `FinStrat` + caps.

---

## API & worker reliability

- [ ] **Backtest job idempotency** — duplicate job enqueue, worker retry: safe outcomes, no double broker calls if any future live hook exists in worker.
- [ ] **Timeouts** — worker kill hung backtests; API returns consistent job state.
- [ ] **Serialization limits** — tune `max_*_points` and document truncation impact on metrics (`api/runner.py`).

---

## Documentation & runbooks

- [ ] **“Truth table” doc** — one page: data source × environment (backtest / paper / live) × symbol type.
- [ ] **Incident runbook** — stream down, mass reject, reconcile drift: steps and rollback.
- [ ] **Config reference** — env vars affecting execution and backtest (`SHUNYA_ALPACA_*`, TLS, feeds) in single table.

---

## Research ↔ execution bridge (optional but high leverage)

- [ ] **Declared handoff format** — versioned JSON/schema for “targets as of T” from research lane consumed by desk/runner (weights, notionals, valid_until).
- [ ] **Pre-trade checks** — same risk rules callable from backtest post-pass and live `PortfolioRiskEngine` where possible (shared module, two callers).

---

## Future / non-blocking (revisit if venue or engine strategy changes)

- [ ] **Re-evaluate NautilusTrader** if/when a **maintained first-party Alpaca adapter** exists — then reassess backtest/live parity vs cost of owning `alpaca-py` stack.
- [ ] **Interactive Brokers** or other venues — only if product expands; Nautilus adapter coverage differs by venue.
- [ ] **Parquet / Arrow catalog** — optional storage format for bar replay without committing to a full engine migration.

---

## Code quality & refactor backlog

Evidence is from a survey of `shunya/` and `api/` (≈21k LOC). Order = suggested priority (cheap + high payoff first).

### A. Typed value objects & enums
- [ ] **`DateLike` → one parser.** 34 signatures take `str | pd.Timestamp` (`fints.py`, `providers.py`, `validation.py`, `timeframes.py`, `fundamentals.py`, `sec_facts_provider.py`, `decision.py`). Add `shunya/time/types.py`: `DateLike` alias + `to_session_date(x) -> pd.Timestamp` (normalized, tz-naive) and a frozen `DateRange(start, end)` that validates `start <= end` once. Public APIs accept `DateLike`, convert at the boundary, and internals take `DateRange`. Removes scattered `pd.Timestamp(x).normalize()` (`decision.py`, `companyfacts_derive.py`).
- [ ] **`StrEnum`s replacing `Literal`/bare `str`** (new `shunya/algorithm/enums.py`, `shunya/data/enums.py`):
  - `Neutralization` (none/market/group/sector/industry), `DecayMode`, `NanPolicy`, `TemporalMode` — currently `Literal`s in `finstrat.py` and duplicated in `schemas/fints_models.py`.
  - `BreachMode` (rescale/raise) — replaces `sector_cap_mode`, `constraints_mode`, `on_breach` (`targets.py` ×4), `constraints_on_breach` (`risk_engine.py`), `SectorCapModeLiteral`, `ConstraintsModeLiteral` (5 copies of one concept).
  - `GroupColumn` (Sector/Industry/custom) for `group_column` / `sector_group_column`; DataFrame column names (`"Ticker"`, `"Date"`, `"Sector"`, …) as constants in one module.
  - `Feed` (sip/iex) — `feed: str = "sip"` repeated ~20× in `alpaca_ingest.py`, `benchmark.py`, `api/`.
  - `OrderStatus`, `OrderSide`, `TimeInForce`, `RunStatus`, `BookStatus`, `JobStatus` — `live/store.py`, `live/broker.py`, `live/runner.py` (15 status literals), `api/routers/live.py`. `orders.py` already has `OrderSide(Enum)`; live code ignores it and uses `str`.
  - `ExecutionMode` (open/close) per CLAUDE.md agenda #3; `LiquidityTier` (100/200/500/1000) for scenarios (#6) — introduce as enums from day one.
  - `KillLevel`, `DurationBucket`, `MarketDataProvider`, `FundamentalSource` → enums for `.value`/iteration/exhaustive-match.
- [ ] **Single source of truth for enums** — API schemas (`api/schemas/models.py`) and `fints_models.py` import the core enums instead of redefining Literals. Note existing drift: `NeutralizationLiteral` omits `"group"` while `finstrat.Neutralization` has it.
- [ ] **Parse, don't validate** — drop the repeated `if x not in ("rescale","raise")` blocks (`finbt.py`, `finstrat.py`); `Enum(x)` raises on construction.

### B. Config objects instead of long parameter lists
- [ ] **`ConstraintsConfig` frozen dataclass** (sector gross cap, group net cap, turnover budget, ADV participation, breach mode) with `__post_init__` range checks. Shared by `FinBT.__init__` (14 params, ~40 lines of inline validation), `simulator.Constraints`, `risk_engine`, and the API request model.
- [ ] **`CostModel(commission, slippage_pct)`** — also the natural home for the Alpaca cost parity item above.
- [ ] **`finTs.__init__` (21 params)** → `FinTsConfig` (pydantic model already half-exists in `schemas/fints_models.py`; make it the constructor input rather than a parallel API-only copy).
- [ ] **`risk_engine.vet` (236 lines, 14 params)** → pipeline of small check objects (`Check.apply(ctx) -> Violation | None`), `VetRequest`/`VetResult` dataclasses. `orders.build`/`build_many` (14 params) → request dataclass.
- [ ] **`simulator._scan` (18 params)** → pytree/NamedTuple carry + params (also cleaner for JAX jit static args).

### C. Structure & dependency direction
- [ ] **Split `finTs` (1194 lines, god class).** Pieces: loading/validation (`_validate_provider_output`, `_ingest_raw_ohlcv`), feature engineering (`_add_features_*`), enrichment (`_attach_classifications`, `_attach_fundamentals`), calendar/alignment (`get_trading_calendar`, `align_universe`, `trading_distance`, `execution_lag_*`), tensor cache, QA, plotting. Make features/alignment pure functions on frames; keep `finTs` as thin facade.
- [ ] **Move plotting out of the data model** (`plot_correlation_heatmap`, `plot_component_returns`; `import matplotlib` at module top of `fints.py`) → `shunya/viz/` (lazy import; matplotlib not required for API/cron runner).
- [ ] **Delete intraday support** (CLAUDE.md: daily minimum). `timeframes.py` (428 lines: `BarSpec`, units SECONDS/MINUTES/HOURS, `bar_spec_is_intraday`, session isolation, `__monthly_then_year_resample`), `BarUnitLiteral`, `intraday_session_isolated_lag`, `BarIndexPolicy` branches. Large simplification; do before introducing the new date types so they aren't built around dead cases.
- [ ] **Dependency inversion at the data edge.** `finTs` imports concrete providers; define a `BarProvider`/`FundamentalsProvider` `Protocol` in `shunya/ports/` (dir exists, holds only 2 ports) and inject. Remove `os.environ` lookups inside `providers.py`/`resolve.py` — read env once in a `Settings` object (`integration/alpaca_settings.py` already does this for Alpaca) and pass it in.
- [ ] **Package-level layering check.** `api/` imports `shunya` (74 sites) and never the reverse today — lock that in with an import-linter contract in CI. Also: `shunya/live/` should depend on `algorithm` + `ports`, not on `data.timescale`.
- [ ] **Repository/service split in `api/`.** `api/db_dashboard.py::compute_data_dashboard` (241 lines of SQL + shaping) and `services/universe_return_analytics.py` (176-line function) mix SQL, aggregation, and response shaping; split query / compute / DTO. Remove raw `dsn` passing (`_fetch_latest_market_caps(dsn, …)`) in favor of an injected connection/pool.
- [ ] **Strategy/registry for alpha operators** (`time_series.py`, `cross_section.py`, `alpha_context.py`, the two `*cross_section_ops` adapters): one registry (`name → fn`) instead of parallel dispatch; verify numpy and JAX adapters against the same `ports/cross_section_ops.py` Protocol with a shared parametrized test.
- [ ] **Delete empty `shunya/streaming/`** (only `__pycache__`) and the empty `__all__` stubs in `adapters/`, `ports/`, `api/`.

### D. Correctness & robustness
- [ ] **49 `except Exception` / 11 bare-pass handlers.** Replace with specific exceptions; where swallowing is intended, log with `logger.exception`. Prioritize `live/`, `data/timescale/`, `api/routers/live*.py` (silent failure on a trading path is the worst case). Use `shunya/errors.py` as the base of a small hierarchy (`DataError`, `ConstraintBreach`, `BrokerError`).
- [ ] **Module-level mutable caches** (`ff_factors._cache`, `api/tunable_config._cache_value`) → `functools.lru_cache`/explicit cache object with invalidation; check thread-safety for the API workers.
- [ ] **`Dict[str, Any]` ×158 / `Any` hotspots** (`alpaca_ingest.py` 31, `live/store.py` 22, `live_bridge.py` 22, `serializer.py` 18). Replace boundary dicts with `TypedDict`/dataclasses: `PanelAlignReport.as_dict`, `PanelQADiagnostics.as_dict` → `dataclasses.asdict`; DB rows → row dataclasses (`live/store.py` already has some; `status: str` fields should be the enums above); `Any` cursor params (`cur: Any`/`cur: object`) → a `Cursor` Protocol.
- [ ] **Money/qty types** — `NewType` (`Qty`, `Notional`, `Bps`) or at least named units: `slippage_pct` is a *fraction* despite the name (docstring: `0.0002` = 2 bps); rename to `slippage_frac` or accept bps.
- [ ] **Validated Pydantic/`attrs` at trust boundaries only**; plain frozen dataclasses internally. Avoid double validation (API model + constructor) by making constructors accept the already-validated config objects (see B).
- [ ] **Private-attr passthrough properties** (`FinStrat`: `_decay_mode` + `decay_mode` property ×N) → frozen dataclass `FinStratParams` held as one attribute; also fixes immutability and makes `jit` static args hashable in one place.

### E. Performance
- [ ] **Jit cache hygiene:** `finstrat` jit has `static_argnames=(decay_mode, …, neutralization, …)` as strings — with enums, ensure they are hashable ints/`str`-enums so cache keys are stable; avoid recompiles from varying `num_groups`/`decay_window` (bucket or document).
- [ ] **Avoid repeated `pd.Timestamp(...).normalize()` and `DataFrame` copies in hot loops** (`align_universe` 142 lines, `finbt_results._build` 142 lines, `api/result_tune_filter.py` recomputes metrics — profile; convert once to NumPy at the boundary).
- [ ] **Cache the `ContextOhlcvTensorBundle`** keyed by an explicit panel version hash rather than invalidation calls scattered across methods (`_invalidate_context_ohlcv_tensor_cache`).
- [ ] **Batch SQL** in `alpaca_ingest.py` / `reference_sync.py` / `companyfacts_sync.py` (`execute_values`/`COPY`) — check for per-row inserts.

### F. Tooling to keep it clean
- [ ] `ruff` (rules: `UP`, `B`, `SIM`, `BLE` for blind except, `PLR0913` max-args, `C901` complexity) + `mypy --strict` on `shunya/algorithm` and `shunya/time` first (`py.typed` already shipped).
- [ ] Golden/property tests (see Testing above) before the finTs split so the refactor is behaviour-pinned.

### Suggested sequencing
1. Delete dead code (intraday, `streaming/`, remaining Yahoo remnants) → shrinks surface.
2. `DateLike`/`DateRange` + enums (A) — mechanical, wide, low risk.
3. Config objects (B) — fall out naturally once enums exist.
4. `except Exception` audit (D) on `live/` first.
5. `finTs` split + plotting move + ports (C).
6. Perf items (E) after profiling.

---

## How to use this file

- Pick a **small vertical slice** (e.g. “reconciliation + one golden backtest”) per milestone.
- When an item ships, move it to `CHANGELOG.md` / `docs/` per repo conventions and strike it here or remove it.
