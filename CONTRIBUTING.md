# Contributing

This document explains how the framework is structured and how to add features safely.

## Core architecture

The project has a clean data -> signal -> sizing -> execution split:

```mermaid
flowchart LR
    dataProviders[shunya.data.providers] --> finTsObj[shunya.data.fints.finTs]
    finTsObj --> finStratObj[shunya.algorithm.finstrat.FinStrat]
    finStratObj --> finBtObj[shunya.algorithm.finbt.FinBT]
    finBtObj --> simulator[shunya.algorithm.simulator]
    finStratObj --> targetsMod[shunya.algorithm.targets]
    finStratObj --> liveRunner[shunya.live.runner daily cron]
```

Market data comes only from Alpaca (stored in TimescaleDB by `shunya-timescale`); the live runner trades once per day through Alpaca REST. See [Architecture](https://kaushikdey647.github.io/shunya/concepts/) for the full picture.

### Module responsibilities

- `shunya/data/providers.py`
  - `MarketDataProvider` contract and the live Alpaca bars provider.
- `shunya/data/timescale/`
  - Ingest CLI (`shunya-timescale`), SQL migrations, `TimescaleAlpacaProvider` (stored bars adjusted at read time), SEC reference sync and `sec_facts` fundamentals.
- `shunya/data/fints.py`
  - `finTs` facade: downloads bars, builds the canonical (`Ticker`, `Date`) panel, owns the calendar and tensor cache.
  - Pure helpers: `panel_features.py` (provider checks, features, classifications), `panel_align.py` (`align_universe`, QA), `panel_tensors.py` (dense AlphaContext tensors).
- `shunya/algorithm/finstrat.py`
  - Alpha pipeline: builds `AlphaContext`, computes raw scores, then optional decay, truncation, neutralization, and scaling.
- `shunya/algorithm/alpha_context.py`
  - Alpha authoring interface (`ctx.open/high/low/close/vwap/volume/trade_count`, `ctx.ts.*`, `ctx.cs.*`).
- `shunya/algorithm/finbt.py`
  - Daily backtest: whole-panel `FinStrat.weights()` fed to the jitted simulator in `shunya/algorithm/simulator.py`.
- `shunya/algorithm/portfolio_manager.py`
  - Live sleeve netting helpers (`sum_target_maps`, `allocate_proportional_by_request`).
- `shunya/algorithm/backtest_config.py`
  - Frozen `CostModel` and `ConstraintsConfig` shared by `FinBT`, the simulator and the API request model.
- `shunya/algorithm/risk_engine.py`
  - `PortfolioRiskEngine.vet`: live pre-trade checks (gross, single-name, buying power).
- `shunya/algorithm/targets.py`
  - Shared target/delta/cap helpers used in backtest and live-style paths (gross/net caps, turnover budgets, ADV caps).
- `shunya/live/`
  - Daily cron runner (`shunya-live`): books/sleeves, signals, OPG order submission, kill switch, Postgres ledger.
- `shunya/utils/indicators.py`
  - Dataframe feature names and compatibility constants.

## Design principles

- Keep logic shared between backtest and trading where possible (`targets.py`).
- Validate inputs at module boundaries and fail fast with clear errors.
- Preserve deterministic behavior (explicit fallbacks for missing classifications).
- Keep production-side operations observable (warnings and structured reports).
- Prefer pure functions for transforms and stateful classes only for orchestration.
- Preserve backtest/live parity by keeping risk controls in shared helper modules. A constraint implemented twice (dict helper in `targets.py` and JAX kernel in `simulator.py`) needs a parity test.

## Coding standards

These are enforced in review. Existing code that breaks them is tracked in `TODO.md` ("Code quality & refactor backlog"); don't add new violations, and when you find one you won't fix in your change, add or extend a `TODO.md` entry.

### Types and values

- Python 3.12+, type hints on every public function, method and class. Use builtin generics (`dict`, `list`, `X | None`), not `typing.Dict` / `List` / `Optional`.
- **Closed vocabularies are `StrEnum`s in `shunya/enums.py`.** No `Literal[...]` or bare `str` for modes, statuses or sides, and no redefinitions in `api/schemas` or `fints_models.py`: import the core enum. Parse with `Enum(x)` at the boundary instead of `if x not in (...)` checks. Values owned by Alpaca (order status, time in force) stay as stored strings.
- **Dates go through `shunya/time/types.py`.** Public APIs accept `DateLike` and convert once with `to_session_date`; internals take `pd.Timestamp` or a `DateRange` (validates `start <= end`). Don't scatter `pd.Timestamp(x).normalize()`.
- **No `Dict[str, Any]` across module boundaries.** Use a frozen dataclass, `TypedDict` or `NamedTuple` for rows, results and reports; return Pydantic models from HTTP routes. `Any` needs a reason.
- Name units in identifiers: `_usd`, `_frac` (0.0002 = 2 bps), `_bars`. Constraint fields that apply to any group column are `group_*`, not `sector_*`.

### Configuration and parameters

- **More than ~6 parameters means a config object.** Use a frozen dataclass or frozen Pydantic model with range checks in `__post_init__` / validators (`CostModel`, `ConstraintsConfig`, `FinTsConfig`, `FinStratParams`). Pass the object through; don't re-list its fields as kwargs further down.
- **Validate once.** Pydantic at trust boundaries (HTTP, env, files); plain frozen dataclasses inside. Constructors take already-validated config objects instead of re-validating a parallel schema.
- **Read environment variables once** in a settings object (see `shunya/integration/alpaca_settings.py`) and inject it. No `os.environ` lookups inside providers, helpers or hot paths.
- No module-level mutable caches. Use `functools.lru_cache` or an explicit cache object with invalidation, and check thread safety for API workers.

### Structure and dependencies

- **Dependency direction:** `api → shunya`, never the reverse. `shunya/live/` depends on `shunya/algorithm` and `shunya/ports`, not on `shunya/data/timescale`. Layers run `shunya.live > shunya.algorithm > shunya.data`. These rules are `[tool.importlinter]` contracts in `pyproject.toml`, checked by `tests/test_import_contracts.py` (`uv run --extra dev lint-imports` for the full report); an `ignored_imports` entry needs a reason comment. Concrete providers are injected by the caller (the API factory, the `shunya-live` CLI), not constructed as fallbacks inside library classes. Environment variables are parsed once into a settings object (`AlpacaRuntimeSettings`, `MarketDataSettings`), not read ad hoc inside providers.
- **One responsibility per module.** Aim for under ~500 lines per module and ~60 lines per function; split load / compute / present instead of growing a god class. In `api/`, keep SQL (repositories), computation (services) and response shaping (schemas) separate, and inject a connection or session instead of passing raw DSNs.
- **No reaching into private attributes** of another object (`obj._calendar`); add a public accessor.
- **No plotting in data or result models.** Plotting lives in `shunya.viz` (the `viz` extra); the API and cron runner must not import it.
- **Keep imports at the top of the module.** An inline import needs a documented circular-dependency reason.
- **Delete dead code** instead of keeping unused ports, adapters, compatibility aliases or shims for removed providers. Scheduling is daily at minimum: no intraday bar specs, streaming or OMS/EMS layers.
- **No lookahead features** (anything using `shift(-n)`) in `finTs` feature engineering; labels for research belong in the research code that needs them.

### Errors and logging

- **No `except Exception` or bare `except: pass`** in new code. Catch the specific exceptions; if swallowing is intended, log it with `logger.exception` and say why. Domain errors derive from `shunya/errors.py`.
- One logger per module: `logger = logging.getLogger(__name__)`. Bind exceptions as `exc`. Never log secrets or tokens.

### Naming

- Classes are `CapWords` (`FinBT`, `FinStrat`, `FinTsConfig`); functions and modules are `snake_case`. Names describe the role: a module of two free functions is not a `*_manager`.
- One vocabulary per concept: don't add a second name for an existing kernel or operator (for example `tsstddev` vs `ctx.ts.std`) without documenting the mapping.
- Use explicit finance names (`targets_usd`, `deltas_usd`, `gross_cap`).

### JAX

- Jitted functions take pytrees (`NamedTuple`) for carries and parameters, not long argument lists. Static arguments must be hashable (`str` enums, ints, tuples) and their recompile keys documented.
- Convert pandas to NumPy once at the boundary; no per-row Python lookups or repeated `DataFrame` copies in hot loops.

### Docs and tests

- Update docs and tests in the same change (see [PR checklist](#pr-checklist)).
- Non-trivial logic leaves a runnable check behind. Pin behavior with a golden or property test before refactoring a module structurally.

## Adding a new feature

Use this sequence to avoid regressions:

1. Define scope and API
   - Decide whether this is data-layer, signal-layer, target-layer, portfolio-layer, or execution-layer.
   - Add parameters with conservative defaults.
2. Implement in shared modules first
   - If both `FinBT` and the live runner need behavior, add helper(s) in `targets.py` or a shared module.
3. Wire into orchestrators
   - Add to `FinBT` (vectorized kernel in `simulator.py`) and/or the live runner.
   - Surface decisions/warnings in reports.
4. Add tests
   - Unit tests for helper functions.
   - Behavioral tests for `FinBT` and the live runner as appropriate.
5. Update docs
   - Update the relevant page under `docs/` (and `mkdocs.yml` nav) in the same change.

## Common extension recipes

### 0) Add or modify a market data provider

- Implement `MarketDataProvider.download(ticker_list, start, end, *, bar_index_policy=None) -> DataFrame` (daily bars only).
- Keep provider output contract stable:
  - index is `DatetimeIndex`, named `"Date"`, normalized per `bar_index_policy` (timezone + naive vs aware)
  - single ticker returns flat OHLCV columns
  - multiple tickers return MultiIndex columns as `(Ticker, Field)`
- Required OHLCV fields per symbol are `Open`, `High`, `Low`, `Close`, `Volume`.
- For strict workflows, prefer fail-fast semantics on missing symbols (current Alpaca provider behavior).
- Keep classification coupling explicit in call sites (`classifications` / SEC reference sync).

### 1) Add a new feature column to panels

- Add computation in `shunya/data/panel_features.py::add_full_features`.
- Update `shunya/utils/indicators.py` constants and ordering.
- Add tests ensuring the column exists and is numeric/usable.
- Never use future rows (`shift(-n)`); the panel feeds live signals.

### 2) Add a new neutralization/control mode

- Add cross-sectional transform in `cross_section.py` or helper in `targets.py`.
- Integrate in `FinStrat.weights()` (the jitted `_post_alpha_pipeline`) and/or the pre-trade enforcement path. Kernels run on `(time, n)` panels row by row.
- Add tests for shape checks and edge behavior (all zeros, NaNs, one-name universe).

### 3) Add broker/execution safeguards

- Put broker-facing behavior in `shunya/live/` (Alpaca REST only); pre-trade limits go in `PortfolioRiskEngine`.
- Keep order ids deterministic so a re-run tick cannot double-submit.

### 4) Add risk constraints

- Implement reusable math in `targets.py`.
- Add the knob to `ConstraintsConfig` (with a range check) and wire it into the simulator kernel, and/or into `RiskVetConfig` for the live runner's `PortfolioRiskEngine`.
- Prefer deterministic `rescale` defaults; support `raise` for strict workflows.

### 5) Trading-time axis changes

- Keep the default behavior backward-compatible unless the change is explicitly intended to be breaking:
  - `FinTsConfig(..., trading_axis_mode="observed")` follows observed panel timestamps.
  - `FinTsConfig(..., trading_axis_mode="canonical")` uses canonical US-equities trading bars.
- Use `shunya.data.timeframes` helpers for new time-axis logic:
  - `build_trading_calendar(...)`
  - `timestamp_is_on_trading_grid(...)`
  - `trading_time_distance(...)`
- For stricter provider contracts, use `strict_trading_grid=True` in `FinTsConfig` to reject off-grid timestamps and missing in-session bars.
- For strategy decay semantics:
  - `FinStratParams(temporal_mode="bar_step")` = one-step-per-bar.
  - `FinStratParams(temporal_mode="elapsed_trading_time")` = advance decay by trading-time distance.
  - `FinStrat.weights()` computes the decay gaps from the panel calendar; no caller wiring needed.

## Documentation site (MkDocs)

Guides live under **`docs/`** with navigation in **`mkdocs.yml`**. Before pushing doc changes, run **`uv run mkdocs build --strict`** from the repo root (with the **`docs`** dependency group installed via **`uv sync --group docs`**).

The live site is built by **`.github/workflows/docs.yml`** and must be served from **GitHub Pages → Build and deployment → Source: GitHub Actions**. If Source is set to **Deploy from a branch**, GitHub runs **Jekyll** on the Markdown tree and the **Material sidebar disappears** (plain centered layout). See **`docs/how-to/docs-site.md`** for the fix and local preview commands.

## Testing expectations

Run (same as [`README.md`](README.md); add `-q` for quieter output):

```bash
uv sync --extra dev
# optional: `--extra notebook` for `ipykernel`, or `uv sync --all-extras`
uv run pytest -q --ignore=tests/test_timescale_integration.py
# Tooling (#41): ruff + mypy --strict on shunya/algorithm and shunya/time
uv run ruff check shunya/algorithm shunya/time
uv run mypy shunya/algorithm shunya/time
uv run --extra dev lint-imports
```

Tests that need Postgres are marked `timescale`; they run against `DATABASE_URL` or a testcontainer (`SHUNYA_RUN_TIMESCALE_CONTAINER=1`). There is no live Alpaca access in tests: use fakes that mirror alpaca-py response shapes.

When changing critical paths, add tests in relevant files:

- Data layer: `tests/test_fints_classification.py`
- Data providers/contracts: `tests/test_providers.py`
- Data QA: `tests/test_data_qa.py`
- Signal/pipeline: `tests/test_finstrat.py`, `tests/test_cross_section.py`
- Operator libraries: `tests/test_time_series.py`, `tests/test_logical_ops.py`, `tests/test_group_ops.py`
- Backtest behavior: `tests/test_finbt.py`
- Target/risk helpers: `tests/test_targets.py`, `tests/test_constraints.py`
- Portfolio: `tests/test_portfolio_manager.py`
- Live risk checks: `tests/test_risk_engine.py`
- Timescale ingest / providers / SEC: `tests/test_timescale/`
- Live runner: `tests/test_live/`

## PR checklist

- [ ] Inputs validated and errors are actionable.
- [ ] Shared logic reused across `FinBT` and the live runner where applicable.
- [ ] Warnings/reporting updated for new risk/execution behavior.
- [ ] Reconciliation behavior tested for residual and remediation paths when you change execution code.
- [ ] Follows [Coding standards](#coding-standards): no new `except Exception`, `Dict[str, Any]` boundary, `Literal` vocabulary, long parameter list, inline import or reverse dependency.
- [ ] Poor design you found but didn't fix has a `TODO.md` entry.
- [ ] Tests added/updated and passing.
- [ ] User-facing **`docs/`** updates and **`mkdocs.yml` → `nav`** when navigation or behavior changes; **`uv run mkdocs build --strict`** passes.

## Notes on market data and fundamentals

- Alpaca is the only market data source; daily history uses the SIP feed (IEX only as a fallback).
- Classification / SIC comes from SEC reference sync (`sync-reference`); fundamentals from SEC companyfacts (`sec_facts`), visible from the session after the filing date.
- Never filter historical data by current tradability (`is_alpaca_tradable`): that introduces survivorship bias.
