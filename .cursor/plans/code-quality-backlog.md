# Code-quality backlog: phased plan (resumed)

Source: `TODO.md` → "Code quality & refactor backlog". Each phase is one branch; each step is one commit.
Stop and report after each phase (CLAUDE.md workflow). Nothing is pushed.

Decisions already taken: daily-only timeframes (no W/M/Y), `examples/` deleted, no GitHub issues filed.

## Status

| Phase | State | Commits (branch `refactor/delete-intraday-dead-code`) |
|---|---|---|
| 1. Delete dead code | Done | `4bb4ad7` daily-only timeframes, `5c816e7` drop examples/, `c90dad6` delete `scripts/bootstrap_example_alphas.py` |
| 2. Typed values (section A) | Done | `daa7f25` DateLike/DateRange, `62404a2` StrEnums (API schemas + live row dataclasses) |
| 3. Config objects (section B) | Done (on `main`, unpushed) | `3111f15` ConstraintsConfig/CostModel + `slippage_frac`, `91e9d5b` `finTs(FinTsConfig, ...)`, `4ec54d2` delete unused order layers + shrink risk engine (user chose deletion over a Check pipeline), `02b0922` FinStratParams + NamedTuple scan |
| 4. Exception/robustness audit (D) | Done (on `main`, unpushed) | `e3b8f47` except audit + HTTP error leaks, `f11aa71` remove `import_ref`, `d1afb30` ghost oms/ems scrub, `d9571c8` admin token rename + notification hub delete (#28) |
| 5. Tooling + pinning tests (G / #41) | Done on `main` | ruff + mypy config, `tests/test_lint_tooling.py`; golden/property already present |
| 6. Structure (C / #37) | Done on `main` | ingest/store/api splits + live ConstraintsConfig parity |
| 7. Performance (E / #39) | Pending | after profiling |
| Naming (F / #40) | Pending | after facades stabilize |
| Correctness leftovers (D / #38) | Pending | remaining `Dict[str, Any]` hotspots |

Verified at resume: 415 passed, 2 failed (Postgres-only: `test_settings_patch_roundtrip_database`,
`test_return_analytics_not_found`), `ui` `tsc -b` clean, `import shunya, api.main` OK.

Open follow-up from Phase 1: `import_ref` (`api/alpha_validation.py`) still only accepts
`examples.alphas.<module>:alpha`, which nothing ships. Remove it in Phase 3 or 4.

## Phase 3: Config objects (detailed)

3a. `ConstraintsConfig` (frozen dataclass, `shunya/algorithm/constraints.py` or `simulator.py`)
- Fields: `sector_gross_cap_fraction`, `sector_cap_mode`, `sector_group_column`, `group_net_cap_fraction`,
  `turnover_budget_fraction`, `adv_participation_fraction`, `constraints_mode`; range checks in `__post_init__`
  (moved from `FinBT.__init__` lines 103-115).
- `FinBT(fin_strat, *, cash, costs: CostModel, constraints: ConstraintsConfig, group_column, validate_finite_targets)`.
- `simulator.Constraints` built from it via one method; `risk_engine` reads the same object.
- `FinBtConfig` (pydantic, API boundary) gets `.to_constraints()` / `.to_costs()` instead of kwargs splatting.

3b. `CostModel(commission, slippage_frac)` — rename `slippage_pct` → `slippage_frac` (closes D "Money/qty types").
- API/stored payloads: accept the old key via `AliasChoices("slippage_frac", "slippage_pct")`; add a test
  re-validating an old stored payload.
- UI: `ui/src/api/types.ts`, `defaultConfigs.ts`, `BacktestConfigPanel.tsx`.

3c. `FinTsConfig` as `finTs.__init__` input (21 params) — promote `FinTsRequest` fields into it; API converts once.

3d. `risk_engine.vet` → `Check.apply(ctx) -> Violation | None` pipeline with `VetRequest`/`VetResult`;
`orders.build`/`build_many` → request dataclass.

3e. `simulator._scan` → NamedTuple carry + params; `FinStratParams` frozen dataclass replacing
private-attr passthrough properties; jit static-arg hygiene (E1).

Each step: docs (`docs/reference/*`, how-tos mentioning the kwargs) + `CHANGELOG.md` (breaking for
library callers) + TODO.md checkboxes, then `uv run pytest -q --ignore=tests/test_timescale_integration.py`
and `cd ui && npx tsc -b` when the UI is touched.

## Phases 4-7

Source of truth for open items: `TODO.md` → "Code quality & refactor backlog" (expanded 2026-12-18).
Each gets its detailed plan when it starts:
- 4: `except Exception` audit (`live/` → `data/timescale/` → `api/routers/live*`) on a `shunya/errors.py`
  hierarchy; module caches → `lru_cache`; `Dict[str, Any]` hotspots → TypedDict/dataclasses + `Cursor` Protocol;
  scrub ghost `oms`/`ems` refs; remove dead `examples.alphas` `import_ref`; isolate `Future_1d_Ret`.
- 5: ruff (`UP,B,SIM,BLE,PLR0913,C901`) with baseline, `mypy --strict` on `shunya/algorithm` + `shunya/time`,
  import-linter contracts, golden backtest hash + property tests.
- 6: `shunya/viz/`, finTs split behind a facade, shrink `alpaca_ingest` / `live/store` / `live/runner` /
  `api/schemas/models.py`, provider Protocols + Settings, api repo/service split, delete-or-wire
  CrossSection adapters, unify targets↔simulator↔risk constraint stack, public calendar API.
- 7: hot-loop Timestamp/copy removal, batched SQL, dedupe VWAP/neutralization helpers.
- Naming pass (TODO §F): `finTs`→`FinTs`, `sector_*`→group_*, DSL/kernel vocab, `portfolio_manager` rename —
  after facades stabilize (after or with Phase 6).
