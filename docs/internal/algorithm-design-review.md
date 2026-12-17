# Algorithm layer design review

Open issues in `AlphaContext`, `FinStrat`, `FinBT` and their callers. They were first collected while splitting out `FinBTResults`, then revised after the backtrader → JAX engine rewrite. Items resolved by that rewrite are listed at the end.

Severity: **bug** = wrong numbers today; **design** = structure that makes change risky; **cleanup** = dead or misleading code.

## Bugs

| # | Where | Issue |
|---|-------|-------|
| B1 | `finstrat._post_alpha_pipeline` (per-name cap) | `max_single_weight` clips each leg to ±cap and then rescales gross back to 1. Rescaling multiplies by ≥ 1, so clipped legs end up above the cap again. Verified on the old engine: notionals `[90, 5, 5]` with a 50% cap gives `[83.3, 8.3, 8.3]`. Needs an iterative clip/redistribute (water-fill). |
| B2 | `simulator._scan` (turnover / ADV) | The turnover budget and the ADV cap apply only once a previous target exists, so the first full build of the book is never constrained. This was kept from the backtrader engine for parity. |
| B3 | `simulator._scan` (ADV) | "ADV" is one bar's `close × volume` at the execution bar, not an average daily volume. It also uses bar T's volume to cap a fill at T+1's open. |
| B4 | `simulator._scan` (turnover) | Turnover and deltas are measured against the previous *targets*, not current positions. Price drift between rebalances is ignored, so reported turnover and the budget differ from what actually trades. |
| B5 | `simulator._scan` (fills) | Targets are sized on bar T's close equity and filled at T+1's open as fractional shares, with no cash or margin check. Gaps can push cash negative or overshoot gross; live OPG orders use whole shares and can be rejected. Track realised leverage per bar, or model rejection. |
| B6 | `finbt_results.py` metrics | `avg_daily_return_pct` is a per-bar mean, but the key says "daily". The API and UI consume the key, so a rename needs a migration. |
| B7 | [shunya/data/validation.py:136](../../shunya/data/validation.py) | The non-grid branch of the strict OHLCV coverage check uses `ts_min` / `ts_max`, which are never defined (ruff F821). Any panel that reaches it raises `NameError` instead of the intended range error. |

## Design

| # | Where | Issue |
|---|-------|-------|
| D1 | `FinBT` vs live constraints | `FinBT` applies group gross/net caps, the turnover budget and the ADV cap. The live runner applies only `PortfolioRiskEngine` (gross / single-name / buying power). Backtest and live books therefore diverge whenever those caps are set. Move both onto one constraint set. |
| D2 | `FinBT._sim_grid` | `FinBT` still requires finite OHLCV for every ticker on the whole calendar (inherited from backtrader). The mask-based engine could hold positions through gaps and handle listings and delistings. CLAUDE.md wants delisted symbols usable inside their coverage window; today they force an aligned or dropped universe. |
| D3 | `FinBT.__init__` / `FinStrat.weights` | For `neutralization="group"`, `FinBT` silently defaults `group_column="Sector"`, which turns "group" into an alias of "sector". The `FinStrat` config schema also maps stored `"group"` to `"sector"`. Pick one meaning. |
| D4 | `FinBT.__init__` | Eleven loose constraint kwargs, two "mode" knobs (`sector_cap_mode`, `constraints_mode`), and `group_net_cap_fraction` silently reuses `sector_group_column`. Group them into one validated config (`simulator.Constraints` / `FinBtConfig`). |
| D5 | `api/result_tune_filter.py` | It re-implements most of `FinBTResults._build` (periods per year, drawdown length, Sharpe, turnover) to trim at `BACKTEST_TEST_START`. Replace it with `FinBTResults.to_dict(end=cutoff)` and delete the module. |
| D6 | `ports/backtest_engine.py` | `BacktestEngine.run_backtest` returns an untyped `dict`. It should return `FinBTResults`, with `.to_dict()` called at the serialization edge. |
| D7 | `finbt_results.py` | Building results calls `compute_ff_single_factor`, which fetches Fama-French factors, so `.metrics` alone triggers I/O. Make factor regressions lazy or opt-in. |
| D8 | Execution modes | CLAUDE.md requires `open` (OPG at T+1) and `close` (CLS at T) modes. The simulator hard-codes next-open fills. With the scan, close mode is a small change (fill at `close_t`, on the pre-close dataset). |
| D9 | `FinBT._sim_grid` | Reads the private `fin_ts._aligned_calendar`. Expose it on `finTs`. |
| D10 | `FinBT._build_results` | Builds Python lists of dicts (targets per bar, one dict per fill) for `FinBTResults`; at about 1,500 × 500 this is roughly 1 s of a 2 s run. Keep arrays in `FinBTResults` and build dicts only at serialization. |
| D11 | `ctx.cs` NaN contract | `cs.rank` maps NaN to 0.5 and the other cs ops map NaN to 0. A `ts.*` op applied after a `cs.*` op therefore treats warm-up and gap cells as real data (e.g. `ts.mean(cs.rank(x), 5)`). Consider keeping NaN through `cs` and applying the fill only at the end of the pipeline. |
| D12 | `AlphaSeries` ergonomics | No comparison operators and no `jnp` interop: conditionals need `.data` (`jnp.where(a.data > b.data, ...)`). Add `__gt__`/`__lt__` etc. and a `ctx`-level `where`. |

## Cleanup

| # | Where | Issue |
|---|-------|-------|
| C1 | `shunya/ports/cross_section_ops.py`, `shunya/adapters/jax_cross_section_ops.py`, `shunya/adapters/numpy_cross_section.py`, `tests/test_cross_section_backend_contract.py` | The pluggable cross-section backend is no longer used (`FinStrat` calls the row-wise kernels directly). Delete them, plus their sections in `docs/reference/python/ports-adapters.md` and ADR 001. |
| C2 | `finbt_results.py` and `api/result_tune_filter.py` periods-per-year | The `SECONDS`/`MINUTES`/`HOURS` branches are dead (daily is the minimum timeframe) and the logic is duplicated in two modules. |
| C3 | `alpha_context.py` (`FunNamespace`) | Properties are installed by mutating the class at import time. The existing static `.pyi` under `api/alpha_editor_stubs` could give completion without the side effect. |
| C4 | `examples/alpha_benchmark_oex.ipynb` | Still uses yfinance, `curl_cffi` impersonation and `verify=False`, and imports a removed `YFinanceFundamentalDataProvider`. It violates the Alpaca-only agenda and will not run. |
| C5 | `shunya/utils/indicators.py` | `IX` / `IX_LIVE` / `STRATEGY_FEATURES` row-index helpers belong to the removed `panel_at` path. Only `finTs` feature engineering still reads `STRATEGY_FEATURES`. |
| C6 | `FinStrat._decay_gaps` | For `temporal_mode="elapsed_trading_time"`, a Python loop calls `fin_ts.trading_distance` once per rebalance bar. Vectorize it over the calendar. |

## Resolved by the JAX engine rewrite

| Was | Resolution |
|-----|------------|
| Backtrader per-bar loop; O(T²) context rebuild; numpy `ts.*` loops; per-ticker Python decay | The alpha runs once on a whole-panel `AlphaContext`. `ts.*` and `cs.*` are jitted. Decay, truncation, neutralization and scaling are one jitted function (`FinStrat.weights`). Fills and accounting are one `lax.scan` (`shunya/algorithm/simulator.py`). |
| Mutable decay state on `FinStrat`; `reset_pipeline_state` coupling | `FinStrat` is stateless; live and backtest both read `weights()`. |
| 130-line `_FinBTStrategy.next`; repeated `group_labels_at`; `except Exception: pass`; silent `except ValueError: return` | Constraints are vector kernels with tests against the `targets.py` helpers. Group labels are built once per run. Skipped bars are explicit in `SignalPanel.rebalance`. |
| `fs._ts` access; `FinBT(fin_strat, fin_ts)` identity check | `FinStrat.fin_ts`; `FinBT(fin_strat, ...)`. |
| Backtrader analyzers disagreeing with trimmed metrics | Analyzer outputs removed. |
| `ctx.cs` returned only the last bar (lookahead on a panel); name clash with the ports protocol | `cs.*` is row-wise and returns `(time, n)`; the class is renamed `CrossSectionNamespace`; `.latest` / `__getitem__` are removed. |
| Dead shims: `panel_at`, `scores()`, `pass_(daily_indicators)`, `jit_algorithm`, `panel_columns`, unused `ts`/`_prev_exec_dt` locals | Deleted with the per-bar API. |
| `PortfolioConstructionService` / blend managers built on the per-bar API | Deleted; live keeps `sum_target_maps` / `allocate_proportional_by_request`. |
| `feature_names` docstring said "sorted" | Fixed. |
