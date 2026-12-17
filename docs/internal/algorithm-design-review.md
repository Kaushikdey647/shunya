# Algorithm layer design review

Issues found while splitting `FinBTResults` out of `FinBT`. They cover `AlphaContext`, `FinStrat`, `FinBT` and their callers. Nothing below is fixed yet. Line numbers are as of the `refactor/finbt-results` branch.

Severity: **bug** = wrong numbers today; **design** = structure that makes change risky; **cleanup** = dead or misleading code.

## Bugs

| # | Where | Issue |
|---|-------|-------|
| B1 | [finstrat.py:37](../../shunya/algorithm/finstrat.py), `_apply_max_weight_rescale` | `max_single_weight` clips each leg to ±lim and then rescales gross back to `capital`. Rescaling multiplies by ≥ 1, so clipped legs end up above the cap again. Verified: notionals `[90, 5, 5]`, capital 100, cap 50% gives `[83.3, 8.3, 8.3]`. It needs an iterative clip/redistribute, or a closed-form water-fill. |
| B2 | [finbt.py:130-163](../../shunya/algorithm/finbt.py) | The turnover budget and the ADV cap are skipped on the first rebalance (`and self._prev_targets`). The initial full build of the book is never constrained. |
| B3 | [finbt.py:137-163](../../shunya/algorithm/finbt.py) | "ADV" is one bar's `Close * Volume` at the execution date, not an average daily volume. It also uses bar T's volume to cap a fill at T+1's open, which is a mild look-ahead on the cap itself. |
| B4 | [finbt.py:130](../../shunya/algorithm/finbt.py) | Turnover and deltas are measured against the previous *targets*, not current positions. Price drift and partial fills are ignored, so the reported turnover and the turnover budget differ from what actually trades. |
| B5 | [finbt.py:89-208](../../shunya/algorithm/finbt.py) | Targets are sized on bar T's `broker.getvalue()` (T close) and filled at T+1's open. Large gaps can make `order_target_value` reject or over-buy against cash. Nothing records rejected or margin orders: `notify_order` only logs `Completed`. |
| B6 | [finbt_results.py:217](../../shunya/algorithm/finbt_results.py) | The metric `avg_daily_return_pct` is a per-bar mean, not a daily one. The label in `plot()` says "per bar" but the key says "daily". The API and UI consume the key, so a rename needs a migration. |

## Design

| # | Where | Issue |
|---|-------|-------|
| D1 | `FinStrat` (whole class) | A god object. It does panel access (`panel_at`, `tickers_at`, `group_labels_at`), `AlphaContext` construction (two code paths: tensor bundle and a pandas fallback), alpha execution, **mutable** decay state, cross-section processing and gross sizing. Split it into: a context builder (`finTs` → `AlphaContext`), the alpha callable, and a stateless post-processor (`process_raw_scores`) that takes decay state explicitly. |
| D2 | [finstrat.py:142-144](../../shunya/algorithm/finstrat.py) | Decay state (`_ema_prev`, `_linear_hist`, `_last_decay_timestamp`) lives on the strategy instance. One `FinStrat` cannot serve two runs at once. `FinBT.run` has to call `reset_pipeline_state()`, and live replays from scratch ([live/signals.py:114](../../shunya/live/signals.py)). |
| D3 | [finstrat.py:404](../../shunya/algorithm/finstrat.py), `context_at` | Every bar rebuilds the full history `[0..T]` and copies it to device. A backtest is O(T²) in copies, and the alpha sees a new array shape each bar, so any `jax.jit` inside operators retraces per bar. Build the tensors once and slice per bar, or evaluate the alpha once over the whole panel (alphas are already causal over `(time, n)`). |
| D4 | [finstrat.py:533](../../shunya/algorithm/finstrat.py), `_apply_ema_decay` / `_apply_linear_decay` | Python per-ticker loops with a device→host `float()` per element, every bar. These should be vectorised over a ticker-indexed array. |
| D5 | [finbt.py:83-210](../../shunya/algorithm/finbt.py), `_FinBTStrategy.next` | A 130-line method that mixes signal calls, four constraint passes, bookkeeping (targets, exposure, turnover, groups) and order submission. Constraints should be one pure `apply_constraints(targets, prev, ctx) -> targets` shared with the live runner. Live currently skips them entirely ([live-trading.md](../concepts/live-trading.md) "v1 limits"), so backtest and live diverge. |
| D6 | [finbt.py:106,112,122,189](../../shunya/algorithm/finbt.py) | `group_labels_at` is called up to four times per bar for the same `(dt, names)`, each time through per-row `df.loc`. |
| D7 | [finbt.py:87,143,253,339](../../shunya/algorithm/finbt.py), [live/signals.py:114](../../shunya/live/signals.py) | Callers reach into private state: `fs._ts`, `fin_strat._ts is not fin_ts`, `fin_ts._aligned_calendar`. `FinBT(fin_strat, fin_ts)` takes `fin_ts` only to assert identity. Expose `FinStrat.fin_ts` and drop the argument. |
| D8 | [finbt.py:270-290](../../shunya/algorithm/finbt.py) vs [finstrat.py:114](../../shunya/algorithm/finstrat.py) | Neutralization validation is split between `FinStrat` and `FinBT`. `FinBT` silently defaults `group_column="Sector"` for `neutralization="group"`, which makes the error at [finbt.py:104](../../shunya/algorithm/finbt.py) unreachable and turns "group" into an alias of "sector". |
| D9 | `FinBT.__init__` | Eleven loose constraint kwargs, two "mode" knobs (`sector_cap_mode`, `constraints_mode`), and `group_net_cap_fraction` silently reuses `sector_group_column`. Group them into one validated constraints config, for example the existing Pydantic `FinBTConfig` in `shunya/schemas/fints_models.py`. |
| D10 | [api/result_tune_filter.py:31-155](../../api/result_tune_filter.py) | It re-implements most of `FinBTResults._build` (periods per year, drawdown length, Sharpe, turnover) to trim the window at `BACKTEST_TEST_START`. Both copies must stay in sync by hand. Replace it with `FinBTResults.to_dict(end=cutoff)` and delete the module. |
| D11 | [ports/backtest_engine.py](../../shunya/ports/backtest_engine.py) | `BacktestEngine.run_backtest` returns an untyped `dict[str, Any]`. It should return `FinBTResults` (or a protocol for it), and the API should call `.to_dict()` at the serialization edge. It was kept as a dict in this change to limit churn in `api/runner.py`, the tune filter and their tests. |
| D12 | [finbt_results.py:319](../../shunya/algorithm/finbt_results.py) | Building results calls `compute_ff_single_factor`, which fetches Fama-French factors. `.metrics` alone therefore triggers I/O. Make factor regressions lazy or opt-in. Results now cache per `include_pre_execution` to limit repeat fetches. |
| D13 | backtrader analyzers vs own metrics | Both are computed: the `analyzer_*` keys and the trimmed metrics. The analyzers use untrimmed equity and backtrader's own annualisation, so the two disagree. Pick one source; the trimmed metrics are what the UI shows. |
| D14 | Execution modes | `CLAUDE.md` requires `open` (OPG at T+1) and `close` (CLS at T) modes, each with a matching dataset. `FinBT` hard-codes backtrader's next-open fill, and `FinStrat` has no mode field. |
| D15 | `alpha_context.CrossSectionOps` vs `ports.cross_section_ops.CrossSectionOps` | Two unrelated classes share one name (the user-facing `ctx.cs` namespace and the pluggable backend protocol). `finstrat.py` imports one while `alpha_context` defines the other. |
| D16 | `ctx.cs.*` return types | Time-series ops return `AlphaSeries`, but cross-section ops return a bare 1D `jnp.ndarray` of the latest bar. You cannot chain `ts.*` after `cs.*`, and a cross-section result loses its history. |

## Cleanup

| # | Where | Issue |
|---|-------|-------|
| C1 | [finbt.py:87](../../shunya/algorithm/finbt.py) | `ts = fs._ts` is assigned and never used (ruff F841). |
| C2 | [finbt.py:53,210](../../shunya/algorithm/finbt.py) | `_prev_exec_dt` is written and never read. The `try/finally` exists only for it. |
| C3 | [finbt.py:92](../../shunya/algorithm/finbt.py), [finbt.py:200](../../shunya/algorithm/finbt.py) | `except ValueError: return` silently skips bars whose panel date is missing. `except Exception: pass` hides any group-exposure failure. Both make bad panels look like flat periods. |
| C4 | [finstrat.py:207](../../shunya/algorithm/finstrat.py), `panel_at` | Unused anywhere in `shunya`, `api` or `tests`. It drags in `utils.indicators.STRATEGY_FEATURES*` and the `panel_columns` kwarg. |
| C5 | [finstrat.py:526](../../shunya/algorithm/finstrat.py), `scores()`; [finstrat.py:682](../../shunya/algorithm/finstrat.py), `pass_(daily_indicators)`; [finstrat.py:74](../../shunya/algorithm/finstrat.py), `jit_algorithm` | These are compatibility shims for removed APIs that only raise. `CLAUDE.md` says to delete them. `pass_` should become `targets_at(execution_date, capital, tickers, group_ids=None)`. |
| C6 | [finstrat.py:605,635](../../shunya/algorithm/finstrat.py) | `process_raw_scores(execution_date: Union[str, Timestamp])` is typed as required but checks for `None`. |
| C7 | [finbt_results.py:152](../../shunya/algorithm/finbt_results.py), [api/result_tune_filter.py:31](../../api/result_tune_filter.py) | `SECONDS`/`MINUTES`/`HOURS` periods-per-year branches are dead: daily is the minimum timeframe. They are also duplicated in two modules. |
| C8 | [alpha_context.py:307](../../shunya/algorithm/alpha_context.py) | The `feature_names` docstring says "Sorted", but it returns insertion order. |
| C9 | [alpha_context.py:289](../../shunya/algorithm/alpha_context.py) | An all-NaN `missing` tensor is allocated on every context build even when `vwap` and `trade_count` are provided (every bar in a backtest). |
| C10 | [alpha_context.py:319](../../shunya/algorithm/alpha_context.py) | `FunNamespace` properties are installed by mutating the class at import time. A static `.pyi` (one already exists under `api/alpha_editor_stubs`) would give completion without the side effect. |
| C11 | [examples/alpha_benchmark_oex.ipynb](../../examples/alpha_benchmark_oex.ipynb) | Still uses yfinance, `curl_cffi` impersonation and `verify=False`, and imports a removed `YFinanceFundamentalDataProvider`. It violates the Alpaca-only agenda and will not run. |
| C12 | [shunya/algorithm/finbt.py:30-45](../../shunya/algorithm/finbt.py) | Strategy `params` duplicate every `FinBT.__init__` kwarg one-for-one. A single config object passed through would remove about 30 lines of plumbing. |
