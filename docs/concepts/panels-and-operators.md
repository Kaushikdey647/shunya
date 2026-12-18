# Panels and operators

## `finTs`: the panel

`finTs(config, market_data, ...)` loads daily bars from a `MarketDataProvider`. `config` is a `FinTsConfig` (dates, tickers, strict flags, `feature_mode`, fundamentals); the HTTP `fin_ts` payload is the same model plus `market_data_provider`. It builds one panel with a `(Ticker, Date)` MultiIndex. There is no implicit data source: pass `TimescaleAlpacaProvider()` for stored bars or `AlpacaHistoricalMarketDataProvider()` for a live fetch.

Columns, in order:

- **OHLCV** (`Open High Low Close Volume`), plus `VWAP` and `TradeCount` from Alpaca.
- **Indicators** (`feature_mode="full"`, default): `SMA_50`, `SMA_200`, `RSI_14` and the rest of `shunya.utils.indicators.STRATEGY_FEATURES_LIVE`, computed in memory. They need about 200 bars of history unless `require_history_bars` is lower. `feature_mode="ohlcv_only"` skips them.
- **Classification** (`Sector`, `Industry`) from `symbol_reference`, passed as `classifications=` (the API loads them for you).
- **Fundamentals** (`attach_fundamentals=True` with `SecCompanyfactsFundamentalProvider`): `fun.*` columns forward-filled from their visibility dates. See [Fundamentals](fundamentals.md).

Strictness knobs: `strict_provider_universe` (every requested ticker must return bars), `strict_ohlcv` (reject partly-NaN rows; all-NaN gap rows are fine), `strict_empty`.

### Trading-time axis

- `trading_axis_mode="observed"` (default): the calendar is the set of panel dates.
- `trading_axis_mode="canonical"`: the US-equities trading calendar.
- `strict_trading_grid=True`: provider timestamps must sit on the canonical grid with no in-session holes.

`align_universe()` is opt-in and intersects dates across tickers.

## `AlphaContext`: what an alpha sees

An alpha is a function `alpha(ctx) -> scores` that returns one score per ticker **for every bar**, shaped `(time, n_tickers)`. `FinStrat` builds `ctx` once over the whole panel and runs the alpha once. All `ts.*` and `cs.*` operators are causal (row `t` reads only rows `<= t`), so an alpha built from them cannot read the future. Never read the last row (`x.data[-1]`) or reduce over the time axis: on a whole panel that is the last day of the backtest.

| Surface | Contents |
|---------|----------|
| `ctx.open`, `ctx.high`, `ctx.low`, `ctx.close`, `ctx.vwap` | Adjusted prices, `AlphaSeries` (time × tickers) over the whole panel. |
| `ctx.volume`, `ctx.trade_count` | Consolidated SIP volume (split-adjusted) and raw trade count. Gap sessions are NaN in every field; see the NaN rules in `api/alpha_dsl_reference.md`. |
| `ctx.ts.*` | Time-series operators per ticker. |
| `ctx.cs.*` | Cross-sectional operators applied to each row; return `AlphaSeries`. |
| `ctx.fun.<Name>` / `ctx.feature(name)` | Attached fundamentals and other extra columns. |
| `ctx.n_tickers` | Universe width. |

In Alpha Studio the body editor also injects `ts`, `cs`, `fun` and `jnp` as bare names; see [Write alphas in Alpha Studio](../how-to/write-alphas-in-studio.md).

### `ctx.ts`: time series

`delay(x, lag)`, `delta(x, lag)`, `sum(x, w)`, `mean(x, w)`, `std(x, w)`, `zscore(x, w)`, `rank(x, w)`, `regression(y, x, w, lag, retval)` (`retval` in `error`, `a`, `b`, `estimate`), `humpdecay(x, hump)`.

### `ctx.cs`: cross section

`rank(x)`, `zscore(x)`, `scale(x, target=1)`, `sign(x)`, `winsorize(x, tail)`, `neutralize_market(x)`, `neutralize_groups(x, group_ids)`.

`rank` is **increasing** in its argument: the largest score maps to the largest rank. Use `rank(-x)` to flip direction.

## Library operator modules

The same operators exist as plain JAX functions for notebooks and modules:

| Module | Functions |
|--------|-----------|
| `shunya.algorithm.cross_section` | `rank`, `zscore`, `scale`, `sign`, `winsorize`, `neutralize_market`, `neutralize_groups` |
| `shunya.algorithm.time_series` | `tsdelay`, `tsdelta`, `tssum`, `tsmean`, `tsstddev`, `tszscore`, `tsrank`, `tsregression`, `humpdecay` |
| `shunya.algorithm.group_ops` | `group_rank`, `group_zscore`, `group_mean`, `group_neutralize` |
| `shunya.algorithm.logical` | `trade_when(condition, alpha, otherwise, exit_condition=...)`, `if_else`, `logical_and`, `logical_or`, `logical_not` |

```python
import jax.numpy as jnp
from shunya.algorithm import cross_section, logical

signal = cross_section.zscore(jnp.array([1.0, 2.0, 3.0]))
gated = logical.trade_when(signal > 0, signal, 0.0)
```

Signatures: [Algorithms and backtesting](../reference/python/algorithm.md).
