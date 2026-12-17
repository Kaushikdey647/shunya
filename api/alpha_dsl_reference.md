# Alpha DSL (body editor)

Inside `alpha(ctx)` the saved module injects `ts = ctx.ts`, `cs = ctx.cs`, `fun = ctx.fun`. Named features: `ctx.feature("Name")`.

## Bar fields

All fields are `AlphaSeries` shaped `(time, n_tickers)` from Alpaca SIP daily bars, covering the whole backtest panel.

The alpha runs **once** over the whole panel and must return a `(time, n_tickers)` result: row `t` is the score for bar `t`. Every `ts.*` and `cs.*` op is causal (row `t` reads only rows `<= t`), so compose them freely. There is no `.latest`: the last row of the panel is the last day of the backtest, so reading it (or `x.data[-1]`, or reducing over the time axis) inside an alpha is a lookahead. Use `x.data` only to pass an `AlphaSeries` into a `jnp` function, and keep the time axis.

| Field | Meaning |
|-------|---------|
| `ctx.open`, `ctx.high`, `ctx.low`, `ctx.close` | Prices adjusted for splits and dividends |
| `ctx.vwap` | Daily volume-weighted average price, adjusted like the prices |
| `ctx.volume` | Consolidated volume (all exchanges), adjusted for splits |
| `ctx.trade_count` | Number of trades in the session (not adjusted) |

## Missing data (NaN)

A session without a bar for a ticker (halt, not yet listed, delisted) is NaN in every field. Tickers without a finite OHLCV bar on a date are not traded on that date and carry NaN into every `cs.*` statistic, so they are left out of it.

- `ts.*` rolling ops return NaN until the window is full. `ts.sum` / `ts.mean` / `ts.std` / `ts.zscore` also return NaN while any gap is inside the window; `ts.rank` needs only the current bar finite and ranks over the finite values in the window; `ts.regression` uses the jointly finite pairs (at least 2). `ts.delay` / `ts.delta` count gap sessions as bars.
- `cs.rank` ranks the finite values only. NaN inputs map to `0.5`, the midpoint.
- `cs.zscore`, `cs.scale`, `cs.sign`, `cs.winsorize` and `cs.neutralize_*` map NaN to `0`.
- As a result, warm-up bars (e.g. the first 19 of `cs.rank(ts.mean(ctx.close, 20))`) produce flat scores and no positions after market neutralization.
- A NaN left in the final score fails the bar under `nan_policy="strict"` (default) or becomes 0 under `zero_fill`.

## Time series (`ts`)

| Call | Meaning |
|------|---------|
| `ts.delay(x, lag)` | Lag series |
| `ts.delta(x, lag)` | Difference |
| `ts.sum(x, window)` | Rolling sum |
| `ts.mean(x, window)` | Rolling mean |
| `ts.std(x, window)` | Rolling stdev |
| `ts.zscore(x, window)` | Rolling z-score |
| `ts.rank(x, window)` | Rolling rank over time |
| `ts.regression(y, x, window, lag, retval)` | TS regression; `retval` in `b\|a\|estimate\|error` |
| `ts.humpdecay(x, hump)` | Hump decay |

`x` is `AlphaSeries` or JAX array shaped `(time, n_tickers)`.

## Cross-section (`cs`)

Applied to **each row** independently and returns a `(time, n_tickers)` `AlphaSeries` (row `t` uses only bar `t`'s cross-section).

| Call | Meaning |
|------|---------|
| `cs.rank(x)` | Cross-section rank in `[0, 1]` (NaN → 0.5) |
| `cs.zscore(x)` | CS z-score |
| `cs.scale(x, target=1.0)` | Rescale gross |
| `cs.sign(x)` | Sign |
| `cs.winsorize(x, tail)` | Winsorize tails |
| `cs.neutralize_market(x)` | Market-neutral |
| `cs.neutralize_groups(x, group_ids)` | Group-neutral |

## Fundamentals (`fun`)

`fun.Revenue`, `fun.Net_Income`, `fun.Shares_Outstanding`, … (SEC companyfacts fields, visible from the session after filing). Same as `ctx.feature("ColumnName")`. Aliases work too: camelCase (`fun.revenue`, `fun.debtToEquity`), lower_snake (`fun.net_income`), or UPPER_SNAKE — all resolve to the canonical panel column names.

## JAX (`jnp`)

`jnp.array`, `zeros`, `ones`, `sqrt`, `log`, `exp`, `where`, `abs`, `mean`, `std`, … — prefer vectorized ops over Python loops over tickers.
