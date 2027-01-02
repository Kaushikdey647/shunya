# Alpha design

An alpha returns one score per ticker for the current bar. `FinStrat` then normalizes the scores into weights (neutralization, truncation, caps; see [Strategy and backtest](strategy-and-backtest.md)). This page covers how to shape the scores. Operator listings are in [Panels and operators](panels-and-operators.md).

## Transforms

### Cross-sectional rank

Use it when only the **ordering** across names matters (long-short, relative value). Ranks damp outliers and make signals with different units comparable. `cs.rank(x)` is increasing in `x`; rank `-signal` for a contrarian book.

### Cross-sectional z-score

Standardized distance from the cross-sectional mean, useful for combining signals on a common scale:

\[
z_i = \frac{s_i - \mu(s)}{\sigma(s)}
\]

If \(\sigma(s) \approx 0\) the z-scores blow up; winsorize first (`cs.winsorize`) or set `truncation` on `FinStrat`.

### Raw values

Use them when the unit is economically meaningful and comparable across names, or as an intermediate step before a final rank (e.g. `ctx.close / ts.mean(ctx.close, 50)`). Raw signals can be dominated by extreme names or bad data; pair with `truncation` or `max_single_weight`.

### Gates

`jnp.where(cond, signal, 0.0)` switches a signal on and off (regime filters, entry/exit rules). In library code, `logical.trade_when(condition, alpha, otherwise, exit_condition=...)` expresses entry/exit pairs with hysteresis.

### Missing values in `jnp` reductions

`jnp.max` and `jnp.min` can skip NaN on the CPU, unlike NumPy, so a 21-day maximum may start before 21 days exist. Mask it yourself, for example with `jnp.isfinite(ts.sum(x, 21).data)`. The `ts.*` operators already return NaN until their window is full.

## Neutralization

| `neutralization` | Effect |
|------------------|--------|
| `market` (default) | Demean across the universe; dollar-neutral long-short. |
| `none` | Keep raw direction; use for long-only books. |
| `sector` / `industry` | Demean within SEC-derived `Sector` / `Industry`; removes structural group bets. |
| `group` | Demean within caller-supplied groups (`group_column` on `FinBT`). |

The live runner supports `none` and `market` only; see [Daily live trading](live-trading.md).

## Styles

Examples assume `ts, cs, fun = ctx.ts, ctx.cs, ctx.fun` at the top of `alpha(ctx)`, and `import jax.numpy as jnp`.

**Momentum:** names that rose over a medium horizon tend to keep outperforming in the short term.

```python
def alpha(ctx):
    ret20 = ctx.close / ts.delay(ctx.close, 20) - 1.0
    return cs.rank(ret20)
```

**Reversal:** short-term stretched moves snap back relative to peers.

```python
def alpha(ctx):
    z = ts.zscore(ctx.close - ts.mean(ctx.close, 20), 60)
    return cs.rank(-z)
```

**Conditional:** apply a signal only when a filter holds.

```python
def alpha(ctx):
    mom = ctx.close / ts.delay(ctx.close, 60) - 1.0
    vol = ts.std(ctx.close, 20)
    return jnp.where(vol.data > ts.mean(vol, 60).data, cs.rank(mom).data, 0.0)
```

**Fundamental:** compare quality or value across peers. Fields and point-in-time rules are in [Fundamentals](fundamentals.md).

```python
def alpha(ctx):
    return cs.zscore(fun.Return_On_Equity)
```

**Technical:** price/volume shape as a supply/demand proxy.

```python
def alpha(ctx):
    up = ts.mean(jnp.maximum(ctx.close - ctx.low, 1e-9), 14)
    down = ts.mean(jnp.maximum(ctx.high - ctx.close, 1e-9), 14)
    return cs.rank(up / down)
```

**Combining:** blend slow and fast signals inside one alpha (`0.5 * cs.zscore(a) + 0.5 * cs.zscore(b)`, gates), or deploy several alphas as separate sleeves of one live book, which nets their targets (see [Strategy and backtest](strategy-and-backtest.md#multiple-strategies)).
