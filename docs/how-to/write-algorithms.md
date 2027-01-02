# Write algorithms

An algorithm is one Python file in the `algorithms/` folder at the repo root. The file holds the signal and all of its settings. The web app finds the files, checks them and runs them; it does not edit them.

## 1. Add a file

Copy `algorithms/_template.py` to a new name, for example `algorithms/my_idea.py`:

```python
"""One-month momentum."""

CONFIG = {
    "execution_mode": "open",
    "long_only": True,
    "decay": 0.5,
    "nan_policy": "zero_fill",
}

BACKTEST = {"index": "SP100", "benchmark": "SPY"}


def alpha(ctx):
    ts, cs = ctx.ts, ctx.cs
    month = ctx.close / ts.delay(ctx.close, 21) - 1.0
    return cs.rank(month)
```

It appears in **Studio** within a few seconds. Nothing has to be registered or restarted.

| Rule | |
|------|---|
| What counts as an algorithm | a `.py` file directly in the folder with a top-level `alpha` |
| What is ignored | names starting with `_`, files without `alpha`, subfolders |
| Name | the file name: letters, digits, `_` and `-`. Renaming a file makes a new algorithm; the old results stay under the old name |
| Broken file | listed with the reason (syntax error, unknown setting, failed import). It cannot run until it is fixed; the old version is never used instead |
| Deleted file | leaves the list. Its past backtests keep the code they ran with |
| Imports | installed packages only. Keep helper functions in the same file, because a job or live sleeve stores just this file |

To use another folder, set `SHUNYA_API_ALGORITHMS_DIR` (relative paths start at the repo root). The files run as normal Python in the API process: only put code there that you trust.

## 2. Settings in the file

**`CONFIG`**: how scores become a portfolio. Missing keys keep their default, unknown keys are an error.

| Key | Default | Meaning |
|-----|---------|---------|
| `execution_mode` | `"open"` | `"open"` trades the next opening auction, `"close"` the same day's closing auction |
| `long_only` | `False` | `True` only buys. `False` also sells short, in backtests and live. Always write it down: see [Buy only or short](#buy-only-or-short) |
| `exposure` | `"full"` | `"full"` always invests all the money. `"signal"` reads scores as portfolio fractions: 0.6 means 60%, and the rest stays in cash. Use it with `"neutralization": "none"` |
| `target_volatility`, `volatility_days` | `None`, `63` | limits the risk of the whole portfolio: `0.15` is 15% a year, measured from how all held stocks moved together over the last `volatility_days`. Above the limit every position shrinks and the rest stays in cash |
| `neutralization` | `"market"` | `"none"`, `"market"`, `"sector"`, `"industry"` or `"group"` |
| `decay` | `0.0` | share of yesterday's target to keep, 0 to 1. Higher means less trading |
| `decay_mode`, `decay_window` | `"ema"`, `1` | `"linear"` averages the last `decay_window` days instead |
| `signal_delay` | `0` | extra days before a score is used |
| `truncation` | `0.0` | cut extreme scores, 0 to 0.5 |
| `max_single_weight` | `None` | largest share of the portfolio in one stock |
| `nan_policy` | `"strict"` | `"zero_fill"`: a stock without a score gets no position and is left out of the day's comparison |
| `temporal_mode` | `"bar_step"` | `"elapsed_trading_time"` scales decay by the time between bars |

### Buy only or short

One setting decides, and the signal stays the same:

| | `"long_only": True` | `"long_only": False` |
|---|---|---|
| Stocks with high scores | bought | bought |
| Stocks with low scores | not held | sold short |
| Money at work | 100% bought | about 50% bought and 50% sold short with `"neutralization": "market"` |
| Earns from | the market plus the signal | the difference between high and low scores |

- **Scores need both ends.** A short is a bet that the lowest scores do worst, so a signal that only finds good stocks should stay buy only. `"neutralization": "market"` turns scores below the average into shorts; with `"none"` only negative scores are shorted.
- **Costs:** backtests charge 0.5% a year on shorts (`costs.borrow_rate`) and, through adjusted prices, their dividends.
- **Live:** only stocks that Alpaca lists as easy to borrow are shorted. See [Selling short](../concepts/live-trading.md#selling-short).

Test both settings before you choose. Studio shows which one a file uses and warns when `long_only` is missing.

**`BACKTEST`**: what the Run button does. Without it the algorithm can still be used for scenarios and live trading.

| Key | Default | Meaning |
|-----|---------|---------|
| `tier`, `index`, `universe` or `tickers` | — | exactly one: the most traded companies of each month (`"top100"`, `"top200"`, `"top500"` or `"top1000"`), an index code such as `"SP100"`, the name of a saved universe, or a list |
| `benchmark` | members | a ticker such as `"SPY"`; default is the cap-weighted return of the members. Required with `tier` |
| `include_test_period` | `False` | show results from 2025-01-01 onward too |
| `skip_missing` | `True` | drop members without bars instead of failing |
| `finbt` | Alpaca costs, 100,000 USD | `cash`, `whole_shares` (`True` shows what a small book can really hold), `costs` and `constraints`, as in [Strategy and backtest](../concepts/strategy-and-backtest.md) |

**Use `tier` to judge a stock-picking idea.** An index or a saved universe holds today's members for the whole history, and those are the companies that did well, so its results look too good. A tier picks the members again on the first session of each month from the 92 days before, including companies that were later delisted.

- A stock outside the tier has no score, is left out of every `ctx.cs` statistic, and is sold at the next open.
- `tier` works with `"execution_mode": "open"` only, because pre-close bars are stored for few stocks.
- The first months have no members until there are 40 earlier bars.
- Live trading does not follow a tier: deploy on a fixed universe and refresh it yourself.

## 3. Write `alpha(ctx)`

It runs once over the whole history and returns one score per day and stock.

| Root | Meaning |
|------|---------|
| `ctx.*` | panel: `open`, `high`, `low`, `close`, `vwap`, `volume`, `trade_count`, `raw_close`, `ctx.feature("Name")` |
| `ctx.tickers`, `ctx.column("SPY")` | the stocks in column order, and the column of one of them |
| `ctx.ts.*` | over time, per stock: `delay`, `delta`, `sum`, `mean`, `std`, `zscore`, `rank`, `regression`, `humpdecay` |
| `ctx.cs.*` | across stocks, per day: `rank`, `zscore`, `scale`, `sign`, `winsorize`, `neutralize_market`, `neutralize_groups` |
| `ctx.fun.*` | SEC fundamentals, e.g. `ctx.fun.Revenue`; attached automatically when used ([field list](../concepts/fundamentals.md)) |

Studio warns when a file compares adjusted price levels across stocks, which leaks later splits and dividends. Design patterns: [Alpha design](../concepts/alpha-design.md).

## 4. Run it

Open the algorithm in Studio and press **Run backtest** (⌘/Ctrl+Enter). The file is read again at that moment, and the job stores its own copy, so later edits do not change a result. Reading the results: [Backtest from the web UI](backtest-from-ui.md).

The post-run **AI review** needs Ollama: set `SHUNYA_API_OLLAMA_HOST` (and optionally `SHUNYA_API_OLLAMA_MODEL`) on the API process.

## See also

- [Use the web app](use-the-web-app.md)
- [HTTP API](../reference/http-api.md)
