# Write alphas in Alpha Studio

Alpha Studio is the Monaco editor in the web UI. It stores alphas through the `/alphas` API; lint and AI assist run on the API server, and execution happens in the backtest worker, never in the browser.

![Alpha Studio workspace](../alpha.png)

## 1. Create an alpha

Open **Studio** (`/studio`), then **New** (`/studio/new`). An alpha record has:

| Field | Meaning |
|-------|---------|
| `name` | unique |
| `source_code` | inline alpha body, edited in Studio. Takes precedence over `import_ref` when non-empty |
| `import_ref` | alternative to inline code; must match `examples.alphas.<module>:alpha` |
| `finstrat_config` | FinStrat JSON (decay, truncation, neutralization, …); see [Strategy and backtest](../concepts/strategy-and-backtest.md) |
| `default_universe_id` | optional saved universe used as a convenience when configuring runs |

`scripts/bootstrap_example_alphas.py` seeds the bundled examples from `examples/alphas/`.

## 2. Write the body

Studio wraps your body in `def alpha(ctx):` and injects these roots:

| Root | Meaning |
|------|---------|
| `ctx.*` | panel: `open`, `high`, `low`, `close`, `vwap`, `volume`, `trade_count`, `n_tickers`, `feature_names`, `ctx.feature("Name")` |
| `ts.*` | time series on `(time, n_tickers)`: `delay`, `delta`, `sum`, `mean`, `std`, `zscore`, `rank`, `regression`, `humpdecay` |
| `cs.*` | cross-section on the latest bar: `rank`, `zscore`, `scale`, `sign`, `winsorize`, `neutralize_market`, `neutralize_groups` |
| `fun.*` | SEC fundamentals, e.g. `fun.Revenue`, `fun.Return_On_Equity`, `fun.Shares_Outstanding` (aliases like `fun.net_income` resolve too) |
| `jnp.*` | `jax.numpy` |

```python
signal = ctx.close / ts.mean(ctx.close, 20) - 1.0
return cs.rank(-signal)
```

Using any `fun.*` name makes the backtest attach SEC fundamentals automatically (requires `sec_facts` to be loaded; see [Load market and reference data](load-market-data.md#5-sec-fundamentals-ingest-companyfacts)). Field list and point-in-time rules: [Fundamentals](../concepts/fundamentals.md). Design patterns: [Alpha design](../concepts/alpha-design.md).

Editor completion comes from `ui/src/alphaEditor/alphaDslCatalog.ts`. When you add a field to `shunya/data/fundamentals.py`, add it there too.

## 3. Lint and AI assist

- **Lint** (`POST /alphas/lint-body`) checks the body before you run it.
- **Assist** (`POST /alphas/assist-body`) and the post-run **AI review** (`POST /alphas/assist-backtest-review`) use Ollama on the API host. Set on the API process:
  - `SHUNYA_API_OLLAMA_HOST`, e.g. `http://127.0.0.1:11434`
  - `SHUNYA_API_OLLAMA_MODEL` (default `llama3.2`)

  Model and timeout are also runtime tunables under **Settings** (`PATCH /settings/app`; needs a database and the `X-Shunya-Trade-Desk-Token` header when `SHUNYA_API_TRADE_DESK_TOKEN` is set).

## 4. Run a backtest

Use **Run backtest** in the workspace (or ⌘/Ctrl+Enter). Results render below the editor when the job finishes. Choosing a universe and benchmark, and reading the results: [Backtest from the web UI](backtest-from-ui.md).

## See also

- [Use the web app](use-the-web-app.md)
- [UI keyboard shortcuts](../reference/ui-keyboard-shortcuts.md)
