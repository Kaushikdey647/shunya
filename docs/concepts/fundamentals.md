# Fundamentals (`fun.*`)

Statement fundamentals come from SEC XBRL **companyfacts**, stored in `sec_facts` and turned into a point-in-time panel by `SecCompanyfactsFundamentalProvider` (`shunya/data/timescale/sec_facts_provider.py`; helpers in `companyfacts_derive.py`). Alphas read them as `fun.<Name>` (or `ctx.fun.<Name>`, `ctx.feature("<Name>")`).

Load them with `shunya-timescale ingest-companyfacts` after `sync-reference`; see [Load market and reference data](../how-to/load-market-data.md).

## Point-in-time rules

- **Visibility:** a fact is first usable on the **first trading session after its `filed` date**, never on `period_end`. The panel forward-fills from there onto the bar grid.
- **Period identity** comes from `period_start` / `period_end` only. `fy` / `fp` are filing metadata and are ignored.
- **First-known vs restatement:** the earliest filing of a value is its first-known version. A later filing with a different value for the same period is a restatement, visible from its own filed date. History is never rewritten backwards.
- **Quarters:** income items prefer 3-month duration facts. Cash-flow quarters are differenced from year-to-date facts (Q2 = 6M − Q1, Q4 = FY − 9M).
- **Concept fallback:** each field tries a list of `us-gaap` / `dei` concepts in order, e.g. Revenue = `Revenues` → `RevenueFromContractWithCustomerExcludingAssessedTax` → `SalesRevenueNet`.

## Fields

| `fun.*` | Source | Meaning |
|---------|--------|---------|
| `Revenue` | income concepts | Top-line sales for the quarter. |
| `Net_Income` | `NetIncomeLoss` → `ProfitLoss` | Bottom-line profit. |
| `EPS_Diluted` | `EarningsPerShareDiluted` | Net income per diluted share. |
| `Operating_Cash_Flow` | cash flow, YTD-differenced | Cash from operations. |
| `Free_Cash_Flow` | derived | Operating cash flow − \|capex\|. |
| `Total_Assets` | balance sheet (instant) | Book assets. |
| `Total_Equity` | balance sheet (instant) | Book equity. |
| `Total_Debt` | derived | Long-term + short-term debt. |
| `Current_Ratio` | derived | Current assets / current liabilities. |
| `Gross_Margin` | derived | Gross profit / revenue. |
| `Operating_Margin` | derived | Operating income / revenue. |
| `Return_On_Assets` | derived | Net income / total assets. |
| `Return_On_Equity` | derived | Net income / total equity. |
| `Debt_To_Equity` | derived | Total debt / total equity. |
| `Shares_Outstanding` | `dei:EntityCommonStockSharesOutstanding` (instant) | Shares outstanding from the filing cover page. |
| `Free_Cash_Flow_Yield`, `Price_To_Earnings` | price-linked | Listed for completeness; not derived from SEC data, so they are NaN. Compute them in the alpha from `fun.*` and `ctx.close`. |

The list is `FUNDAMENTAL_FIELDS` in `shunya/data/fundamentals.py`; keep `ui/src/alphaEditor/alphaDslCatalog.ts` in sync when adding fields.

There are no daily valuation fields (market cap, P/E, beta). Derive size from `fun.Shares_Outstanding * ctx.close`.

```python
def alpha(ctx):
    return cs.zscore(fun.Return_On_Equity)
```

## How fundamentals get attached

- **API backtests:** if the alpha source mentions `fun.` and the request did not ask for fundamentals, the runner turns on `attach_fundamentals` automatically.
- **Library:** `finTs(FinTsConfig(..., attach_fundamentals=True), market_data, fundamental_data=SecCompanyfactsFundamentalProvider())`. `attach_fundamentals_annual=True` adds `<Name>_Annual` columns; `fundamental_fields` picks the fields (default set when unset).
- **Live runner:** attaches `fun.*` when `DATABASE_URL` is set on the cron service.

## Using them well

- Quarterly values change a few times a year; compare peers with `cs.rank` / `cs.zscore` rather than raw levels.
- Small companies and new listings have gaps. A NaN score fails the run under `FinStrat`'s default `nan_policy="strict"`; gate with `jnp.where(jnp.isfinite(x), x, 0.0)` or set `nan_policy="zero_fill"`.
- Shares outstanding is in the filing's share units; a split after the filing changes the true count until the next filing.
