# Data sources by environment

Which data each environment uses. Research and live trading read the same rows through the same provider (`TimescaleAlpacaProvider`); only the execution price differs.

| | Backtest | Paper trading | Live trading |
|---|---|---|---|
| Signal bars, `open` mode | stored SIP daily bars, adjusted at read time | same, topped up from Alpaca before the signal | same as paper |
| Signal bars, `close` mode | stored pre-close bars (to 30 minutes before the close) | same, today's bar fetched in the submit window | same as paper |
| Fill price | official open or close of the bar, plus the cost model | Alpaca's paper simulator | the real auction |
| Fill quantity | always complete, fractional | whole shares, often partial | whole shares, as the auction fills |
| Corporate actions | `alpaca_corporate_actions` factors | same factors for the signal; Alpaca adjusts positions | same as paper |
| Fundamentals | `sec_facts`, visible the session after filing | same | same |
| Sector and industry | SEC SIC codes, current value | same | not used (sector neutralization is not supported live) |
| Universe | index list (current members), saved list, or point-in-time liquidity tier | tickers frozen at deploy, tradable ones only | same as paper |
| Account and positions | simulated | Alpaca paper account | Alpaca account |

| Symbol type | Backtest | Trading |
|---|---|---|
| Tradable US stock or ETF | yes | yes |
| Delisted, with bars | yes, inside its coverage window | no |
| Listed at the SEC, no Alpaca bars | skipped | no |

## Where a backtest can still mislead

- **Paper is not the market.** Paper auction fills are simulated and partial, so use them to test the machinery, not the edge.
- **Delisting returns are unknown.** A delisted position closes at its last price.
- **Current-only facts:** index membership, sector codes and the fund filter of liquidity tiers use today's values.
- **Adjusted prices know the future.** Back-adjusted levels change with later splits and dividends. Use returns or ratios, or `ctx.raw_close` for price levels; Studio warns about cross-sectional use of price levels.
