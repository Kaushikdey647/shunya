# Daily live trading

Shunya trades US equities once a day with **market-on-open (OPG)** orders on Alpaca. A signal uses bars through the close of session **T**; orders are sent that evening and fill in the opening auction of the next session **N**. That is the same timing as `FinBT`, where an order on bar T fills at T+1's open. Market-on-close execution is on the [roadmap](../roadmap.md).

The runner is a cron job: `shunya-live tick` fires every ~15 minutes and decides what is due. Setup steps are in [Deploy the daily live runner](../how-to/deploy-live-runner.md).

```
Local machine                                   Hosted (Railway)
UI ─► local API ─(SHUNYA_LIVE_URL + token)────► api.live_main (status / books / kill)
        │                                       cron: shunya-live tick (every 15 min)
        └─ fallback kill with local APCA_* keys   Postgres (live_* tables) ─► Alpaca
```

## Components

| Module | Role |
|---|---|
| `shunya/live/runner.py` | `tick()`: plans sessions, submits, reconciles |
| `shunya/live/signals.py` | Loads bars, replays `FinStrat` over the lookback so decay matches the backtest |
| `shunya/live/broker.py` | Alpaca REST access; every submit re-checks the kill switch |
| `shunya/live/control.py` | Sticky kill switch: `halt` / `cancel` / `flatten` |
| `shunya/live/store.py` | `live_*` tables |
| `api/live_main.py`, `api/routers/live.py` | Hosted API, authenticated with `X-Shunya-Live-Token` |
| `api/routers/live_bridge.py` | Local proxy: deploy, status, kill fallback |
| `ui/src/pages/LivePage.tsx` | Live dashboard (polls every 15 s) |

## Timing

All times come from Alpaca's calendar, so holidays, half-days and DST need no special handling.

- **Submit window:** `T.close + 4h15m` to `N.open − 8 min` (20:15 → 09:22 ET on a normal day). Alpaca accepts OPG orders from 19:00 to 09:28 ET; the later start lets late prints and corrections settle into the daily bar.
- **Reconcile:** from `N.open + 15 min`. Fills are recorded, split across sleeves pro rata to their requests, and checked against Alpaca positions.
- **Idempotency:** one `live_runs` row per book and session. Client order ids are `shy-{book}-{YYYYMMDD}-{SYMBOL}`, so a retry cannot double-submit. A failed run is re-claimed up to 3 times inside the window; a run stuck in `running` for 30 minutes is re-claimed as crashed.
- **Blocking:** a new submission waits while an earlier run is still unreconciled.

## Market data

The runner fetches daily bars from Alpaca REST (`AlpacaHistoricalMarketDataProvider`), by default from the **IEX** feed (`SHUNYA_ALPACA_BAR_FEED`, default `iex`) and split- and dividend-adjusted (`SHUNYA_ALPACA_BAR_ADJUSTMENT`, default `all`).

- **IEX is one venue.** Its closes can differ slightly from the official close and its volume is a few percent of the consolidated tape. Deploying an alpha that reads volume shows a warning.
- **Gaps:** thin names can have days without IEX prints. Up to 5% of a universe may be missing; names without a bar on the signal date are skipped. Beyond that the run fails and auto-halts.
- **Backtest parity:** backtest on the same feed the runner trades on: ingest `--feed iex` and set `SHUNYA_STORED_BAR_FEED=iex`, or set `SHUNYA_ALPACA_BAR_FEED=sip` on the runner (the submit window opens hours after the close, past the free plan's 15-minute SIP delay) and keep backtests on stored SIP bars.
- **Fundamentals:** when `DATABASE_URL` is set, the runner attaches SEC `fun.*` from `sec_facts`, the same store backtests use.

## Books and sleeves

- **Strategy version:** a frozen snapshot of alpha source, FinStrat config, ticker list and lookback. The hosted runner never reads research tables.
- **Book:** a fraction of account equity plus a `risk_config` (`max_drawdown`, `max_single_name_fraction` default 0.10, `max_rejections` default 3, `max_equity_jump` default 0.25). v1 allows one active book per account.
- **Sleeve:** a strategy version with a weight in its book.
  - `active`: trades its signal. `ramp_days` phases in a new sleeve's weight.
  - `paused`: holds its recorded shares.
  - `draining`: target 0.
  - `retired`: ignored.
- **Netting:** sleeve targets are summed, vetted by `PortfolioRiskEngine` (book gross cap and single-name cap; see [Strategy and backtest](strategy-and-backtest.md#risk-vetting)), rounded to whole shares and netted against Alpaca positions and working orders.
- **v1 limits:** long-only; neutralization `none` or `market` only (sector/industry labels are not loaded live); `FinBT` post-pass caps (sector, turnover, ADV) are not applied live.

## Kill switch

| Level | Effect |
|---|---|
| `halt` | Sticky flag; no new orders |
| `cancel` | `halt` + cancel all open orders, including queued OPG orders |
| `flatten` | `cancel` + close all positions (after hours, the closes queue for the next open) |

- The flag is written first, then the broker is called; broker steps still run if the database write fails.
- **Fail closed:** if the flag cannot be read, the runner treats it as halted.
- Only `resume` re-arms trading.
- The dashboard's kill tries the hosted service first, then cancels or flattens directly at Alpaca with the local keys.
- **Automatic `cancel`** on: drawdown beyond `max_drawdown` from the high-water mark, equity moving more than `max_equity_jump` between runs, stale or missing bars, too many order rejections in a run, a sleeve ledger that does not match Alpaca positions, or an Alpaca account with trading blocked.

CLI: `shunya-live tick [--now ISO] | plan --book ID | halt --level halt|cancel|flatten --reason ... | resume --reason ... | status`. See [CLI](../reference/cli.md).
