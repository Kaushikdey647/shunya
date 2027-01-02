# Daily live trading

Shunya trades US equities once a day in an Alpaca auction. Each alpha declares its `execution_mode`, and its backtest uses the same data and fills:

| Mode | Signal uses | Order | Fills in |
|---|---|---|---|
| `open` (default) | the full daily bar of session **T** | market-on-open (OPG), sent that evening | the opening auction of the next session **N** |
| `close` | session **T** up to 30 minutes before the close (15:30 ET) | market-on-close (CLS) | the closing auction of **T** |

The runner is `shunya-live tick`: each call decides what is due and does it. `shunya-live run` is a loop around it for a machine or container that stays on; a cron job can call `tick` instead. Setup steps are in [Deploy the daily live runner](../how-to/deploy-live-runner.md).

```
Local machine                                   Hosted (Railway)
UI ─► local API ─(SHUNYA_LIVE_URL + token)────► api.live_main (status / books / kill)
        │                                       shunya-live run (or cron: shunya-live tick)
        └─ fallback kill with local APCA_* keys   Postgres (live_* tables) ─► Alpaca
```

## Components

| Module | Role |
|---|---|
| `shunya/live/runner.py` | `tick()`: plans sessions, submits, reconciles |
| `shunya/live/scheduler.py` | `run_forever()`: polls faster near the close, ingests bars after each session, loads close-mode history early, alerts on position drift |
| `shunya/live/signals.py` | Loads bars and takes the signal-date row of `FinStrat.weights()` over the lookback, so decay matches the backtest |
| `shunya/live/broker.py` | Alpaca REST access; every submit re-checks the kill switch |
| `shunya/live/control.py` | Sticky kill switch: `halt` / `cancel` / `flatten` |
| `shunya/live/store/` | `live_*` tables (`PostgresLiveStore`) |
| `api/live_main.py`, `api/routers/live.py` | Hosted API, authenticated with `X-Shunya-Live-Token` |
| `api/routers/live_bridge.py` | Local proxy: deploy, status, kill fallback |
| `ui/src/pages/LivePage.tsx` | Live dashboard (polls every 15 s) |

## Timing

All times come from Alpaca's calendar, so holidays, half-days and DST need no special handling.

- **Submit window, `open`:** `T.close + 4h15m` to `N.open − 8 min` (20:15 → 09:22 ET on a normal day). Alpaca accepts OPG orders from 19:00 to 09:28 ET; the later start lets late prints and corrections settle into the daily bar.
- **Submit window, `close`:** 15:45:10 to 15:49 ET on a normal day. The pre-close bar ends at 15:30, because the free plan serves SIP data 15 minutes late and Alpaca stops taking CLS orders at 15:50.
- **Reconcile:** from 5 minutes after the opening auction and 15 minutes after the closing one. Fills are recorded, split across sleeves pro rata to their requests, and checked against Alpaca positions.
- **Idempotency:** one `live_runs` row per book, session and mode. Client order ids are `shy-{book}-{YYYYMMDD}-{SYMBOL}` (close mode adds a `c`), so a retry cannot double-submit. A failed run is re-claimed up to 3 times inside the window; a run stuck in `running` for 30 minutes is re-claimed as crashed.
- **Blocking:** a new submission waits while an earlier run is still unreconciled.

## Market data

The runner first downloads whatever the database lacks for its tickers (bars, corporate actions, and in close mode today's pre-close bar), then builds its panel **from the database through the same provider as a backtest**. A live signal and a backtest therefore use the same rows and the same adjustments.

- **Close-mode history:** pre-close bars are slow to download (Alpaca serves about 25 symbol-sessions per call, 200 calls a minute). The scheduler loads the look-back of active close sleeves ahead of time and leaves only today's bar for the submit window. Right after deploying a large close-mode sleeve, allow time for that before 15:45 ET.
- **Look-back:** at least 320 days are always loaded, even when a sleeve asks for less, because the panel features need 200 bars.
- **Retries:** a run that fails is tried three times. Waiting for late pre-close bars does not count; it is retried until the window closes.
- **Gaps:** halted or suspended names can lack a bar on the signal date. Up to 5% of a universe may be missing, and names without a bar are skipped. Beyond that the run fails and auto-halts.
- **Fundamentals:** when `DATABASE_URL` is set, the runner attaches SEC `fun.*` from `sec_facts`, the same store backtests use.

## Books and sleeves

- **Strategy version:** a frozen snapshot of alpha source, FinStrat config, optional FinBT `constraints` JSON, ticker list and lookback. The hosted runner never reads research tables.
- **Book:** a fraction of account equity plus a `risk_config` (`max_drawdown`, `max_single_name_fraction` default 0.10, `max_rejections` default 3, `max_equity_jump` default 0.25). v1 allows one active book per account.
- **Sleeve:** a strategy version with a weight in its book.
  - `active`: trades its signal. `ramp_days` phases in a new sleeve's weight.
  - `paused`: holds its recorded shares.
  - `draining`: target 0.
  - `retired`: ignored.
- **Constraints:** when a version stores `ConstraintsConfig` (group gross/net, turnover budget, ADV participation), `plan_book` applies the shared dict helpers from `shunya.algorithm.targets` per active sleeve before book-level risk vetting. Group caps need Sector/Industry on the panel (`DATABASE_URL` + `symbol_reference`); ADV uses signal-day `Close * Volume`. Breach mode `raise` auto-halts.
- **Netting:** sleeve targets are summed, vetted by `PortfolioRiskEngine` (book gross cap and single-name cap; see [Strategy and backtest](strategy-and-backtest.md#risk-vetting)), fitted to whole shares (see [Best whole-share positions](#best-whole-share-positions)) and netted against Alpaca positions and working orders.
- **Modes in one book:** sleeves of both modes can share a book. Each run trades its own mode and holds the recorded shares of the other.
- **Limits:** neutralization `none` or `market` only (sector/industry neutralization still unsupported live).

## Best whole-share positions

Auctions take whole shares only, so a stock that costs more than its target cannot be held at the right size. Each run therefore chooses all positions together (`shunya/algorithm/lot_sizing.py`): the whole shares with the lowest **expected tracking error** against the ideal portfolio, which is how far the book's yearly return is likely to stray from it.

- **Substitution:** money meant for a stock that is too expensive goes to affordable ones that move like it. How stocks move together comes from one year of daily returns, shrunk towards a common correlation ([Ledoit and Wolf](https://econ-papers.upf.edu/papers/691.pdf)).
- **Limits:** only names the signal wants, on the side it wants; no more money than the target total; no name above `max_single_name_fraction` of equity unless its target already is; shares of sleeves that do not trade now stay.
- **Trading cost:** a change must improve the tracking error by more than `TRADE_PENALTY` (1% a year per 100% of turnover), which keeps look-alikes from being swapped every day.
- **Run detail:** `position_fit` has the names and dollars wanted and held, the names whose target is below one share, the highest share price and the tracking error. If that is above about 2% a year, the book is small for its universe: give it more capital or fewer names.

Measured on the momentum signal with S&P 100 members, July 2022 to December 2024, trading every day:

| Book | Tracking error, each name rounded alone | Fitted together | Daily turnover |
|---|---|---|---|
| 5,000 USD | 5.3% | 3.1% | 4.7% → 3.6% |
| 10,000 USD | 2.5% | 1.8% | 6.1% → 3.7% |
| 25,000 USD | 1.0% | 0.8% | 5.7% → 4.0% |
| 10,000 USD, with shorts | 2.5% | 1.8% | 5.1% → 2.8% |
| 50,000 USD, with shorts | 0.5% | 0.5% | 5.9% → 3.8% |

Backtests trade fractional shares by default, so they show the ideal portfolio. With `"finbt": {"cash": 7_000, "whole_shares": True}` in `BACKTEST` they hold what a book of that size can hold.

## Selling short

A sleeve whose `CONFIG` says `"long_only": False` also holds short positions. Deploying fails when the setting is missing, and versions stored before it existed stay buy only.

- **Which stocks:** only those Alpaca lists as `easy_to_borrow`, which cost no borrow fee. Before each run the others get a target of zero, and an open short in one of them is bought back. The run's `messages` name them; the sleeve is then slightly net long.
- **Size:** the book's gross cap counts longs and shorts together, so shorts never add leverage. The single-name cap applies to both sides. Each run resizes positions, which cuts back a short that has risen.
- **Reversals:** Alpaca rejects an order that goes from long to short, and any second one while the first works. The auction closes the old position, and a market order opens the other side once that has filled (`open`, from 5 minutes after the open). `close` runs open it the next day.
- **Needs:** an Alpaca margin account with at least 2,000 USD. Otherwise every short target becomes zero.
- **Risks that backtests miss:** a short can lose more than its value, Alpaca can recall borrowed shares, and a recalled or hard-to-borrow stock has often just jumped. Paper accounts simulate neither dividends nor borrow fees, so paper results of short books look better than real ones.

## Completing the basket

A cross-sectional signal is a bet on the whole basket, so a partial fill is a different portfolio. No exchange offers all-or-none across symbols, and Shunya does not undo a partly filled basket: selling the filled names again costs the spread twice, and one halted stock would cancel every other trade.

- **Before sending:** money meant for a stock that Alpaca does not trade that day goes to the sleeve's other stocks. A holding that cannot trade keeps its shares.
- **`open`:** from 5 minutes after the open, what expired or was rejected is sent again as day market orders, up to three times. The run is reconciled when they are done. Orders still working 45 minutes before the close are cancelled. Orders cancelled by the operator or the kill switch are not sent again.
- **Still incomplete:** an alert names the stocks, and the next run trades the difference. A trading halt or a broker outage can always cause this.
- **`close`:** nothing can follow the closing auction, so the next run trades the difference.
- **Paper accounts:** Alpaca does not run a paper auction. It simulates OPG orders as market orders and cancels what has not filled about 30 seconds after the open ([Alpaca forum](https://forum.alpaca.markets/t/recently-seeing-partial-fills-on-market-opg-order-s-p500-stocks/13906)), so low auction fill rates there say little about a real account.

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

## Observability

**Trade log:** after every tick the scheduler copies new fills from Alpaca into `live_fills` and writes each to its log. See them with `shunya-live trades` or in the **Alpaca account** section of the Live page, next to the cash, total value and holdings. Both compare the fills with our own order records and mark trades that Shunya did not place.

- **Run detail** (`GET /live/runs/{id}`): sleeve targets, orders and fills of one run, with `execution` = orders, rejections, unfilled orders, fill rate and slippage of the auction price against the price the signal used.
- **Auction fills are not guaranteed.** See [Completing the basket](#completing-the-basket). `execution.auction_fill_rate` is the share filled by the auction, `fill_rate` the share after completion.
- **Alerts:** set `SHUNYA_LIVE_ALERT_URL` to receive run errors, automatic halts and position drift as a `{"text": ...}` POST (Slack-compatible). `SHUNYA_LIVE_HEARTBEAT_URL` is pinged after each tick, so a monitor there reports missed ticks.

CLI: `shunya-live run | tick [--now ISO] | plan --book ID [--mode open|close] | halt --level halt|cancel|flatten --reason ... | resume --reason ... | status`. See [CLI](../reference/cli.md).
