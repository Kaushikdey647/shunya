# Deploy the daily live runner

Run deployed alphas on an Alpaca **paper** account once a day: a hosted service holds the books and the kill switch, a cron job trades, and your local UI manages it. How the runner decides and trades: [Daily live trading](../concepts/live-trading.md).

```
Local machine                                   Railway
UI ─► local API ─(SHUNYA_LIVE_URL + token)────► live web: api.live_main (status / books / kill)
        │                                       live cron: shunya-live tick (every 15 min)
        └─ fallback kill with local APCA_* keys   Postgres (live_* tables) ─► Alpaca
```

## 1. Railway services

Create a Railway project with a **Postgres** database and two services from this repo:

| Service | Config-as-code path | Start command | Schedule |
|---------|--------------------|---------------|----------|
| live web | `deploy/railway/live-web.toml` | `uvicorn api.live_main:app --port $PORT` (health check `/healthz`) | always on |
| live cron | `deploy/railway/live-cron.toml` | `shunya-live tick` | `*/15 * * * *` (UTC is fine: windows come from Alpaca's calendar) |

Both build with `uv sync --frozen --extra api --extra timescale --no-dev`.

Set these variables on **both** services:

| Variable | Value |
|----------|-------|
| `DATABASE_URL` | reference to the Railway Postgres (`SHUNYA_LIVE_DATABASE_URL` takes precedence if set) |
| `SHUNYA_LIVE_TOKEN` | shared secret; clients send it as `X-Shunya-Live-Token` |
| `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY` | Alpaca **paper** keys |
| `SHUNYA_ALPACA_PAPER` | `1` |
| `SHUNYA_LIVE_HEARTBEAT_URL` | optional dead-man's switch pinged after each tick (e.g. healthchecks.io) |

Real-money keys are refused unless `SHUNYA_LIVE_ALLOW_REAL_MONEY=1`.

The web service upgrades the schema (Alembic `upgrade head`, which includes the `live_*` tables) on startup (`RUN_MIGRATIONS=1`, the default). From a shell you can run `shunya-live migrate` instead.

The repo-root `railway.toml` is the separate **research API** service (`uvicorn api.main:app`, health check `/healthz`); it needs `DATABASE_URL`, a one-off `shunya-timescale migrate`, and `SHUNYA_CORS_ORIGINS` if the UI is hosted elsewhere. The live runner does not depend on it.

## 2. Connect your local API

In the repo-root `.env` of the API you run locally:

```bash
SHUNYA_LIVE_URL=https://<your-live-web>.up.railway.app
SHUNYA_LIVE_TOKEN=<same secret>
SHUNYA_API_ADMIN_TOKEN=<local secret>   # enables the /live bridge on the local API
SHUNYA_API_ALPACA_ENABLED=1                  # kill-switch fallback straight to Alpaca with local APCA_* keys
```

Restart the API. In the UI open **Live** (`/live`) and enter the admin token (kept in the tab's `sessionStorage`).

## 3. Create a book and deploy a sleeve

1. **Live → create a book:** capital fraction of account equity and risk limits (`max_drawdown`, `max_single_name_fraction`, `max_rejections`, `max_equity_jump`). One active book per account.
2. **Deploy:** pick an alpha with inline source and a saved universe (or tickers), a weight and optional ramp days. The local API freezes the alpha source, FinStrat config and Alpaca-tradable tickers into a strategy version on the hosted service and attaches it as a sleeve. Unsupported features (e.g. sector neutralization) are rejected; volume-based alphas get a warning.
3. **Dry run** before the first evening, from any machine with the live variables set:

   ```bash
   shunya-live plan --book <book_id>     # targets and orders, nothing submitted
   shunya-live status                    # kill switch, heartbeat, account, books, ledger drift
   ```

From then on the cron tick submits market-on-open orders after the close and reconciles fills after the next open.

## 4. Operate

| Task | How |
|------|-----|
| Stop new orders | UI kill switch, or `shunya-live halt --level halt --reason "..."` |
| Also cancel queued orders | `--level cancel` (the default) |
| Close everything | `--level flatten` (after hours, closes queue for the next open) |
| Re-arm | `shunya-live resume --reason "..."` (only `resume` clears a kill) |
| Pause / drain a sleeve | sleeve status `paused` (hold) or `draining` (target 0) in the UI |
| Test a tick at a given time | `shunya-live tick --now 2026-01-05T21:00:00-05:00` |

If the hosted service is unreachable, the UI kill falls back to cancelling or flattening directly at Alpaca with the local keys (needs `SHUNYA_API_ALPACA_ENABLED=1`).

## What is still manual

- **Research data:** the cron does not run `shunya-timescale update-daily`; keep stored bars current yourself if backtests should track live (cron services for ingest are [issue #14](https://github.com/Kaushikdey647/shunya/issues/14)).
- **Paper verification:** the end-to-end checklist is [issue #15](https://github.com/Kaushikdey647/shunya/issues/15).
- **Execution modes:** only market-on-open; market-on-close and per-alpha modes are on the [Roadmap](../roadmap.md).

## See also

- [CLI](../reference/cli.md) (`shunya-live`)
- [Configuration](../reference/configuration.md)
