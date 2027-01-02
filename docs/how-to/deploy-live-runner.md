# Deploy the daily live runner

Run deployed alphas on an Alpaca **paper** account every trading day. Three parts work together: a **live service** holds the books and the kill switch, a **scheduler** trades and updates bars, and your UI manages both through the local API. How the runner decides and trades: [Daily live trading](../concepts/live-trading.md).

## Option A: everything on your machine

```bash
cp .env.example .env      # APCA_* paper keys, SHUNYA_ALPACA_PAPER=1, SHUNYA_API_ADMIN_TOKEN, SHUNYA_LIVE_TOKEN
docker compose up --build
```

Compose starts the database, the research API, the UI (<http://localhost:8080>), the `live` service and the `scheduler`. The machine must be awake at the times below; missed windows are not made up.

Without Docker, run the same three processes:

```bash
uv run uvicorn api.live_main:app --port 8001    # live service
uv run shunya-live run                          # scheduler
SHUNYA_LIVE_URL=http://localhost:8001 uv run uvicorn api.main:app --port 8000
```

| ET (normal day) | What must be running |
|---|---|
| 20:15 – 09:22 | `open` mode: market-on-open orders |
| 15:45 – 15:49 | `close` mode: market-on-close orders |
| 19:30 | daily bar update |

Skip to [step 3](#3-create-a-book-and-deploy-a-sleeve).

## Option B: Railway

```
Local machine                                   Railway
UI ─► local API ─(SHUNYA_LIVE_URL + token)────► live web: api.live_main (status / books / kill)
        │                                       scheduler: shunya-live run
        └─ fallback kill with local APCA_* keys   Postgres + TimescaleDB ─► Alpaca
```

### 1. Railway services

Create a project with a Postgres database that has the **TimescaleDB** extension (the scheduler stores bars) and two services from this repo:

| Service | Config-as-code path | Start command |
|---------|--------------------|---------------|
| live web | `deploy/railway/live-web.toml` | `uvicorn api.live_main:app --port $PORT` (health check `/healthz`) |
| scheduler | `deploy/railway/live-scheduler.toml` | `shunya-live run`, always on, one instance |

Both build with `uv sync --frozen --extra api --extra timescale --no-dev`. The Railway setup has not been run end to end yet.

Set these variables on **both** services:

| Variable | Value |
|----------|-------|
| `DATABASE_URL` | reference to the Railway Postgres |
| `SHUNYA_LIVE_TOKEN` | shared secret; clients send it as `X-Shunya-Live-Token` |
| `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY` | Alpaca **paper** keys |
| `SHUNYA_ALPACA_PAPER` | `1` |
| `SHUNYA_LIVE_HEARTBEAT_URL` | optional dead-man's switch pinged after each tick (e.g. healthchecks.io) |
| `SHUNYA_LIVE_ALERT_URL` | optional webhook for errors, halts and position drift (Slack-compatible) |

Real-money keys are refused unless `SHUNYA_LIVE_ALLOW_REAL_MONEY=1`.

The web service upgrades the schema (Alembic `upgrade head`, which includes the `live_*` tables) on startup (`RUN_MIGRATIONS=1`, the default). From a shell you can run `shunya-live migrate` instead.

The repo-root `railway.toml` is the separate **research API** service (`uvicorn api.main:app`, health check `/healthz`); it needs `DATABASE_URL`, a one-off `shunya-timescale migrate`, and `SHUNYA_CORS_ORIGINS` if the UI is hosted elsewhere. The live runner does not depend on it.

### 2. Connect your local API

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

From then on the scheduler submits each sleeve's orders in its own window and reconciles fills after the auction. Deploy a `close`-mode sleeve at least an hour before the close, so its pre-close history can load.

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

## Runbook

| Symptom | What happened | What to do |
|---|---|---|
| **Missed window** (heartbeat alert, no run for a session) | the scheduler was down or the machine asleep | Nothing to repair: positions stay as they were and the next window trades the difference. Restart it and check `shunya-live status`. |
| **Many rejected orders**, automatic halt | more than `max_rejections` orders refused, for example no buying power or a halted stock | Read the reasons in the run detail. Fix the cause, then `shunya-live resume --reason "..."`. |
| **Low fill rate** | auction orders expire when the auction does not fill them | Expected on paper, where OPG fills are partial. The next run trades the rest. If it persists, use more liquid names. |
| **Position drift** | someone traded in the account, or a split changed share counts | Compare `mismatches` in `shunya-live status`. Undo the manual trade, or drain the sleeve and deploy it again. |
| **Stale or missing bars** | Alpaca had no bars yet, or an ingest failed | `shunya-timescale update-daily`, then `shunya-live plan --book ID` to check. In close mode the runner retries inside the window. |
| **Bars look wrong** | late correction or missing corporate action | `shunya-timescale ingest-bars --symbols "X" --start ... --end ...` overwrites them; `ingest-corporate-actions` recomputes the factors. |
| **Drawdown halt** | equity fell more than `max_drawdown` below its peak | A human decision. `resume` re-arms trading; `--level flatten` closes everything. |

## See also

- [CLI](../reference/cli.md) (`shunya-live`)
- [Configuration](../reference/configuration.md)
