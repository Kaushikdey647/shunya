# Bootstrap scripts (API + UI + database)

Use these **after** Postgres/Timescale is reachable and **`shunya-timescale migrate`** has been applied (see [Local development: API, worker, and UI](local-dev-api-ui.md) or `./scripts/local-dev-all.sh`). Run from the **repo root** with **`uv run`** so imports resolve.

## Order of operations

1. **Database up** — e.g. Docker Compose **`timescaledb`**, or any Postgres URL in **`DATABASE_URL`** / **`SHUNYA_DATABASE_URL`**.
2. **Migrations** — `uv run shunya-timescale migrate`.
3. **Reference + OHLCV** — `sync-reference`, then `ingest-ohlcv` (Alpaca; needs **`APCA_*`**). Compose **`bootstrap`** does this when the DB looks empty.
4. **Optional example alphas** — `scripts/bootstrap_example_alphas.py` so **`GET /alphas`** lists the bundled examples.

`./scripts/local-dev-all.sh` covers steps 1–2 and starts the API + Vite UI. Pass **`--seed-alphas`** to also run step 4.

## `local-dev-all.sh`

```bash
./scripts/local-dev-all.sh              # DB + migrate + API + UI
./scripts/local-dev-all.sh --seed-alphas   # same, then example alphas
./scripts/local-dev-all.sh --help
```

## `bootstrap_example_alphas.py`

Inserts rows into **`api_alphas`** from **`examples.alphas.ALL_ALPHAS`** (idempotent: skips names that already exist).

```bash
uv sync --extra api --extra timescale
export DATABASE_URL=postgresql://postgres:postgres@127.0.0.1:5432/shunya
uv run python scripts/bootstrap_example_alphas.py
```

## Alpaca OHLCV ingest (replaces removed Yahoo bootstrap scripts)

```bash
uv sync --extra timescale
export DATABASE_URL=postgresql://postgres:postgres@127.0.0.1:5432/shunya
# APCA_API_KEY_ID / APCA_API_SECRET_KEY required
uv run shunya-timescale sync-reference
uv run shunya-timescale sync-index-memberships
uv run shunya-timescale ingest-ohlcv --symbols-from-db --start 2016-01-01 --end 2026-01-01 --source alpaca_sip
```

For **`fun.*`**, run **`ingest-companyfacts`** after **`sync-reference`**.

## Live L1 WebSocket (optional)

```bash
uv run python scripts/diag_alpaca_l1_ws.py http://127.0.0.1:8000 AAPL 30
```

## Environment

- **`DATABASE_URL`** or **`SHUNYA_DATABASE_URL`** (some scripts also accept **`--database-url`**).
- Optional **`SHUNYA_TLS_VERIFY`**: unset or `1` / `true` for strict TLS on Alpaca; use `0` / `false` only behind broken TLS inspection.

## See also

- [Timescale first-run checklist](timescale-checklist.md)
- [Local Timescale](../data_timescale.md)
- [Quickstart](../quickstart.md) — Path B full stack
