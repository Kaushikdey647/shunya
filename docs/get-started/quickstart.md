# Quickstart

Pick one path.

!!! note "Backtest jobs run inside the API process"

    `uvicorn api.main:app` starts an in-process loop that claims queued backtests from Postgres ([`api/main.py`](https://github.com/Kaushikdey647/shunya/blob/main/api/main.py) lifespan). There is no separate worker to start, locally or in Docker Compose.

---

## Path A: Python library

For notebooks and scripts. Daily bars come from Timescale, so you need a database with ingested Alpaca bars ([Load market and reference data](../how-to/load-market-data.md)).

```bash
pip install "shunya-py[timescale]"
export DATABASE_URL=postgresql://postgres:postgres@localhost:5432/shunya
```

```python
import jax.numpy as jnp
from shunya import CostModel, FinBT, FinStrat, FinStratParams, FinTsConfig, TimescaleAlpacaProvider, FinTs

cfg = FinTsConfig(start_date="2023-01-01", end_date="2024-01-01", ticker_list=["AAPL", "MSFT", "NVDA"])
fts = FinTs(cfg, TimescaleAlpacaProvider())

def alpha(ctx) -> jnp.ndarray:
    return ctx.cs.rank(ctx.close / ctx.ts.mean(ctx.close, 50))

fs = FinStrat(fts, alpha, FinStratParams(neutralization="market", truncation=0.02))
res = FinBT(fs, cash=100_000.0, costs=CostModel(commission=0.0005, slippage_frac=0.0005)).run()
print(res.metrics)
```

Background: [Panels and operators](../concepts/panels-and-operators.md), [Strategy and backtest](../concepts/strategy-and-backtest.md).

---

## Path B: full stack from a clone

Needs Docker, [uv](https://docs.astral.sh/uv/) and Node.js 20+.

```bash
git clone https://github.com/Kaushikdey647/shunya.git
cd shunya
./scripts/local-dev-all.sh
```

The script creates `.env` from `.env.example`, starts TimescaleDB with Docker Compose, runs `uv sync` and `shunya-timescale migrate`, starts the API on **:8000** and the Vite UI (default **http://localhost:5173**). It does not ingest data; follow [Load market and reference data](../how-to/load-market-data.md) next.

Smoke checks:

```bash
curl -sSf http://127.0.0.1:8000/healthz   # HTTP 200; OpenAPI at http://127.0.0.1:8000/docs
```

---

## Path C: Docker Compose only

Needs only Docker.

```bash
git clone https://github.com/Kaushikdey647/shunya.git
cd shunya
cp .env.example .env    # required by the api service; add APCA_* and SHUNYA_SEC_USER_AGENT for ingest
docker compose up --build
```

Services ([`docker-compose.yml`](https://github.com/Kaushikdey647/shunya/blob/main/docker-compose.yml)):

| Service | What it does |
|---------|--------------|
| `timescaledb` | Postgres 16 + Timescale on :5432 |
| `bootstrap` | One-shot: `migrate`; if fewer than `SHUNYA_COMPOSE_BOOTSTRAP_MIN_SP100_BARS` (default 50) SP100 members have `sip` bars, runs `sync-reference`, `sync-index-memberships`, then `ingest-bars --scope tradable --feed sip` from `SHUNYA_COMPOSE_BOOTSTRAP_START` (default 2016-01-01). `SHUNYA_COMPOSE_AUTO_BOOTSTRAP=0` = migrate only |
| `api` | uvicorn on :8000; runs `migrate` first when `RUN_MIGRATIONS=1` (default) |
| `ui` | nginx + static build on **http://localhost:8080**, proxying `/api` to the API |

`DATABASE_URL` in the Compose file overrides `.env` so containers reach `timescaledb`. The first full bar ingest takes a long time.

```bash
curl -sSf http://127.0.0.1:8080/api/healthz
```

---

## First five minutes in the UI

1. **Studio** (`/studio`): open one of the example algorithms, or [add your own file](../how-to/write-algorithms.md).
2. Press **Run backtest**.
3. Open the job under **Backtests** when it succeeds.

Walkthrough: [Backtest from the web UI](../how-to/backtest-from-ui.md).

## Next

| Goal | Page |
|------|------|
| Fill the database | [Load market and reference data](../how-to/load-market-data.md) |
| How the pieces fit | [Architecture](../concepts/index.md) |
| Trade daily on Alpaca paper | [Deploy the daily live runner](../how-to/deploy-live-runner.md) |
| Commands and env vars | [CLI](../reference/cli.md), [Configuration](../reference/configuration.md) |
