# Shunya HTTP API (`api/`)

FastAPI service for alphas, backtests (queued in Postgres and run by an in-process worker loop), universes, index catalog, data coverage, instruments, market widgets, settings and the daily live runner bridge. The React app in [`ui/`](../ui/README.md) talks to it under `/api`.

## Run locally

```bash
uv sync --extra api --extra timescale --extra ml
export DATABASE_URL=postgresql://postgres:postgres@localhost:5432/shunya
uv run shunya-timescale migrate
uv run uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

OpenAPI: <http://127.0.0.1:8000/docs>. Liveness: `GET /healthz`; readiness (Postgres + Alpaca): `GET /health`. The hosted live runner API is `api.live_main:app`.

## Where things are documented

- Routes and behaviour beyond OpenAPI: [HTTP API reference](https://kaushikdey647.github.io/shunya/reference/http-api/)
- Environment variables (`SHUNYA_API_*`, `DATABASE_URL`, Alpaca, Ollama): [Configuration](https://kaushikdey647.github.io/shunya/reference/configuration/)
- Tables: [Database schema](https://kaushikdey647.github.io/shunya/reference/database/)
- Backtest job flow and benchmark: [Strategy and backtest](https://kaushikdey647.github.io/shunya/concepts/strategy-and-backtest/)
- Local stack (API + UI + Timescale): [Local development](https://kaushikdey647.github.io/shunya/how-to/local-dev/)

## Layout

| Path | Role |
|------|------|
| `main.py` | App factory, routers, CORS, startup worker loop |
| `routers/` | HTTP endpoints (validate, delegate) |
| `repositories/` | SQL for `api_*` tables |
| `services/` | Instrument, market and universe analytics helpers; `model_lab.py` turns experiments into training jobs |
| `worker.py`, `worker_job.py`, `runner.py` | Backtest queue → `FinTs` / `FinStrat` / `FinBT` → serialized result + benchmark |
| `settings.py`, `tunable_config.py` | `SHUNYA_API_*` settings and the `api_runtime_config` overlay |
| `live_main.py`, `routers/live*.py` | Daily live runner API and bridge |

## Tests

```bash
uv run pytest -q tests/test_api
```

Database-backed API tests need `DATABASE_URL` (or `SHUNYA_RUN_TIMESCALE_CONTAINER=1`); see [`tests/test_api/conftest.py`](../tests/test_api/conftest.py).
