# Install

Requires **Python 3.12+**.

## From PyPI

```bash
pip install shunya-py
```

### Optional extras

| Extra | Purpose |
|-------|---------|
| `timescale` | Postgres/Timescale client (`psycopg`) and the `shunya-timescale` CLI: migrations, Alpaca bar ingest, SEC reference and companyfacts |
| `api` | FastAPI + uvicorn to **run** the `api` HTTP service (the `api` package ships in the wheel; its runtime libraries are opt-in) |
| `risk` | `cvxpy` / `osqp` / scikit-learn for `PortfolioRiskEngine` |
| `notebook` | Jupyter kernel |
| `dev` | pytest, testcontainers, pyright |

```bash
pip install "shunya-py[timescale]"
pip install "shunya-py[api,timescale]"
```

The `shunya-live` CLI (daily runner) is always installed; it needs `timescale` for its Postgres store.

## From a clone (uv)

```bash
git clone https://github.com/Kaushikdey647/shunya.git
cd shunya
cp .env.example .env   # optional; ./scripts/local-dev-all.sh creates it
uv sync --extra dev --extra api --extra timescale
```

Use `uv run …` so the project venv is picked up (`uv run pytest`, `uv run shunya-timescale --help`).

## Web UI (`ui/`)

The React + Vite app is not on PyPI; it lives in the repo. Requires **Node.js 20+** and **npm**.

```bash
cd ui
npm ci
npm run dev
```

Start the API on port **8000** first: the Vite dev server proxies `/api` to it. Build-time and proxy settings are in [Use the web app](../how-to/use-the-web-app.md#configuration).

## Credentials

| What | Needed for |
|------|-----------|
| `DATABASE_URL` | Everything that reads or writes Timescale (backtests, ingest, live runner) |
| `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY` | Alpaca bar / corporate-action ingest, live fetch fallback, live runner |
| `SHUNYA_SEC_USER_AGENT` | SEC `sync-reference` and `ingest-companyfacts` (SEC requires a contact string) |

Full list: [Configuration](../reference/configuration.md).

## Next

- [Quickstart](quickstart.md)
- [Local development](../how-to/local-dev.md)
- [Documentation site](../how-to/docs-site.md) (build these docs locally)
