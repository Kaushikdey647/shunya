# Local development

Run Timescale, the FastAPI service and the Vite UI on your machine.

## One command

```bash
./scripts/local-dev-all.sh                 # DB + migrate + API + UI
./scripts/local-dev-all.sh --seed-alphas   # same, then insert the bundled example alphas
```

The script checks for Docker, `uv` and Node.js 20+, creates `.env` (adding a default `DATABASE_URL=postgresql://postgres:postgres@127.0.0.1:5432/shunya` if none is set), runs `docker compose up -d timescaledb`, `uv sync --extra dev --extra api --extra timescale`, `shunya-timescale migrate`, starts uvicorn on **:8000**, runs `npm ci` if `ui/node_modules` is missing, then `npm run dev`. Ctrl+C on the UI also stops the API.

It does not load data: see [Load market and reference data](load-market-data.md).

## Step by step

### 1. Python dependencies

```bash
uv sync --extra dev --extra api --extra timescale
cp .env.example .env    # set DATABASE_URL, APCA_*, SHUNYA_SEC_USER_AGENT as needed
```

The API reads `.env` at startup; restart it after edits.

### 2. Database and migrations

```bash
docker compose up -d timescaledb
export DATABASE_URL=postgresql://postgres:postgres@localhost:5432/shunya
uv run shunya-timescale migrate
```

Without a database the API still starts; alpha CRUD, the backtest queue, `/data/dashboard`, universes and settings overlays need it.

### 3. API

```bash
uv run uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
curl -sSf http://127.0.0.1:8000/healthz
```

OpenAPI: `http://127.0.0.1:8000/docs`. The backtest worker runs inside this process.

- **CORS:** only needed when the UI calls the API from another origin without the Vite proxy: `SHUNYA_CORS_ORIGINS=http://localhost:5173` (comma-separated, no trailing slash).
- **Alpha Studio AI (optional):** `SHUNYA_API_OLLAMA_HOST=http://127.0.0.1:11434` and optionally `SHUNYA_API_OLLAMA_MODEL`. See [Write alphas in Alpha Studio](write-alphas-in-studio.md).

### 4. UI

```bash
cd ui
npm ci
npm run dev
```

Open the URL Vite prints (default **http://localhost:5173**). The dev server proxies `/api` to `API_PROXY_TARGET` (default `http://127.0.0.1:8000`). Other setups: [Use the web app → Configuration](use-the-web-app.md#configuration).

### 5. Tests

```bash
uv run pytest -q --ignore=tests/test_timescale_integration.py
cd ui && npm test
```

Tests that need Postgres are skipped or fail without a database. `tests/test_timescale_integration.py` runs against `DATABASE_URL`, or a Timescale testcontainer with `SHUNYA_RUN_TIMESCALE_CONTAINER=1`.

## Docker Compose instead

`docker compose up --build` runs the whole stack in containers (UI on **http://localhost:8080**); see [Quickstart, path C](../get-started/quickstart.md#path-c-docker-compose-only). To migrate by hand there, set `RUN_MIGRATIONS=0` on `api` and run `docker compose run --rm api uv run shunya-timescale migrate`.

## See also

- [HTTP API](../reference/http-api.md)
- [Configuration](../reference/configuration.md)
