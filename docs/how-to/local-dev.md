# Local development

Run Timescale, the FastAPI service and the Vite UI on your machine.

## One command

```bash
./scripts/local-dev-all.sh                 # DB + migrate + API + UI
```

The script checks for Docker, `uv` and Node.js 20+, creates `.env` (adding a default `DATABASE_URL=postgresql://postgres:postgres@127.0.0.1:5432/shunya` if none is set), runs `docker compose up -d timescaledb`, `uv sync --extra dev --extra api --extra timescale --extra ml`, `shunya-timescale migrate`, starts uvicorn on **:8000**, runs `npm ci` if `ui/node_modules` is missing, then `npm run dev`. Ctrl+C on the UI also stops the API.

It does not load data: see [Load market and reference data](load-market-data.md).

## Step by step

### 1. Python dependencies

```bash
uv sync --extra dev --extra api --extra timescale --extra ml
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
- **AI review (optional):** `SHUNYA_API_OLLAMA_HOST=http://127.0.0.1:11434` and optionally `SHUNYA_API_OLLAMA_MODEL`. See [Write algorithms](write-algorithms.md).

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

### When the disk fills up

A rebuild needs about 15 GB free on the drive that holds Docker's disk. If the drive fills up, Docker stops, and its data disk, which holds the database, loses its connection.

- **Before a rebuild:** check free space. `docker builder prune -a` clears the build cache, which slows the next build but keeps images and data.
- **Docker will not start (Windows, WSL 2):** free some space, close Docker Desktop, run `wsl --shutdown`, then start Docker Desktop again. This also closes open Linux windows.
- **Error about `dockerInference`:** with Docker Desktop closed, rename `%LOCALAPPDATA%\Docker\run` and start it again.
- **Never** choose "Reset to factory defaults" or run `docker compose down -v`: both delete the database.
- **Giving space back to Windows:** Docker's disk file does not shrink by itself. With Docker Desktop closed and after `wsl --shutdown`, compact `%LOCALAPPDATA%\Docker\wsl\disk\docker_data.vhdx` with `diskpart` (`select vdisk file=…`, `attach vdisk readonly`, `compact vdisk`, `detach vdisk`) as administrator.

Afterwards, check that the database answers and that trading is in the state you expect (`shunya-live status`).

## See also

- [HTTP API](../reference/http-api.md)
- [Configuration](../reference/configuration.md)
