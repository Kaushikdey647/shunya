# Use the web app

The React + Vite app in `ui/` is the front end for the FastAPI service. The browser edits, configures and visualizes; backtests and alpha execution run on the server.

![Dashboard](../dashboard.png)

## Pages

`/` is a static landing page (no API calls). The app shell's sidebar has three sections ([`ui/src/nav/primaryNav.ts`](https://github.com/Kaushikdey647/shunya/blob/main/ui/src/nav/primaryNav.ts)).

### Research

| Page | What it shows |
|------|---------------|
| **Dashboard** `/dashboard` | macro strip and watchlist (`POST /market/snapshot`), movers (`GET /market/movers`), headlines (`GET /market/headlines`), recent backtests, API health. The watchlist lives in browser `localStorage` (`shunya_watchlist_v1`) |
| **Search** `/search` | ticker / name search over the symbol master (`GET /instruments/search`) |
| **Instrument** `/instruments/:symbol` | chart from stored Alpaca bars (`GET /instruments/{symbol}/ohlcv`; daily bars, weekly / monthly for 5Y and All) and Alpaca news. If the period is not ingested, it offers a download instead of a partial chart. Equities can be added to a saved universe |
| **Data summary** `/data` | coverage of `alpaca_bars_daily` (`GET /data/dashboard`): KPIs, sector/industry pies, risk vs log total return from adjusted closes (`100 · ln(c_last / c_first)`, scatter winsorized at 1–99%), completeness histogram, and the ten tickers with the largest gaps. Coverage buckets: `auto`, `day`, `week`, `month` |
| **Downloads** `/downloads` | download / ingest jobs (`GET /downloads`) with a progress bar per job, polled every 2 s while a job is queued or running. Jobs start from the "Download missing data?" prompt on the instrument chart and on backtest submit. See [Load market data](load-market-data.md#download-from-the-ui) |
| **Settings** `/settings` | effective runtime tunables and their sources (`GET /settings/app`). Saving needs a database and, when `SHUNYA_API_TRADE_DESK_TOKEN` is set on the API, that token |

### Studio

| Page | What it shows |
|------|---------------|
| **Studio** `/studio`, `/studio/new`, `/studio/:alphaId` | alpha list, create form, editor workspace; see [Write alphas in Alpha Studio](write-alphas-in-studio.md). Old `/alphas/*` links redirect here |
| **Universes** `/universe`, `/universe/:id` | saved universes (`/universes` API) |
| **Backtests** `/backtests`, `/backtests/new`, `/backtests/:jobId` | job list, new job, results; see [Backtest from the web UI](backtest-from-ui.md) |

**Universe detail** has two tabs:

- **Overview:** members, sector/industry breakdown (SEC SIC), median market cap (latest SEC shares outstanding × latest close) and how many members have one.
- **Risk & structure:** `GET /universes/{id}/return-analytics` over adjusted daily closes, lookback 1y / 2y / 5y: simple and log return correlation heatmaps, cross-sectional volatility, PCA (explained variance, PC1 score, PC1 vs PC2 loadings) and concentration (HHI, CR5, CR10, top holdings, weighted by market cap).

### Trade

| Page | What it shows |
|------|---------------|
| **Live** `/live` | dashboard for the hosted daily runner: status, kill switch, books and sleeves, deploy an alpha + universe as a sleeve, recent runs. Polls every 15 s through the local API bridge; see [Deploy the daily live runner](deploy-live-runner.md) |
| **Portfolios** `/portfolios`, `/portfolios/:id` | blend alphas into a portfolio config. Stored in browser `localStorage` only |
| **Risk** `/risk` | risk surface over the same browser-local state |

Keyboard shortcuts (⌘/Ctrl+K palette, ⇧Space ticker jump, ⇧↑/⇧↓ through the sidebar): [UI keyboard shortcuts](../reference/ui-keyboard-shortcuts.md).

## Configuration

Vite reads `.env`, `.env.local` and `.env.[mode]` from `ui/` at dev and build time; only `VITE_*` variables reach client code. Start from `ui/.env.example`.

The client calls `import.meta.env.VITE_API_BASE ?? '/api'` (`ui/src/api/client.ts`).

| Scenario | Setting |
|----------|---------|
| Local dev | `VITE_API_BASE=/api` (default). `ui/vite.config.ts` proxies `/api` to `API_PROXY_TARGET` (default `http://127.0.0.1:8000`) and strips the prefix |
| Vite inside Docker next to the API | `API_PROXY_TARGET=http://api:8000` in the Vite process environment (read by `vite.config.ts`, not a `VITE_` variable) |
| Compose UI image | built with `VITE_API_BASE=/api`; nginx (`ui/docker/nginx.conf`) proxies `/api/` to `http://api:8000/` |
| API on another origin | `VITE_API_BASE=https://api.example.com` at `npm run build` time, plus `SHUNYA_CORS_ORIGINS` on the API |

| Command | Use |
|---------|-----|
| `npm run dev` | dev server with HMR |
| `npm run build` | typecheck + production bundle in `dist/` |
| `npm run preview` | serve the build locally |
| `npm run start` | `vite preview` on `0.0.0.0:$PORT` (hosting) |
| `npm test` | vitest |

`ui/src/api/types.ts` is maintained by hand to mirror the FastAPI models; update it with breaking API changes.

## Source layout

| Path | Role |
|------|------|
| `src/api/` | `apiFetch`, endpoints, DTO types |
| `src/alphaEditor/` | Monaco completions and inline DSL hints |
| `src/components/` | shell, charts, editors |
| `src/pages/` | route screens (`App.tsx` holds the router) |
| `src/mantine/theme.ts` | theme (dark terminal chrome, amber primary, IBM Plex Mono); tokens in [UI design tokens](../reference/ui-design-tokens.md) |
