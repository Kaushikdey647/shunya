# Research area (sidebar)

Routes under **Research** in the UI shell (`ui/src/components/SideNav.tsx`).

## Service root (`/`) — landing

The root URL is a **static** landing screen (no sidebar, no API calls): Matrix-style presentation, feature copy, a link to the [documentation site](https://kaushikdey647.github.io/shunya/), and a call-to-action into the app shell at **`/dashboard`**.

## Dashboard (`/dashboard`)

![Research dashboard](../dashboard.png)

Dashboard cards: macro strip, movers, market headlines, recent backtests feed, health mini-card, and a **watchlist**.

**Watchlist** uses **`POST /market/snapshot`** and persists tickers in **`localStorage`** (`shunya_watchlist_v1`). It is browser-local until a server-backed watchlist exists.

## Search (`/search`)

Ticker and instrument search; results link into instrument detail where applicable.

## Data summary (`/data`)

Coverage and analytics views driven by **`POST /data`**, **`GET /data/dashboard`**, and related API routes. Expect richer behavior when **`DATABASE_URL`** is configured on the API.

The page shows KPIs, sector/industry pies, **risk vs log total return** (**`log_return_pct`** from the API: **`100 * ln(c_last / c_first)`** when both endpoint closes are positive; scatter positions use **1–99% winsorization** on vol and log return so outliers do not compress the cloud), a completeness histogram, and a **missing-coverage** pie: inverted completeness (**100% − completeness %**) for the **ten** tickers with the largest gaps (no per-ticker heatmap or full instrument table).

## Settings (`/settings`)

- **App / runtime** — reads **`GET /settings/app`** (effective tunables and sources). Patches require **`X-Shunya-Trade-Desk-Token`** when **`SHUNYA_API_TRADE_DESK_TOKEN`** is set on the API (see [HTTP API (overview)](../reference/http-api-package.md)).

## Instrument detail (`/instruments/:symbol`)

**Chart & news** only. Historical OHLCV comes from **`GET /instruments/{symbol}/ohlcv`** (Alpaca / Timescale routing) plus optional ticker news. Realtime L1 / Live Data was removed (#16); algorithms and the live runner are daily-only.

## See also

- [Design tokens (typography & layout)](design-tokens.md)
- [HTTP API (overview)](../reference/http-api-package.md)
- [Local dev](../how-to/local-dev-api-ui.md)
