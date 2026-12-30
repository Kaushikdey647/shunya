# CLI

Two console scripts ship with `shunya-py` (install the `timescale` extra for database commands). Generated from the argparse definitions in `shunya/data/timescale/cli.py` and `shunya/live/cli.py`.

## `shunya-timescale`

Data loading for the Timescale database. Every command needs a database URL: `DATABASE_URL`, `SHUNYA_DATABASE_URL`, or `--database-url URL` anywhere on the command line (before or after the subcommand).

```bash
shunya-timescale <command> [options] [--database-url postgresql://postgres:postgres@localhost:5432/shunya]
```

### `migrate`

Upgrade the schema to the latest Alembic revision (`shunya/db/alembic`). No options. See [Database schema](database.md).

### `sync-reference`

SEC `company_tickers.json` + per-CIK submissions (SIC → `sic_codes`) and the Alpaca `/v2/assets` flags (`is_alpaca_tradable`). Needs `SHUNYA_SEC_USER_AGENT`; the Alpaca pass needs `APCA_*` keys.

| Option | Default | Meaning |
|--------|---------|---------|
| `--refresh` | off | Re-fetch submissions for every CIK, not only missing ones. |
| `--limit N` | none | Max submissions to fetch this run. |
| `--skip-submissions` | off | Skip the per-CIK submissions pass. |
| `--skip-alpaca` | off | Leave `is_alpaca_tradable` untouched. |

### `sync-index-memberships`

Populate `symbol_index_membership` (and symbol names) from PyTickerSymbols for the US catalog (SP100, SP500, SP600, NASDAQ100, DOWJONES), in Alpaca symbols (`BRK.B`). Each run replaces the member lists. Memberships are current constituents, not point-in-time. No options.

### `ingest-bars`

Alpaca raw daily bars + trading calendar + corporate actions into `alpaca_bars_daily`. Needs `APCA_*` keys. Symbols Alpaca rejects are skipped and listed under `invalid` in the output.

| Option | Default | Meaning |
|--------|---------|---------|
| `--symbols "AAPL MSFT"` | — | Space- or comma-separated tickers. Mutually exclusive with `--scope`; one is required. |
| `--scope {tradable,data,all}` | — | Symbols from the DB: `is_alpaca_tradable`, `has_alpaca_data`, or all (probes delisted names for data too). |
| `--start YYYY-MM-DD` | required | SIP history begins 2016. |
| `--end YYYY-MM-DD` | required | Clamped to 15 minutes before now; open sessions are skipped. |
| `--feed {sip,iex}` | `sip` | `iex` only as a fallback. |
| `--skip-corporate-actions` | off | Bars and calendar only. |
| `--db-limit N` | none | With `--scope`: max symbols. |
| `--db-offset N` | `0` | With `--scope`: skip the first N symbols. |

### `ingest-corporate-actions`

Alpaca corporate actions for a date range, then recompute stored price/volume factors. Run after bars.

| Option | Default | Meaning |
|--------|---------|---------|
| `--start` | required | Range start. |
| `--end` | required | Range end. |
| `--feed {sip,iex}` | `sip` | Feed whose raw closes feed cash-dividend factors. |

### `update-daily`

Cron job: after the close, re-fetch the last N closed sessions for tradable symbols (heals late corrections).

| Option | Default | Meaning |
|--------|---------|---------|
| `--sessions N` | `5` | Closed sessions to re-fetch. |
| `--feed {sip,iex}` | `sip` | Feed. |

### `ingest-companyfacts`

SEC XBRL companyfacts into `sec_facts`. Needs `SHUNYA_SEC_USER_AGENT`.

| Option | Default | Meaning |
|--------|---------|---------|
| `--zip-path PATH` | none | Local `companyfacts.zip` for a bulk load. |
| `--download-zip` | off | Download `companyfacts.zip` from SEC. |
| `--tradable-only` | off | With a zip load: restrict to Alpaca-tradable CIKs. |
| `--ciks "..."` | none | Space/comma CIKs for an incremental per-CIK refresh. |
| `--limit N` | none | Max CIKs this run. |

Without a zip, the command refreshes the given `--ciks`, else every Alpaca-tradable CIK (capped by `--limit`); when there are none it exits with status 2 (run `sync-reference` first). `--download-zip` is unverified against live SEC.

## `shunya-live`

The daily live runner (Alpaca, REST only). Uses `DATABASE_URL` (or `SHUNYA_DATABASE_URL`), and refuses real-money keys unless `SHUNYA_LIVE_ALLOW_REAL_MONEY=1`.

| Command | Options | Meaning |
|---------|---------|---------|
| `migrate` | — | Apply the `live_*` table migrations. |
| `tick` | `--now ISO8601` (override the current time, for testing) | One scheduler firing; run from cron every ~15 minutes. Exit 0 when the result is `ok` or `halted`, else 1. |
| `plan` | `--book BOOK_ID` (required) | Dry run: compute targets and orders for a book without submitting. |
| `halt` | `--level {halt,cancel,flatten}` (default `cancel`), `--reason TEXT` (required) | Engage the kill switch. |
| `resume` | `--reason TEXT` (required) | Re-arm trading. |
| `status` | — | Kill switch, heartbeat, account, books, ledger drift (JSON). |

See [Daily live trading](../concepts/live-trading.md) and [Deploy the daily live runner](../how-to/deploy-live-runner.md).
