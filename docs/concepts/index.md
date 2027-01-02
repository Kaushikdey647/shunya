# Architecture

Shunya is a daily systematic equity stack built on Alpaca. One pipeline serves research, backtests and live trading:

**stored data → `FinTs` panel → alpha over `AlphaContext` → `FinStrat` targets → `FinBT` backtest or the daily live runner.**

Alpaca is the only market data source and the only broker. Daily bars come from the SIP feed (IEX as fallback). Reference data and fundamentals come from SEC. Everything is loaded into Postgres/Timescale by CLI jobs, and research and backtests read from the database, never from an external API per run.

## Components

| Part | Role |
|------|------|
| **`shunya`** (PyPI `shunya-py`) | Library: data providers, `FinTs`, `AlphaContext` operators, `FinStrat`, `FinBT`, risk vetting, live runner. |
| **`shunya-timescale`** CLI | Loads SEC reference data, Alpaca daily bars and corporate actions, SEC companyfacts. Includes the `update-daily` cron job. |
| **`shunya-live`** CLI | Daily live runner (`tick`), dry run (`plan`), kill switch (`halt` / `resume`), `status`. |
| **`api/`** | FastAPI app: alphas, async backtest queue (worker runs in the API process), universes, indices, data dashboard, instruments, settings, live bridge. |
| **`ui/`** | Vite + React app: Studio (runs algorithm files), backtests, universes, data dashboard, instrument pages, Live dashboard. |
| **Postgres / Timescale** | Bars, corporate actions, symbol master, SEC facts, API state (alphas, jobs, universes), `live_*` tables. |

## How the parts connect

```mermaid
flowchart LR
    subgraph loaders [Loaders: CLI jobs]
        SEC[SEC company_tickers / submissions / companyfacts]
        ALP[Alpaca REST: assets, bars, corporate actions]
    end
    subgraph db [Postgres / Timescale]
        REF[symbols, sec_companies, sic_codes]
        BARS[alpaca_bars_daily + alpaca_corporate_actions]
        FACTS[sec_facts]
        APIDB[api_* tables]
        LIVE[live_* tables]
    end
    subgraph lib [shunya library]
        FTS[FinTs panel]
        FS[FinStrat]
        BT[FinBT]
        RUN[live runner]
    end
    SEC --> REF
    SEC --> FACTS
    ALP --> REF
    ALP --> BARS
    BARS --> FTS
    FACTS --> FTS
    REF --> FTS
    FTS --> FS
    FS --> BT
    FS --> RUN
    RUN -->|OPG orders| ALP
    API[FastAPI + worker] --> APIDB
    API --> BT
    UI[React UI] --> API
    RUN --> LIVE
```

- **Research and backtests** read the database through `TimescaleAlpacaProvider` (bars, adjusted at read time) and `SecCompanyfactsFundamentalProvider` (`fun.*`). See [Data model](data-model.md).
- **The API** stores alphas and backtest jobs in Postgres. A worker task inside the API process claims queued jobs and runs them through `FinBT`. See [Strategy and backtest](strategy-and-backtest.md).
- **The live runner** is a cron job (`shunya-live tick`). It computes each deployed alpha's `FinStrat.weights()` on the signal date and sends market-on-open orders to Alpaca. See [Daily live trading](live-trading.md).

## Daily timeframe only

Algorithms run on daily bars. There is no streaming, intraday bar spec or order slicing. Alpaca is used over REST only. A signal on session T's full daily bar fills at session T+1's opening auction, both in `FinBT` and live. Close-mode execution (market-on-close on a pre-close bar) is on the [roadmap](../roadmap.md).

## Layering

The backtest path sits behind a small port (`BacktestEngine` → `FinBTBacktestEngine`). API routers map domain errors to HTTP codes. See [ADR 001: layering](../reference/adr-001-architecture-layers.md) and [Ports and adapters](../reference/python/ports-adapters.md).

## Diagrams

UML and component views of the same layers: [Architecture diagrams](architecture-diagrams.md) (SVG on the site; editable [`diagram.drawio`](https://github.com/Kaushikdey647/shunya/blob/main/docs/diagram.drawio)).

## Where to read next

- [Architecture diagrams](architecture-diagrams.md): curated class and component diagrams.
- [Data model](data-model.md): what is stored and how it becomes a panel.
- [Panels and operators](panels-and-operators.md): `FinTs`, `AlphaContext`, `ts.*` / `cs.*`.
- [Alpha design](alpha-design.md) and [Alpha evaluation](alpha-evaluation.md).
- [Quickstart](../get-started/quickstart.md) to run it.
