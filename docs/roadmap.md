# Roadmap

Planned work is tracked as [GitHub issues under milestones](https://github.com/Kaushikdey647/shunya/milestones). The docs on this site describe only what is implemented; this page lists what is not yet.

| Milestone | What it adds |
|-----------|--------------|
| **M1 Alpaca data layer** | `AlphaContext` / JAX tensors for Alpaca-native fields (`vwap`, `trade_count`, honest volume) ([#6](https://github.com/Kaushikdey647/shunya/issues/6)). |
| **M3 Open/close execution modes** | Each alpha declares `execution: open \| close`. `open` trades market-on-open at session T+1 from session T's full bar; `close` trades market-on-close at session T from a pre-close bar. Backtests use the dataset that matches the mode ([#10](https://github.com/Kaushikdey647/shunya/issues/10)–[#13](https://github.com/Kaushikdey647/shunya/issues/13)). Today only the `open` (OPG) path exists. |
| **M4 Deploy & paper verification** | Railway cron services for `shunya-live tick` and the daily ingest, with a runbook ([#14](https://github.com/Kaushikdey647/shunya/issues/14)); a user-run paper-trading checklist ([#15](https://github.com/Kaushikdey647/shunya/issues/15)). |
| **M5 Scenario backtesting** | Suites of ±5-month event windows (2016 onward) with point-in-time liquidity tiers (top 100/200/500/1000); one result per scenario, with feasibility checked first ([#18](https://github.com/Kaushikdey647/shunya/issues/18)). |
| **M6 ORM & migrations** | SQLAlchemy models and an Alembic baseline replace the hand-run SQL migrations; all database access moves to SQLAlchemy ([#20](https://github.com/Kaushikdey647/shunya/issues/20)–[#24](https://github.com/Kaushikdey647/shunya/issues/24)). |

## Out of scope

- Brokers or data vendors other than Alpaca.
- Intraday or realtime trading: no WebSocket streaming, OMS/EMS child-order slicing or trade desk. Algorithms run on a daily timeframe at minimum.
