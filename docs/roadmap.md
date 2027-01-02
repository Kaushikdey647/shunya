# Roadmap

Planned work is tracked as [GitHub issues under milestones](https://github.com/Kaushikdey647/shunya/milestones). The docs on this site describe only what is implemented; this page lists what is not yet.

| Milestone | What it adds |
|-----------|--------------|
| **M4 Deploy & paper verification** | Open: a run on Railway and a multi-week paper soak ([#14](https://github.com/Kaushikdey647/shunya/issues/14), [#15](https://github.com/Kaushikdey647/shunya/issues/15)). The scheduler, Compose services and runbook exist. |

## Done recently

| Milestone | What shipped |
|-----------|--------------|
| **M3 Open/close execution modes** | Each alpha declares `execution_mode`; backtests and live trading use the matching bars and auction. |
| **M5 Scenario backtesting** | Event-window suites with point-in-time liquidity tiers and a feasibility check. |
| **M6 ORM & migrations** | SQLAlchemy models and Alembic. |
| **M1 Alpaca data layer** | `AlphaContext` / JAX tensors expose Alpaca-native `vwap` and `trade_count` (and honest SIP volume as `ctx.volume`) ([#6](https://github.com/Kaushikdey647/shunya/issues/6)). |

## Out of scope

- Brokers or data vendors other than Alpaca.
- Intraday or realtime trading: no WebSocket streaming, OMS/EMS child-order slicing or trade desk. Algorithms run on a daily timeframe at minimum.
