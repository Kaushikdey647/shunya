# Shunya

![Shunya banner](banner.png)

**Shunya** is a Python stack for **systematic US equity research and daily trading on Alpaca**:

- **Data:** Alpaca SIP daily bars stored raw in TimescaleDB and adjusted for corporate actions at read time; a symbol master from SEC + Alpaca assets; point-in-time fundamentals (`fun.*`) from SEC XBRL companyfacts.
- **Research:** multi-ticker panels (`FinTs`), JAX alphas written against `AlphaContext`, **FinStrat** (signal → target weights) and **FinBT** (jitted JAX backtests) with a cap-weighted universe benchmark.
- **Trading:** a daily cron runner (`shunya-live tick`) that turns deployed alphas into market-on-open orders. No intraday or streaming trading.
- **Apps:** a FastAPI service (`api/`) and a React web app (`ui/`) for running algorithm files, backtests, universes, data coverage and the live runner.

**PyPI:** [`shunya-py`](https://pypi.org/project/shunya-py/) · **Repository:** [github.com/Kaushikdey647/shunya](https://github.com/Kaushikdey647/shunya)

## Where to go

| I want to… | Page |
|------------|------|
| Install the library or the full stack | [Install](get-started/install.md) |
| Get something running in minutes | [Quickstart](get-started/quickstart.md) |
| Understand how the pieces fit | [Architecture](concepts/index.md), [Architecture diagrams](concepts/architecture-diagrams.md) |
| Understand bars, adjustments, the symbol master, SEC data | [Data model](concepts/data-model.md) |
| Write and evaluate alphas | [Alpha design](concepts/alpha-design.md), [Alpha evaluation](concepts/alpha-evaluation.md) |
| Load bars, reference data and fundamentals | [Load market and reference data](how-to/load-market-data.md) |
| Run a backtest | [Backtest from the web UI](how-to/backtest-from-ui.md), [Strategy and backtest](concepts/strategy-and-backtest.md) |
| Trade daily on Alpaca | [Daily live trading](concepts/live-trading.md), [Deploy the daily live runner](how-to/deploy-live-runner.md) |
| Look up a CLI flag, env var, table or endpoint | [Reference](reference/index.md) |
| See what is planned | [Roadmap](roadmap.md) |

## Contributing

Architecture and coding guidelines: [`CONTRIBUTING.md`](https://github.com/Kaushikdey647/shunya/blob/main/CONTRIBUTING.md). Work is tracked as [GitHub issues under milestones](https://github.com/Kaushikdey647/shunya/milestones).
