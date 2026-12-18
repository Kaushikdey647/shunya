# Architecture diagrams

Curated UML / component views of the stack. SVGs below are generated from YAML models under `docs/diagrams/model/` and committed for the site. The editable multi-page source is [`docs/diagram.drawio`](https://github.com/Kaushikdey647/shunya/blob/main/docs/diagram.drawio) (open in [diagrams.net](https://app.diagrams.net/)).

Regenerate after model edits:

```bash
uv run python scripts/diagrams/generate.py --check
uv run python scripts/diagrams/generate.py
```

## Alpha and backtest

`AlphaContext` operators → `FinStrat` / `SignalPanel` → `FinBT` / `ConstraintsConfig`.

![Alpha and backtest](../diagrams/alpha-and-backtest.svg)

## Data layer

`finTs`, market and fundamentals providers, tensor bundle and panel QA.

![Data layer](../diagrams/data-layer.svg)

## Live trading

Broker protocol, live store, and the daily OPG `tick` runner.

![Live trading](../diagrams/live-trading.svg)

## API and workers

FastAPI app, repositories/services, backtest and ingest workers, `BacktestEngine` port.

![API and workers](../diagrams/api-and-workers.svg)
