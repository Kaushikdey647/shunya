# shunya

![Shunya](docs/banner.png)

[![PyPI](https://img.shields.io/pypi/v/shunya-py.svg)](https://pypi.org/project/shunya-py/)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-526F9A?logo=githubpages&logoColor=white)](https://kaushikdey647.github.io/shunya/)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![Package Manager](https://img.shields.io/badge/package_manager-uv-6f42c1.svg)](https://docs.astral.sh/uv/)

**Shunya** is a Python stack for systematic US equity research and daily trading on **Alpaca**.

- **Data:** Alpaca SIP daily bars in TimescaleDB (stored raw, adjusted for corporate actions at read time), a symbol master from SEC + Alpaca assets, and point-in-time fundamentals (`fun.*`) from SEC XBRL.
- **Research:** `FinTs` panels, JAX alphas on `AlphaContext`, **FinStrat** targets and **FinBT** backtests against a cap-weighted universe benchmark.
- **Algorithms are files:** every `.py` file in `algorithms/` is an algorithm with its settings inside ([guide](docs/how-to/write-algorithms.md)).
- **Machine learning without code:** the Models page trains networks against different loss functions and compares them on unseen years ([guide](docs/how-to/train-models.md)).
- **Trading:** a daily scheduler (`shunya-live run`, or `shunya-live tick` from cron) that sends market-on-open and market-on-close orders for deployed algorithms. No intraday or streaming trading.
- **Apps:** a FastAPI service (`api/`) and a React web app (`ui/`).

📖 **Documentation:** [kaushikdey647.github.io/shunya](https://kaushikdey647.github.io/shunya/) — start with the [Quickstart](https://kaushikdey647.github.io/shunya/get-started/quickstart/).

## Quickstart

Library only:

```bash
pip install "shunya-py[timescale]"
```

Full stack in Docker (TimescaleDB, API, UI):

```bash
git clone https://github.com/Kaushikdey647/shunya.git && cd shunya
cp .env.example .env        # add APCA_API_KEY_ID / APCA_API_SECRET_KEY and SHUNYA_SEC_USER_AGENT
docker compose up --build   # UI on http://localhost:8080, API on http://127.0.0.1:8000/docs
```

Tests:

```bash
uv sync --extra dev
uv run pytest -q --ignore=tests/test_timescale_integration.py
```

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Work is tracked as [issues under milestones](https://github.com/Kaushikdey647/shunya/milestones); the [roadmap](https://kaushikdey647.github.io/shunya/roadmap/) summarises what is planned.

## License

MIT — see [`LICENSE`](LICENSE).
