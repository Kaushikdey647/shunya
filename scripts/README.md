# `scripts/` — local bootstrap

Run commands from the **repository root** unless noted.

| Script | Purpose |
|--------|---------|
| **`local-dev-all.sh`** | Docker TimescaleDB, `uv sync`, migrate, API :8000, Vite UI. Options: **`--seed-alphas`**, **`--help`**. |
| **`bootstrap_example_alphas.py`** | Insert bundled example alphas into `api_alphas` (Studio / `GET /alphas`). |
| **`docstring_coverage.py`** | Check docstrings on public `shunya` / `api` symbols (run by `tests/test_docstring_coverage.py`). |

**Suggested order:** database up → `uv run shunya-timescale migrate` → `sync-reference` → `ingest-bars --scope tradable` (Alpaca) → `bootstrap_example_alphas.py` → start API + UI. Compose bootstrap does this automatically.

Full steps and flags: **[Load market and reference data](https://kaushikdey647.github.io/shunya/how-to/load-market-data/)** and **[Local development](https://kaushikdey647.github.io/shunya/how-to/local-dev/)**.
