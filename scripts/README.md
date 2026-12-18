# `scripts/` — local bootstrap

Run commands from the **repository root** unless noted.

| Script | Purpose |
|--------|---------|
| **`local-dev-all.sh`** | Docker TimescaleDB, `uv sync`, migrate, API :8000, Vite UI. Options: **`--help`**. |
| **`docstring_coverage.py`** | Check docstrings on public `shunya` / `api` symbols (run by `tests/test_docstring_coverage.py`). |
| **`diagrams/generate.py`** | From `docs/diagrams/model/*.yaml`, write `docs/diagram.drawio` and `docs/diagrams/*.svg`. Use `--check` to validate symbols only. |

**Suggested order:** database up → `uv run shunya-timescale migrate` → `sync-reference` → `ingest-bars --scope tradable` (Alpaca) → start API + UI. Compose bootstrap does this automatically.

Full steps and flags: **[Load market and reference data](https://kaushikdey647.github.io/shunya/how-to/load-market-data/)** and **[Local development](https://kaushikdey647.github.io/shunya/how-to/local-dev/)**.
