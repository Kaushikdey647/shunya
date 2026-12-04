# `scripts/` — local bootstrap

Run commands from the **repository root** unless noted.

| Script | Purpose |
|--------|---------|
| **`local-dev-all.sh`** | Docker TimescaleDB, `uv sync`, migrate, API :8000, Vite UI. Options: **`--seed-alphas`**, **`--help`**. |
| **`bootstrap_example_alphas.py`** | Insert bundled example alphas into `api_alphas` (Studio / `GET /alphas`). |
| **`bootstrap_example_alphas.py`** | Seed example alphas into the API DB. |

**Suggested order:** database up → `uv run shunya-timescale migrate` → `sync-reference` → `ingest-bars --scope tradable` (Alpaca) → `bootstrap_example_alphas.py` → start API + UI. Compose bootstrap does this automatically.

Full narrative, flags, and links: **[Bootstrap scripts (API + UI + database)](https://kaushikdey647.github.io/shunya/how-to/bootstrap-scripts/)** (`docs/how-to/bootstrap-scripts.md` in the repo).
