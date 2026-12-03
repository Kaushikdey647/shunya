#!/bin/sh
# One-shot Compose service: migrate, then optionally sync reference + Alpaca OHLCV ingest.
# See docker-compose.yml service "bootstrap".
set -e
cd /app

if [ "${SHUNYA_COMPOSE_AUTO_BOOTSTRAP:-1}" = "0" ]; then
  echo "SHUNYA_COMPOSE_AUTO_BOOTSTRAP=0: running migrations only (no ingest)."
  uv run shunya-timescale migrate
  exit 0
fi

echo "Running SQL migrations (shunya-timescale migrate)…"
uv run shunya-timescale migrate

echo "Checking whether Timescale data is already populated…"
set +e
uv run python docker/compose_bootstrap_probe.py
probe_rc=$?
set -e

if [ "$probe_rc" -eq 0 ]; then
  echo "OHLCV already present; ensuring example alphas…"
  uv run python scripts/bootstrap_example_alphas.py
  exit 0
fi
if [ "$probe_rc" -ne 1 ]; then
  echo "compose_bootstrap_probe.py exited with $probe_rc" >&2
  exit "$probe_rc"
fi

echo "Running sync-reference (SEC + Alpaca tradability)…"
uv run shunya-timescale sync-reference

echo "Running sync-index-memberships…"
uv run shunya-timescale sync-index-memberships

echo "Running bootstrap_example_alphas.py…"
uv run python scripts/bootstrap_example_alphas.py

# Alpaca daily bars for SP100-scale universe (requires APCA_* keys in env).
START_DATE="${SHUNYA_COMPOSE_BOOTSTRAP_START:-2016-01-01}"
END_DATE="${SHUNYA_COMPOSE_BOOTSTRAP_END:-$(date -u +%Y-%m-%d)}"
echo "Running Alpaca ingest-ohlcv --symbols-from-db (${START_DATE} → ${END_DATE})…"
uv run shunya-timescale ingest-ohlcv \
  --symbols-from-db \
  --start "$START_DATE" \
  --end "$END_DATE" \
  --source alpaca_sip

echo "Compose bootstrap ingest finished successfully."
