#!/bin/sh
# One-shot Compose service: migrate, then optionally sync reference + Alpaca daily bar ingest.
# See docker-compose.yml service "bootstrap".
set -e
cd /app

if [ "${SHUNYA_COMPOSE_AUTO_BOOTSTRAP:-1}" = "0" ]; then
  echo "SHUNYA_COMPOSE_AUTO_BOOTSTRAP=0: running migrations only (no ingest)."
  uv run shunya-timescale migrate
  exit 0
fi

echo "Running Alembic migrations (shunya-timescale migrate)…"
uv run shunya-timescale migrate

echo "Checking whether Timescale data is already populated…"
set +e
uv run python docker/compose_bootstrap_probe.py
probe_rc=$?
set -e

if [ "$probe_rc" -eq 0 ]; then
  echo "Daily bars already present; nothing to ingest."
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

# Alpaca daily bars (requires APCA_* keys in env). Baseline = current S&P 500 members; set
# SHUNYA_COMPOSE_BOOTSTRAP_INDEX to SP100 / NASDAQ100 / DOWJONES / SP600, or "all" for every tradable symbol (slow).
INDEX="${SHUNYA_COMPOSE_BOOTSTRAP_INDEX:-SP500}"
START_DATE="${SHUNYA_COMPOSE_BOOTSTRAP_START:-2016-01-01}"
END_DATE="${SHUNYA_COMPOSE_BOOTSTRAP_END:-$(date -u +%Y-%m-%d)}"
if [ "$INDEX" = "all" ]; then
  UNIVERSE_ARGS="--scope tradable"
else
  UNIVERSE_ARGS="--index $INDEX"
fi
echo "Running Alpaca ingest-bars ${UNIVERSE_ARGS} (${START_DATE} → ${END_DATE})…"
# shellcheck disable=SC2086
uv run shunya-timescale ingest-bars \
  $UNIVERSE_ARGS \
  --start "$START_DATE" \
  --end "$END_DATE" \
  --feed sip

echo "Compose bootstrap ingest finished successfully."
