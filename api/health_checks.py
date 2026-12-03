"""Aggregate component health probes for ``GET /health``."""
from __future__ import annotations

import logging
import time
from typing import Literal

import psycopg

from alpaca.common.exceptions import APIError

from api.schemas.models import HealthComponentModel, HealthResponseModel
from api.settings import get_settings
from shunya.integration.alpaca_settings import build_trading_client, try_load_alpaca_settings_from_env

_log = logging.getLogger(__name__)


def _elapsed_ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 2)


def check_backend() -> HealthComponentModel:
    """Return ``error`` when ``get_settings()`` raises."""
    t0 = time.perf_counter()
    try:
        get_settings()
        return HealthComponentModel(status="ok", latency_ms=_elapsed_ms(t0))
    except Exception as exc:  # noqa: BLE001
        _log.warning("backend health check failed: %s", exc)
        return HealthComponentModel(status="error", latency_ms=_elapsed_ms(t0))


def check_database() -> HealthComponentModel:
    """Run ``SELECT 1`` against the API Postgres URL."""
    t0 = time.perf_counter()
    try:
        from api.db import resolve_database_url

        with psycopg.connect(resolve_database_url()) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        return HealthComponentModel(status="ok", latency_ms=_elapsed_ms(t0))
    except Exception as exc:  # noqa: BLE001
        _log.warning("database health check failed: %s", exc)
        return HealthComponentModel(status="error", latency_ms=_elapsed_ms(t0))


def check_alpaca() -> HealthComponentModel:
    """Trading API reachability when ``SHUNYA_API_ALPACA_ENABLED``; otherwise ``skipped``."""
    t0 = time.perf_counter()
    if not get_settings().alpaca_enabled:
        return HealthComponentModel(status="skipped", latency_ms=_elapsed_ms(t0))
    settings = try_load_alpaca_settings_from_env()
    if settings is None:
        _log.warning("alpaca health check: keys missing while Alpaca is enabled")
        return HealthComponentModel(status="error", latency_ms=_elapsed_ms(t0))
    try:
        client = build_trading_client(settings)
        client.get_account()
        return HealthComponentModel(status="ok", latency_ms=_elapsed_ms(t0))
    except APIError as exc:
        _log.warning("alpaca health check failed (API): %s", exc)
        return HealthComponentModel(status="error", latency_ms=_elapsed_ms(t0))
    except Exception as exc:  # noqa: BLE001
        _log.warning("alpaca health check failed: %s", exc)
        return HealthComponentModel(status="error", latency_ms=_elapsed_ms(t0))


def collect_health() -> HealthResponseModel:
    """Mark overall status ``error`` when backend or database fails, else ``degraded`` on Alpaca errors."""
    backend = check_backend()
    database = check_database()
    alpaca = check_alpaca()

    if backend.status == "error" or database.status == "error":
        overall: Literal["ok", "degraded", "error"] = "error"
    elif alpaca.status == "error":
        overall = "degraded"
    else:
        overall = "ok"

    return HealthResponseModel(
        status=overall,
        backend=backend,
        database=database,
        alpaca=alpaca,
    )
