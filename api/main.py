"""FastAPI application factory and ASGI entrypoint for the Shunya HTTP API.

``create_app()`` wires routers, CORS, health routes, and a lifespan that starts the
in-process async job worker loops (backtest and download queues). The module-level ``app`` is the default ASGI app for
``uvicorn api.main:app``. See ``api/README.md`` and the published docs under **Reference**
for route semantics and environment variables.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import os
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.exception_handlers import register_exception_handlers
from api.health_checks import collect_health
from api.repositories import backtests as jobs_repo
from api.repositories import ingest_jobs as ingest_repo
from api.routers import (
    alphas,
    app_settings,
    backtests,
    data,
    downloads,
    indices,
    instruments,
    live_bridge,
    market,
    models,
    scenarios,
    universes,
)
from api.schemas import HealthResponseModel

_log = logging.getLogger(__name__)


def _parse_cors_allow_origins() -> list[str]:
    """Comma-separated browser origins for CORS (e.g. ``https://app.vercel.app``)."""
    raw = os.environ.get("SHUNYA_CORS_ORIGINS", "").strip()
    if not raw:
        return []
    return [o.strip() for o in raw.split(",") if o.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Reconcile stale jobs, then run the backtest and download worker tasks."""
    stop = asyncio.Event()
    for repo in (jobs_repo, ingest_repo):
        try:
            repo.reconcile_stale_running_jobs()
        except Exception as exc:  # noqa: BLE001
            _log.warning("reconcile stale jobs skipped: %s", exc)

    # Resolve at startup so tests can monkeypatch ``api.main.*_worker_loop``.
    _main = importlib.import_module("api.main")
    tasks = [
        asyncio.create_task(_main.backtest_worker_loop(stop)),
        asyncio.create_task(_main.ingest_worker_loop(stop)),
    ]
    yield
    stop.set()
    for task in tasks:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def create_app() -> FastAPI:
    """Assemble routers, optional CORS, exception handlers, and health routes on a FastAPI app."""
    app = FastAPI(title="Shunya HTTP API", version="0.1.0", lifespan=lifespan)

    cors_origins = _parse_cors_allow_origins()
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    app.include_router(alphas.router)
    app.include_router(app_settings.router)
    app.include_router(indices.router)
    app.include_router(universes.router)
    app.include_router(backtests.router)
    app.include_router(scenarios.router)
    app.include_router(models.router)
    app.include_router(data.router)
    app.include_router(downloads.router)
    app.include_router(market.router)
    app.include_router(instruments.router)
    app.include_router(live_bridge.router)

    register_exception_handlers(app)

    @app.get("/health", response_model=HealthResponseModel)
    def health() -> HealthResponseModel:
        return collect_health()

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        """Fast liveness probe (no DB / broker calls). Use for Railway and load balancers."""

        return {"status": "ok"}

    return app


def backtest_worker_loop(stop: asyncio.Event):
    """Default async worker; tests may replace this name on ``api.main``."""
    from api.worker import backtest_worker_loop as _default_loop

    return _default_loop(stop)


def ingest_worker_loop(stop: asyncio.Event):
    """Default download worker; tests may replace this name on ``api.main``."""
    from api.ingest_worker import ingest_worker_loop as _default_loop

    return _default_loop(stop)


app = create_app()


def run() -> None:
    """Start uvicorn on ``api.main:app`` using ``SHUNYA_API_HOST`` and ``SHUNYA_API_PORT``."""
    import uvicorn

    host = os.environ.get("SHUNYA_API_HOST", "127.0.0.1")
    port = int(os.environ.get("SHUNYA_API_PORT", "8000"))
    uvicorn.run("api.main:app", host=host, port=port, reload=False)
