"""Environment-backed ``SHUNYA_API_*`` settings loaded from repo ``.env``."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


_REPO_ROOT = Path(__file__).resolve().parents[1]
_DOTENV_PATH = _REPO_ROOT / ".env"
# Load before Settings() so DATABASE_URL / APCA_* / SHUNYA_CORS_* etc. are visible to os.environ readers.
load_dotenv(_DOTENV_PATH, override=False)

__all__ = ["Settings", "get_settings"]


class Settings(BaseSettings):
    """Pydantic settings for Alpaca, database URL, worker tuning, and Ollama assist."""
    model_config = SettingsConfigDict(
        env_prefix="SHUNYA_API_",
        extra="ignore",
        env_file=str(_DOTENV_PATH) if _DOTENV_PATH.is_file() else None,
        env_file_encoding="utf-8",
    )

    alpaca_enabled: bool = False
    """When true, the API process builds shared Alpaca clients at startup (requires APCA_* keys)."""

    trade_desk_token: str | None = None
    """Shared secret for ``X-Shunya-Trade-Desk-Token`` (settings PATCH + live bridge)."""

    database_url: str | None = None
    """If unset, falls back to DATABASE_URL / SHUNYA_DATABASE_URL via dbutil."""

    ollama_host: str | None = None
    """Base URL for Ollama (e.g. ``http://127.0.0.1:11434``). When unset, alpha assist returns no markers."""

    ollama_model: str = "llama3.2"
    """Model id for ``/api/chat``."""

    ollama_timeout_seconds: float = 120.0
    """HTTP timeout for Ollama assist requests."""

    worker_poll_interval_seconds: float = 1.0
    """How often the background worker polls for queued backtest jobs."""

    max_target_history_points: int = 500
    """Cap serialized target_history rows per job result."""

    max_group_exposure_history_points: int = 500
    """Cap serialized group_exposure_history rows per job result."""

    max_exposure_history_points: int = 500
    """Cap serialized exposure_history rows per job result."""

    max_trade_events: int = 2000
    """Cap serialized trade_events per job result."""

    index_ohlcv_backfill_batch_size: int = 40
    """Tickers per Alpaca download when backfilling OHLCV for failed index backtests."""

    market_data_cache_ttl_days: int = 30
    """Ignore Timescale OHLCV manifest and instrument JSON cache older than this many days."""


@lru_cache
def get_settings() -> Settings:
    """Return a cached ``Settings`` instance."""
    return Settings()
