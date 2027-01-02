"""Environment-backed ``SHUNYA_API_*`` settings loaded from repo ``.env``."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import field_validator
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

    admin_token: str | None = None
    """Shared secret for ``X-Shunya-Admin-Token`` (settings PATCH + live bridge)."""

    algorithms_dir: Path = Path("algorithms")
    """Folder with the algorithm files; a relative path starts at the repo root."""

    ollama_host: str | None = None
    """Base URL for Ollama (e.g. ``http://127.0.0.1:11434``). When unset, alpha assist returns no markers."""

    ollama_model: str = "llama3.2"
    """Model id for ``/api/chat``."""

    ollama_timeout_seconds: float = 120.0
    """HTTP timeout for Ollama assist requests."""

    worker_poll_interval_seconds: float = 1.0
    """How often the background worker polls for queued backtest jobs."""

    backtest_timeout_seconds: float = 900.0
    """Kill a backtest that runs longer than this and mark its job failed."""

    training_timeout_seconds: float = 3600.0
    """The same limit for training a model of the Models page, which takes longer."""

    max_target_history_points: int = 500
    """Cap serialized target_history rows per job result."""

    max_group_exposure_history_points: int = 500
    """Cap serialized group_exposure_history rows per job result."""

    max_exposure_history_points: int = 500
    """Cap serialized exposure_history rows per job result."""

    max_trade_events: int = 2000
    """Cap serialized trade_events per job result."""

    @field_validator("algorithms_dir")
    @classmethod
    def _from_repo_root(cls, v: Path) -> Path:
        return _REPO_ROOT / v


@lru_cache
def get_settings() -> Settings:
    """Return a cached ``Settings`` instance."""
    return Settings()
