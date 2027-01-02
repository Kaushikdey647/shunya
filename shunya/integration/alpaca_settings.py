"""Central Alpaca-py client construction from environment variables."""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from requests.adapters import HTTPAdapter
from requests.exceptions import ConnectionError as RequestsConnectionError, Timeout

from shunya.integration.tls_env import (
    disable_insecure_request_warnings_once,
    tls_certificate_verification_enabled,
)

_log = logging.getLogger(__name__)

# Log once per process when Alpaca clients skip TLS verification (SHUNYA_TLS_VERIFY off).
_alpaca_insecure_tls_logged = False


def _warn_alpaca_insecure_tls_once() -> None:
    global _alpaca_insecure_tls_logged
    if _alpaca_insecure_tls_logged:
        return
    _log.warning(
        "Alpaca REST TLS certificate verification is disabled (SHUNYA_TLS_VERIFY). "
        "API secrets are vulnerable to MITM; use only in controlled dev environments."
    )
    _alpaca_insecure_tls_logged = True

if TYPE_CHECKING:
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.historical.corporate_actions import CorporateActionsClient
    from alpaca.data.historical.news import NewsClient
    from alpaca.data.historical.screener import ScreenerClient
    from alpaca.trading.client import TradingClient


def _env_first(*names: str) -> str | None:
    for n in names:
        v = os.environ.get(n)
        if v is not None and str(v).strip() != "":
            return str(v).strip()
    return None


def _parse_bool(raw: str | None, *, default: bool) -> bool:
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True, slots=True)
class AlpacaRuntimeSettings:
    """
    Credentials and paper/live mode for Alpaca-py clients.

    Keys are read from ``APCA_API_KEY_ID`` / ``APCA_API_SECRET_KEY`` first, then optional
    ``SHUNYA_ALPACA_API_KEY_ID`` / ``SHUNYA_ALPACA_API_SECRET_KEY`` overrides.

    Paper mode defaults to ``True`` (``SHUNYA_ALPACA_PAPER`` unset or truthy).
    """

    api_key_id: str
    secret_key: str
    paper: bool = True

    @staticmethod
    def from_env(*, default_paper: bool = True) -> AlpacaRuntimeSettings:
        """Load settings from environment; raises ``ValueError`` if keys are missing."""
        key = _env_first("APCA_API_KEY_ID", "SHUNYA_ALPACA_API_KEY_ID")
        sec = _env_first("APCA_API_SECRET_KEY", "SHUNYA_ALPACA_API_SECRET_KEY")
        if not key or not sec:
            raise ValueError(
                "Alpaca API keys are required: set APCA_API_KEY_ID and APCA_API_SECRET_KEY "
                "(or SHUNYA_ALPACA_API_KEY_ID / SHUNYA_ALPACA_API_SECRET_KEY)."
            )
        paper = _parse_bool(os.environ.get("SHUNYA_ALPACA_PAPER"), default=default_paper)
        return AlpacaRuntimeSettings(api_key_id=key, secret_key=sec, paper=paper)


def load_alpaca_settings_from_env(*, default_paper: bool = True) -> AlpacaRuntimeSettings:
    """Same as :meth:`AlpacaRuntimeSettings.from_env`."""
    return AlpacaRuntimeSettings.from_env(default_paper=default_paper)


def try_load_alpaca_settings_from_env(*, default_paper: bool = True) -> AlpacaRuntimeSettings | None:
    """Return settings when keys exist; otherwise ``None`` (for optional Alpaca in API startup)."""
    try:
        return AlpacaRuntimeSettings.from_env(default_paper=default_paper)
    except ValueError:
        return None


def _relax_alpaca_rest_tls_verify(client: object) -> None:
    """
    When ``SHUNYA_TLS_VERIFY`` disables verification, patch Alpaca-py's private ``requests.Session``.

    Relies on ``RESTClient._session`` (alpaca-py). Prefer fixing CA trust over using this path.
    """
    if tls_certificate_verification_enabled():
        return
    _warn_alpaca_insecure_tls_once()
    disable_insecure_request_warnings_once()
    session = getattr(client, "_session", None)
    if session is not None:
        session.verify = False


def build_trading_client(settings: AlpacaRuntimeSettings) -> TradingClient:
    """Construct an Alpaca :class:`TradingClient` with optional TLS relax for dev."""
    from alpaca.trading.client import TradingClient

    client = TradingClient(settings.api_key_id, settings.secret_key, paper=settings.paper)
    _relax_alpaca_rest_tls_verify(client)
    return client


def build_stock_historical_data_client(
    settings: AlpacaRuntimeSettings, *, raw_data: bool = False, retry_wait_seconds: int | None = None
) -> StockHistoricalDataClient:
    """Construct an Alpaca stock historical data client with the same TLS policy.

    Never uses the ``sandbox`` data host: paper keys are served by the regular data endpoint, and the
    sandbox host answers them with an nginx 401. ``raw_data`` returns plain dicts instead of models;
    ``retry_wait_seconds`` is the pause between retries of a rate-limited (429) request.
    """
    from alpaca.data.historical import StockHistoricalDataClient

    client = StockHistoricalDataClient(
        api_key=settings.api_key_id,
        secret_key=settings.secret_key,
        raw_data=raw_data,
    )
    _set_rate_limit_retry(client, retry_wait_seconds)
    _relax_alpaca_rest_tls_verify(client)
    return client


class _PacedAdapter(HTTPAdapter):
    """Spaces requests of all bulk clients in this process below Alpaca's 200 a minute and retries dropped connections.

    Going over costs a 15 s wait per rejected call. ~10 calls a minute stay free for other clients of the account.
    """

    _interval = 60.0 / 190
    _drop_waits = (1.0, 5.0, 15.0, 30.0)
    _lock = threading.Lock()
    _next = 0.0

    def send(self, *args: Any, **kwargs: Any) -> Any:
        """Send in this request's slot. Bulk clients only read, so a lost connection is safe to repeat."""
        for wait in self._drop_waits:
            try:
                return self._send_paced(*args, **kwargs)
            except (RequestsConnectionError, Timeout) as exc:
                _log.warning("Alpaca connection lost, retrying in %.0f s: %s", wait, type(exc).__name__)
                time.sleep(wait)
        return self._send_paced(*args, **kwargs)

    def _send_paced(self, *args: Any, **kwargs: Any) -> Any:
        with _PacedAdapter._lock:
            slot = max(time.monotonic(), _PacedAdapter._next)
            _PacedAdapter._next = slot + self._interval
        time.sleep(max(0.0, slot - time.monotonic()))
        return super().send(*args, **kwargs)


def _set_rate_limit_retry(client: Any, wait_seconds: int | None) -> None:
    """Pace a bulk client; retry 429 responses five times, ``wait_seconds`` apart (it takes no retry arguments)."""
    if wait_seconds is not None:
        client._retry, client._retry_wait = 5, wait_seconds
        client._session.mount("https://", _PacedAdapter())


def build_corporate_actions_client(
    settings: AlpacaRuntimeSettings, *, retry_wait_seconds: int | None = None
) -> CorporateActionsClient:
    """Construct an Alpaca corporate-actions client with the same TLS policy and rate-limit retry."""
    from alpaca.data.historical.corporate_actions import CorporateActionsClient

    client = CorporateActionsClient(api_key=settings.api_key_id, secret_key=settings.secret_key)
    _set_rate_limit_retry(client, retry_wait_seconds)
    _relax_alpaca_rest_tls_verify(client)
    return client


def build_news_client(settings: AlpacaRuntimeSettings) -> NewsClient:
    """Construct an Alpaca news client with the same TLS policy."""
    from alpaca.data.historical.news import NewsClient

    client = NewsClient(api_key=settings.api_key_id, secret_key=settings.secret_key)
    _relax_alpaca_rest_tls_verify(client)
    return client


def build_screener_client(settings: AlpacaRuntimeSettings) -> ScreenerClient:
    """Construct an Alpaca screener client (movers / most actives)."""
    from alpaca.data.historical.screener import ScreenerClient

    client = ScreenerClient(api_key=settings.api_key_id, secret_key=settings.secret_key)
    _relax_alpaca_rest_tls_verify(client)
    return client
