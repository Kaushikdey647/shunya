"""Market-wide headlines via Alpaca News API."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from alpaca.data.requests import NewsRequest

from api.schemas.models import MarketHeadlineItem
from api.services.market_exceptions import MarketProviderError
from shunya.integration.alpaca_settings import build_news_client, try_load_alpaca_settings_from_env

_log = logging.getLogger(__name__)


def _iso_from_dt(value: Any) -> str | None:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _headline_from_news(item: Any) -> MarketHeadlineItem | None:
    title = getattr(item, "headline", None) or getattr(item, "title", None)
    if not isinstance(title, str) or not title.strip():
        return None
    link = getattr(item, "url", None) or getattr(item, "link", None)
    pub = getattr(item, "source", None) or getattr(item, "publisher", None)
    published_at = _iso_from_dt(getattr(item, "created_at", None) or getattr(item, "published_at", None))
    return MarketHeadlineItem(
        title=title.strip(),
        link=link if isinstance(link, str) else None,
        publisher=pub if isinstance(pub, str) else None,
        published_at=published_at,
    )


def fetch_market_headlines(limit: int, *, client: Any | None = None) -> list[MarketHeadlineItem]:
    """Fetch recent market headlines from Alpaca News (no symbol filter)."""
    cap = max(1, min(limit, 100))
    news_client = client
    if news_client is None:
        settings = try_load_alpaca_settings_from_env()
        if settings is None:
            raise MarketProviderError("news provider unavailable")
        news_client = build_news_client(settings)
    try:
        result = news_client.get_news(NewsRequest(limit=cap, include_content=False))
    except Exception as exc:  # noqa: BLE001
        _log.warning("alpaca news headlines failed: %s", exc)
        raise MarketProviderError("news provider unavailable") from exc

    raw_list: list[Any] = []
    data = getattr(result, "data", None)
    if isinstance(data, dict) and "news" in data:
        raw_list = list(data.get("news") or [])
    elif isinstance(result, list):
        raw_list = result

    out: list[MarketHeadlineItem] = []
    for item in raw_list:
        row = _headline_from_news(item)
        if row:
            out.append(row)
        if len(out) >= cap:
            break
    return out
