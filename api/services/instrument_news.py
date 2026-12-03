"""Ticker-scoped news via Alpaca News API."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from alpaca.data.requests import NewsRequest

from api.schemas.models import InstrumentTickerNewsItem, InstrumentTickerNewsResponse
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


def _item_from_news(article: Any) -> InstrumentTickerNewsItem | None:
    title = getattr(article, "headline", None)
    if not isinstance(title, str) or not title.strip():
        return None
    link = getattr(article, "url", None)
    publisher = getattr(article, "source", None)
    summary = getattr(article, "summary", None)
    story_id = getattr(article, "id", None)
    thumb = None
    images = getattr(article, "images", None) or []
    if images:
        first = images[0]
        thumb = getattr(first, "url", None) if not isinstance(first, dict) else first.get("url")
    return InstrumentTickerNewsItem(
        title=title.strip(),
        link=link if isinstance(link, str) else None,
        publisher=publisher if isinstance(publisher, str) else None,
        published_at=_iso_from_dt(getattr(article, "created_at", None)),
        story_id=str(story_id) if story_id is not None else None,
        summary=summary if isinstance(summary, str) else None,
        thumbnail_url=thumb if isinstance(thumb, str) else None,
    )


def fetch_ticker_news(
    symbol: str,
    limit: int,
    *,
    client: Any | None = None,
) -> InstrumentTickerNewsResponse:
    """Fetch Alpaca news articles mentioning ``symbol``."""
    cap = max(1, min(limit, 100))
    news_client = client
    if news_client is None:
        settings = try_load_alpaca_settings_from_env()
        if settings is None:
            raise MarketProviderError("news provider unavailable")
        news_client = build_news_client(settings)
    try:
        result = news_client.get_news(
            NewsRequest(symbols=symbol.upper(), limit=cap, include_content=False)
        )
    except Exception as exc:  # noqa: BLE001
        _log.warning("alpaca ticker news failed for %s: %s", symbol, exc)
        raise MarketProviderError("news provider unavailable") from exc

    raw_list: list[Any] = []
    data = getattr(result, "data", None)
    if isinstance(data, dict) and "news" in data:
        raw_list = list(data.get("news") or [])

    out: list[InstrumentTickerNewsItem] = []
    for article in raw_list:
        row = _item_from_news(article)
        if row:
            out.append(row)
        if len(out) >= cap:
            break
    return InstrumentTickerNewsResponse(symbol=symbol.upper(), news=out)
