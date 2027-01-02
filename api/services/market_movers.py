"""Alpaca screener: gainers / losers / most active."""

from __future__ import annotations

import logging
from typing import Any, Literal

from alpaca.data.enums import MostActivesBy
from alpaca.data.requests import MarketMoversRequest, MostActivesRequest

from api.schemas import MarketMoverRow
from api.services.market_exceptions import MarketProviderError
from shunya.integration.alpaca_settings import (
    build_screener_client,
    try_load_alpaca_settings_from_env,
)

_log = logging.getLogger(__name__)


def fetch_movers(  # noqa: C901
    kind: Literal["gainers", "losers", "active"],
    limit: int,
    *,
    client: Any | None = None,
) -> list[MarketMoverRow]:
    """Fetch movers from Alpaca screener and normalize to ``MarketMoverRow``."""
    if kind not in ("gainers", "losers", "active"):
        raise ValueError("invalid movers kind")
    # Alpaca movers/actives APIs cap around 50.
    cap = max(1, min(limit, 50))
    screener = client
    if screener is None:
        settings = try_load_alpaca_settings_from_env()
        if settings is None:
            raise MarketProviderError("screener unavailable")
        screener = build_screener_client(settings)
    try:
        if kind == "active":
            result = screener.get_most_actives(
                MostActivesRequest(top=cap, by=MostActivesBy.VOLUME)
            )
            stocks = getattr(result, "most_actives", None) or []
            rows: list[MarketMoverRow] = []
            for item in stocks:
                sym = str(getattr(item, "symbol", "") or "").strip().upper()
                if not sym:
                    continue
                vol = getattr(item, "volume", None)
                rows.append(
                    MarketMoverRow(
                        ticker=sym,
                        price=None,
                        pct_change=None,
                        volume=float(vol) if vol is not None else None,
                    )
                )
                if len(rows) >= cap:
                    break
            return rows

        result = screener.get_market_movers(MarketMoversRequest(top=cap))
        side = getattr(result, "gainers" if kind == "gainers" else "losers", None) or []
        rows = []
        for item in side:
            sym = str(getattr(item, "symbol", "") or "").strip().upper()
            if not sym:
                continue
            price = getattr(item, "price", None)
            pct = getattr(item, "percent_change", None)
            rows.append(
                MarketMoverRow(
                    ticker=sym,
                    price=float(price) if price is not None else None,
                    pct_change=float(pct) if pct is not None else None,
                    volume=None,
                )
            )
            if len(rows) >= cap:
                break
        return rows
    except MarketProviderError:
        raise
    except Exception as exc:  # noqa: BLE001
        _log.warning("alpaca screener failed kind=%s: %s", kind, exc)
        raise MarketProviderError("screener unavailable") from exc
