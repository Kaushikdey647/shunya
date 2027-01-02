"""SEC sector / industry labels from ``symbol_reference`` for FinTs / live constraints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from sqlalchemy import func, select

from shunya.db.engine import connect
from shunya.db.models import symbol_reference as R


def load_classifications_for_tickers(ticker_list: Sequence[str]) -> Mapping[str, Mapping[str, str]]:
    """
    Sector is the SEC owner org, industry the SIC description (``sync-reference``).

    Maps DB lowercase columns to FinTs keys ``Sector`` and ``Industry``.
    """
    if not ticker_list:
        return {}
    stmt = select(R.c.ticker, func.coalesce(R.c.sector, ""), func.coalesce(R.c.industry, "")).where(
        R.c.ticker.in_([str(t) for t in ticker_list]), R.c.sic.is_not(None)
    )
    with connect() as conn:
        rows = conn.execute(stmt).all()
    return {
        str(t): {"Sector": str(sec) or "UnknownSector", "Industry": str(ind) or "UnknownIndustry"}
        for t, sec, ind in rows
    }
