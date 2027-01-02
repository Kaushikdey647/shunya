"""Point-in-time liquidity tiers from stored daily bars."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import REAL, Connection, case, cast, func, or_, select

from shunya.db.models import AlpacaBarDaily as B, MarketSession, SecCompany, Symbol, SymbolClassification as H
from shunya.enums import Feed, LiquidityTier

# Trailing window for the median, the bars a name needs in it, and how recent its last bar must be.
RANK_DAYS = 92
MIN_BARS = 40
MAX_STALE_DAYS = 7
# Commodity pools / investment offices, plus fund-family words: tiers hold operating companies only.
_FUND_SIC = ("6221", "6726")
_FUND_NAME = (
    r"\m(ETFS?|ETNS?|FUNDS?|INDEX|SPDR|ISHARES|PROSHARES|DIREXION|IPATH|VELOCITYSHARES|VANECK|KRANESHARES"
    r"|GRAYSCALE|QQQ|2X|3X)\M"
)


def liquidity_rank(conn: Connection, as_of: date, limit: int, *, feed: Feed = Feed.SIP) -> list[str]:
    """Most traded companies by median daily dollar volume in the three months *before* ``as_of``.

    Uses only bars older than ``as_of`` and never looks at whether a symbol is still listed today, so names
    that later delisted are included. Funds are recognized by the name or SIC code valid on ``as_of``. SEC serves
    only current classifications, so changes before the first ``sync-reference`` are unknown.
    """
    dollar_volume = func.percentile_cont(0.5).within_group((B.close * B.volume).asc())
    known = (
        select(H).distinct(H.symbol_id).where(H.valid_from <= as_of).order_by(H.symbol_id, H.valid_from.desc()).subquery()
    )
    unknown = known.c.symbol_id.is_(None)
    name = case((unknown, Symbol.name), else_=known.c.name)
    sic = case((unknown, SecCompany.sic), else_=known.c.sic)
    stmt = (
        select(Symbol.ticker)
        .join(B, B.symbol_id == Symbol.id)
        .outerjoin(SecCompany, SecCompany.cik == Symbol.cik)
        .outerjoin(known, known.c.symbol_id == Symbol.id)
        .where(
            B.feed == feed,
            B.session_date >= as_of - timedelta(days=RANK_DAYS),
            B.session_date < as_of,
            or_(name.is_(None), ~name.op("~*")(_FUND_NAME)),
            or_(sic.is_(None), sic.not_in(_FUND_SIC)),
        )
        .group_by(Symbol.ticker)
        .having(func.count() >= MIN_BARS, func.max(B.session_date) >= as_of - timedelta(days=MAX_STALE_DAYS))
        .order_by(dollar_volume.desc(), Symbol.ticker)
        .limit(limit)
    )
    return list(conn.execute(stmt).scalars())


def tier_members(conn: Connection, as_of: date, tier: LiquidityTier, *, feed: Feed = Feed.SIP) -> list[str]:
    """Members of ``tier`` as known on ``as_of``; fewer than ``tier.size`` when too few symbols are stored."""
    return liquidity_rank(conn, as_of, tier.size, feed=feed)


def _fund_periods(conn: Connection) -> pd.DataFrame:
    """Whether each symbol is a fund, from ``valid_from`` on; symbols without dated rows count from the beginning."""

    def is_fund(name: Any, sic: Any) -> Any:
        return or_(func.coalesce(name.op("~*")(_FUND_NAME), False), func.coalesce(sic.in_(_FUND_SIC), False))

    dated = conn.execute(select(H.symbol_id, H.valid_from, is_fund(H.name, H.sic))).all()
    today = conn.execute(
        select(Symbol.id, is_fund(Symbol.name, SecCompany.sic)).outerjoin(SecCompany, SecCompany.cik == Symbol.cik)
    ).all()
    rows = [(s, date.min, f) for s, f in today] + [tuple(r) for r in dated]
    return pd.DataFrame(rows, columns=["symbol_id", "valid_from", "fund"]).sort_values("valid_from", kind="stable")


def monthly_members(conn: Connection, start: date, end: date, tier: LiquidityTier, *, feed: Feed = Feed.SIP) -> pd.DataFrame:
    """Members of ``tier`` for every month that has sessions in ``[start, end)``, by the rules of :func:`liquidity_rank`.

    One row per month, labelled with its first session and ranked on bars *before* that session; one boolean column
    per ticker that was ever a member. Months without enough earlier bars have no members.
    """
    sessions = pd.Series(
        conn.execute(
            select(MarketSession.session_date)
            .where(MarketSession.session_date >= start, MarketSession.session_date < end)
            .order_by(MarketSession.session_date)
        ).scalars().all()
    )
    if sessions.empty:
        return pd.DataFrame()
    firsts = sessions.groupby(sessions.map(lambda d: (d.year, d.month))).first().tolist()
    epoch = date(1970, 1, 1)
    # One array per symbol: fetching millions of single rows takes minutes.
    stmt = (
        select(
            B.symbol_id,
            func.array_agg(B.session_date - epoch),
            func.array_agg(cast(B.close * B.volume, REAL)),
        )
        .where(
            B.feed == feed,
            (B.close * B.volume).is_not(None),
            B.session_date >= firsts[0] - timedelta(days=RANK_DAYS),
            B.session_date < firsts[-1],
        )
        .group_by(B.symbol_id)
        .order_by(B.symbol_id)
    )
    series = conn.execute(stmt).all()
    funds = _fund_periods(conn)
    names = {i: str(t) for i, t in conn.execute(select(Symbol.id, Symbol.ticker)).all()}
    ids = np.array([s for s, _, _ in series], dtype=np.int64)
    days = np.unique(np.concatenate([np.array(d, dtype=np.int64) for _, d, _ in series] or [np.empty(0, np.int64)]))
    traded = np.full((len(days), len(ids)), np.nan, dtype=np.float32)
    for col, (_, d, value) in enumerate(series):
        traded[np.searchsorted(days, d), col] = value
    tickers = np.array([names[i] for i in ids])
    picks: dict[pd.Timestamp, pd.Series] = {}
    for first in firsts:
        day = (first - epoch).days
        window = traded[np.searchsorted(days, day - RANK_DAYS) : np.searchsorted(days, day)]
        recent = window[np.searchsorted(days, day - MAX_STALE_DAYS) - np.searchsorted(days, day - RANK_DAYS) :]
        known = funds[funds["valid_from"] <= first].groupby("symbol_id")["fund"].last()
        usable = (
            (np.isfinite(window).sum(axis=0) >= MIN_BARS)
            & np.isfinite(recent).any(axis=0)
            & ~known.reindex(ids, fill_value=False).to_numpy(dtype=bool)
        )
        kept = np.flatnonzero(usable)
        value = np.nanmedian(window[:, kept], axis=0) if len(kept) else np.empty(0)
        best = kept[np.lexsort((tickers[kept], -value))[: tier.size]]
        picks[pd.Timestamp(first)] = pd.Series(True, index=tickers[best])
    return pd.DataFrame(picks).T.fillna(False).astype(bool).sort_index(axis=1)


__all__ = ["liquidity_rank", "monthly_members", "tier_members"]
