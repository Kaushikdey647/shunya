"""Fama-French daily factors in the database: loaded by ``sync-factors``, read by backtests."""

from __future__ import annotations

from datetime import date

import pandas as pd
from sqlalchemy import Engine, select
from sqlalchemy.dialects.postgresql import insert

from shunya.data.ff_factors import fetch_ff_factors_daily
from shunya.db.engine import connect
from shunya.db.models import FactorDaily

_COLUMNS = {"Mkt-RF": "mkt_rf", "SMB": "smb", "HML": "hml", "RF": "rf"}
_BATCH = 1000


def sync_factors(engine: Engine, *, start: date = date(2015, 1, 1)) -> int:
    """Download the factor file and upsert the rows from ``start`` on; return the row count."""
    df = fetch_ff_factors_daily().loc[pd.Timestamp(start) :].rename(columns=_COLUMNS)
    rows = [{"session_date": ts.date(), **{c: float(v) for c, v in r.items()}} for ts, r in df.iterrows()]
    with engine.begin() as conn:
        for i in range(0, len(rows), _BATCH):
            stmt = insert(FactorDaily).values(rows[i : i + _BATCH])
            conn.execute(
                stmt.on_conflict_do_update(
                    index_elements=[FactorDaily.session_date], set_={c: stmt.excluded[c] for c in _COLUMNS.values()}
                )
            )
    return len(rows)


def load_factors(start: date, end: date) -> pd.DataFrame:
    """Stored factors in ``[start, end]`` with the Fama-French column names (empty before ``sync-factors`` ran)."""
    F = FactorDaily
    stmt = (
        select(F.session_date, F.mkt_rf, F.smb, F.hml, F.rf)
        .where(F.session_date.between(start, end))
        .order_by(F.session_date)
    )
    with connect() as conn:
        rows = conn.execute(stmt).all()
    df = pd.DataFrame(rows, columns=["Date", *_COLUMNS]).set_index("Date")
    df.index = pd.DatetimeIndex(df.index)
    return df.astype(float)
