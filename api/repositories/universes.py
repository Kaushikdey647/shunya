"""CRUD and analytics for user-defined api_universes / api_universe_members."""

from __future__ import annotations

import statistics
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import UUID

from sqlalchemy import Connection, RowMapping, delete, func, insert, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError

from api.repositories.ids import is_unique_violation, parse_uuid
from api.schemas import (
    UniverseBreakdownSlice,
    UniverseCreate,
    UniverseMemberOut,
    UniverseOut,
    UniversePatch,
    UniverseSummaryOut,
)
from shunya.data.market_data.settings import market_data_settings
from shunya.data.timescale.sec_facts_provider import latest_market_caps
from shunya.db.engine import connect
from shunya.db.models import ApiUniverse as U, ApiUniverseMember as M, Symbol, symbol_reference as R

_MEMBER_COUNT = (
    select(func.count()).select_from(M).where(M.universe_id == U.id).scalar_subquery().label("member_count")
)
_UNIVERSE_COLUMNS = (U.id, U.name, U.description, U.created_at, U.updated_at, _MEMBER_COUNT)


def universe_exists(universe_id: str) -> bool:
    """Check ``api_universes`` for the parsed universe id."""
    u = parse_uuid(universe_id)
    if u is None:
        return False
    with connect() as conn:
        return conn.scalar(select(U.id).where(U.id == u)) is not None


def _tradable_member_tickers(conn: Connection, u: UUID) -> list[str]:
    """Sorted tradable tickers of universe ``u``."""
    stmt = (
        select(Symbol.ticker)
        .join(M, M.symbol_id == Symbol.id)
        .where(M.universe_id == u, Symbol.is_alpaca_tradable)
        .order_by(Symbol.ticker)
    )
    return list(conn.scalars(stmt))


def constituent_tickers(universe_id: str) -> list[str]:
    """List ``is_alpaca_tradable`` tickers for universe members via ``api_universe_members``."""
    u = parse_uuid(universe_id)
    if u is None:
        return []
    with connect() as conn:
        return _tradable_member_tickers(conn, u)


def _row_universe_out(row: RowMapping) -> UniverseOut:
    """Build ``UniverseOut`` including ``member_count`` from the query row."""
    return UniverseOut(
        id=str(row["id"]),
        name=row["name"],
        description=row["description"],
        member_count=int(row["member_count"] or 0),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def insert_universe(body: UniverseCreate) -> UniverseOut:
    """Insert into ``api_universes`` and surface duplicate names as ``RuntimeError``."""
    stmt = insert(U).values(name=body.name.strip(), description=body.description).returning(U.id)
    try:
        with connect() as conn:
            uid = conn.execute(stmt).scalar_one()
    except IntegrityError as exc:
        if is_unique_violation(exc):
            raise RuntimeError("duplicate_universe_name") from exc
        raise
    out = get_universe(str(uid))
    if out is None:
        raise RuntimeError("insert_universe: no row")
    return out


def list_universes(*, limit: int = 100, offset: int = 0) -> list[UniverseOut]:
    """List universes ordered by ``updated_at`` descending."""
    stmt = select(*_UNIVERSE_COLUMNS).order_by(U.updated_at.desc()).limit(limit).offset(offset)
    with connect() as conn:
        return [_row_universe_out(r) for r in conn.execute(stmt).mappings()]


def get_universe(universe_id: str) -> Optional[UniverseOut]:
    """Fetch one universe row with member count, or ``None``."""
    u = parse_uuid(universe_id)
    if u is None:
        return None
    with connect() as conn:
        row = conn.execute(select(*_UNIVERSE_COLUMNS).where(U.id == u)).mappings().first()
    return _row_universe_out(row) if row else None


def update_universe(universe_id: str, patch: UniversePatch) -> Optional[UniverseOut]:
    """Patch name or description and bump ``updated_at``."""
    u = parse_uuid(universe_id)
    if u is None:
        return None
    data = patch.model_dump(exclude_unset=True)
    values: dict[str, Any] = {k: data[k] for k in ("name", "description") if k in data}
    if not values:
        return get_universe(universe_id)
    values["updated_at"] = datetime.now(timezone.utc)
    try:
        with connect() as conn:
            n = conn.execute(update(U).where(U.id == u).values(**values)).rowcount
    except IntegrityError as exc:
        if is_unique_violation(exc):
            raise RuntimeError("duplicate_universe_name") from None
        raise
    return get_universe(universe_id) if n else None


def delete_universe(universe_id: str) -> bool:
    """Delete the universe row when the id is valid."""
    u = parse_uuid(universe_id)
    if u is None:
        return False
    with connect() as conn:
        return conn.execute(delete(U).where(U.id == u)).rowcount > 0


def list_members(
    universe_id: str,
    *,
    limit: int = 200,
    offset: int = 0,
) -> tuple[list[UniverseMemberOut], int]:
    """Return paginated member rows with SEC classification labels and total count."""
    u = parse_uuid(universe_id)
    if u is None:
        return [], 0
    rows_stmt = (
        select(R.c.ticker, R.c.name, R.c.sector, R.c.industry)
        .join(M, M.symbol_id == R.c.symbol_id)
        .where(M.universe_id == u)
        .order_by(R.c.ticker)
        .limit(limit)
        .offset(offset)
    )
    with connect() as conn:
        total = conn.scalar(select(func.count()).select_from(M).where(M.universe_id == u)) or 0
        rows = conn.execute(rows_stmt).all()
    out = [
        UniverseMemberOut(ticker=str(r.ticker), long_name=r.name, sector_disp=r.sector, industry_disp=r.industry)
        for r in rows
    ]
    return out, int(total)


def _symbol_ids_tradable_only(conn: Connection, tickers: list[str]) -> dict[str, int]:
    """Return ticker -> symbol_id for known symbols; raise when one is not ``is_alpaca_tradable``."""
    if not tickers:
        return {}
    stmt = select(Symbol.id, Symbol.ticker, Symbol.is_alpaca_tradable).where(Symbol.ticker.in_(tickers))
    rows = {str(r.ticker): (int(r.id), bool(r.is_alpaca_tradable)) for r in conn.execute(stmt)}
    out: dict[str, int] = {}
    for t in tickers:
        if t not in rows:
            continue
        sid, ok = rows[t]
        if not ok:
            raise ValueError(f"non_tradable_ticker:{t}")
        out[t] = sid
    return out


def _insert_members(conn: Connection, u: UUID, symbol_ids: list[int]) -> int:
    """Add ``symbol_ids`` to universe ``u`` (existing members are kept); return how many were given."""
    if not symbol_ids:
        return 0
    stmt = (
        pg_insert(M)
        .values([{"universe_id": u, "symbol_id": sid} for sid in symbol_ids])
        .on_conflict_do_nothing(index_elements=[M.universe_id, M.symbol_id])
    )
    return conn.execute(stmt).rowcount


def add_members(universe_id: str, tickers: list[str]) -> int:
    """Insert members; skips unknown tickers (caller may treat as error). Returns rows inserted."""
    u = parse_uuid(universe_id)
    if u is None or not tickers:
        return 0
    with connect() as conn:
        return _insert_members(conn, u, list(_symbol_ids_tradable_only(conn, tickers).values()))


def add_members_strict(universe_id: str, tickers: list[str]) -> int:
    """Like add_members but raises if any ticker is unknown."""
    u = parse_uuid(universe_id)
    if u is None:
        raise ValueError("invalid_universe_id")
    with connect() as conn:
        mapping = _symbol_ids_tradable_only(conn, tickers)
        missing = [t for t in tickers if t not in mapping]
        if missing:
            raise ValueError("unknown_tickers:" + ",".join(missing[:20]))
        return _insert_members(conn, u, list(mapping.values()))


def remove_members(universe_id: str, tickers: list[str]) -> int:
    """Delete membership rows matching the given tickers."""
    u = parse_uuid(universe_id)
    if u is None or not tickers:
        return 0
    stmt = delete(M).where(
        M.universe_id == u,
        M.symbol_id.in_(select(Symbol.id).where(Symbol.ticker.in_(tickers))),
    )
    with connect() as conn:
        return conn.execute(stmt).rowcount


def replace_members(universe_id: str, tickers: list[str]) -> None:
    """Replace all members; raises (and rolls back) on unknown or non-tradable tickers."""
    u = parse_uuid(universe_id)
    if u is None:
        raise ValueError("invalid_universe_id")
    with connect() as conn:
        conn.execute(delete(M).where(M.universe_id == u))
        if not tickers:
            return
        mapping = _symbol_ids_tradable_only(conn, tickers)
        missing = [t for t in tickers if t not in mapping]
        if missing:
            raise ValueError("unknown_tickers:" + ",".join(missing[:20]))
        _insert_members(conn, u, list(mapping.values()))


def _counted_label(label: Optional[str], key: Optional[str]) -> bool:
    """A classification counts in a breakdown unless its key is blank or its label is a placeholder."""
    if not (key or "").strip():
        return False
    return (label or "").strip().lower() not in ("", "other", "unknown")


def _breakdown(counts: dict[str, int]) -> list[UniverseBreakdownSlice]:
    """Label counts as slices with their share of the total."""
    denom = sum(counts.values()) or 1
    return [
        UniverseBreakdownSlice(label=k, count=v, fraction=round(v / denom, 6))
        for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]


def universe_summary(universe_id: str) -> Optional[UniverseSummaryOut]:
    """Aggregate sector/industry breakdown and median market cap (SEC shares × close) for members."""
    u = parse_uuid(universe_id)
    if u is None:
        return None
    with connect() as conn:
        member_count = int(conn.scalar(select(func.count()).select_from(M).where(M.universe_id == u)) or 0)
        if member_count == 0:
            return UniverseSummaryOut(
                member_count=0,
                classified_for_breakdown_count=0,
                sector_breakdown=[],
                industry_breakdown=[],
                market_cap_coverage_count=0,
                median_market_cap=None,
            )
        class_rows = conn.execute(
            select(R.c.sector, R.c.industry, R.c.sic)
            .join(M, M.symbol_id == R.c.symbol_id)
            .where(M.universe_id == u)
        ).all()
        caps = list(
            latest_market_caps(
                conn, _tradable_member_tickers(conn, u), feed=market_data_settings().stored_feed
            ).values()
        )

    sector_counts: dict[str, int] = {}
    industry_counts: dict[str, int] = {}
    for r in class_rows:
        sector = r.sector or "Unknown"
        industry = r.industry or r.sic or "Unknown"
        if _counted_label(sector, r.sector):
            sector_counts[sector] = sector_counts.get(sector, 0) + 1
        if _counted_label(industry, r.sic):
            industry_counts[industry] = industry_counts.get(industry, 0) + 1

    return UniverseSummaryOut(
        member_count=member_count,
        classified_for_breakdown_count=sum(sector_counts.values()),
        sector_breakdown=_breakdown(sector_counts),
        industry_breakdown=_breakdown(industry_counts),
        market_cap_coverage_count=len(caps),
        median_market_cap=float(statistics.median(caps)) if caps else None,
    )
