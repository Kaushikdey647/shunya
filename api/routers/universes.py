"""User-defined equity universes (CRUD, membership, summary analytics)."""

from __future__ import annotations

import asyncio
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, status

from api.repositories import universes as universes_repo
from api.routers.instruments import ALLOWED_PERIODS
from api.schemas import (
    UniverseCreate,
    UniverseMembersAddRequest,
    UniverseMembersMutationOut,
    UniverseMembersReplaceRequest,
    UniverseMemberOut,
    UniverseOut,
    UniversePatch,
    UniverseReturnAnalyticsOut,
    UniverseSummaryOut,
    UniverseTickerListOut,
)
from api.services.universe_return_analytics import compute_universe_return_analytics
from api.services.universe_summary import compute_universe_summary
from shunya.data.market_data.settings import market_data_settings
from shunya.enums import Feed
from shunya.errors import ErrorCode, ShunyaError

router = APIRouter(prefix="/universes", tags=["universes"])


def _require_uuid(universe_id: str) -> str:
    try:
        return str(UUID(universe_id.strip()))
    except ValueError as exc:
        raise ShunyaError("Invalid universe id.", code=ErrorCode.VALIDATION_ERROR, http_status=400) from exc


@router.post("", response_model=UniverseOut, status_code=status.HTTP_201_CREATED)
def create_universe(body: UniverseCreate) -> UniverseOut:
    """Inserts a universe."""
    try:
        out = universes_repo.insert_universe(body)
    except RuntimeError as exc:
        if str(exc) == "duplicate_universe_name":
            raise ShunyaError(
                "Universe name already exists.",
                code=ErrorCode.UNIVERSE_NAME_CONFLICT,
                http_status=409,
            ) from exc
        raise
    return out


@router.get("", response_model=list[UniverseOut])
def list_universes(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[UniverseOut]:
    """Lists user universes with pagination."""
    return universes_repo.list_universes(limit=limit, offset=offset)


@router.get("/{universe_id}", response_model=UniverseOut)
def get_universe(universe_id: str) -> UniverseOut:
    """Fetches one universe or UNIVERSE_NOT_FOUND."""
    uid = _require_uuid(universe_id)
    row = universes_repo.get_universe(uid)
    if row is None:
        raise ShunyaError("Universe not found.", code=ErrorCode.UNIVERSE_NOT_FOUND, http_status=404)
    return row


@router.patch("/{universe_id}", response_model=UniverseOut)
def patch_universe(universe_id: str, body: UniversePatch) -> UniverseOut:
    """Updates universe fields and schedules universe.updated."""
    uid = _require_uuid(universe_id)
    try:
        row = universes_repo.update_universe(uid, body)
    except RuntimeError as exc:
        if str(exc) == "duplicate_universe_name":
            raise ShunyaError(
                "Universe name already exists.",
                code=ErrorCode.UNIVERSE_NAME_CONFLICT,
                http_status=409,
            ) from exc
        raise
    if row is None:
        raise ShunyaError("Universe not found.", code=ErrorCode.UNIVERSE_NOT_FOUND, http_status=404)
    return row


@router.delete("/{universe_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_universe(universe_id: str) -> None:
    """Deletes a universe and schedules universe.deleted."""
    uid = _require_uuid(universe_id)
    row = universes_repo.get_universe(uid)
    if row is None:
        raise ShunyaError("Universe not found.", code=ErrorCode.UNIVERSE_NOT_FOUND, http_status=404)
    if not universes_repo.delete_universe(uid):
        raise ShunyaError("Universe not found.", code=ErrorCode.UNIVERSE_NOT_FOUND, http_status=404)


@router.get("/{universe_id}/tickers", response_model=UniverseTickerListOut)
def list_universe_tickers(universe_id: str) -> UniverseTickerListOut:
    """Returns the tradable constituent tickers of a universe."""
    uid = _require_uuid(universe_id)
    if universes_repo.get_universe(uid) is None:
        raise ShunyaError("Universe not found.", code=ErrorCode.UNIVERSE_NOT_FOUND, http_status=404)
    return UniverseTickerListOut(tickers=universes_repo.tradable_constituent_tickers(uid))


@router.get("/{universe_id}/members", response_model=list[UniverseMemberOut])
def list_universe_members(
    universe_id: str,
    limit: int = Query(default=200, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
) -> list[UniverseMemberOut]:
    """Returns paginated members with display metadata."""
    uid = _require_uuid(universe_id)
    if universes_repo.get_universe(uid) is None:
        raise ShunyaError("Universe not found.", code=ErrorCode.UNIVERSE_NOT_FOUND, http_status=404)
    rows, _ = universes_repo.list_members(uid, limit=limit, offset=offset)
    return rows


@router.post("/{universe_id}/members", response_model=UniverseMembersMutationOut)
def add_universe_members(
    universe_id: str, body: UniverseMembersAddRequest
) -> UniverseMembersMutationOut:
    """Adds members via Postgres; unknown tickers raise UNIVERSE_UNKNOWN_TICKER."""
    uid = _require_uuid(universe_id)
    if universes_repo.get_universe(uid) is None:
        raise ShunyaError("Universe not found.", code=ErrorCode.UNIVERSE_NOT_FOUND, http_status=404)
    try:
        n = universes_repo.add_members_strict(uid, body.tickers)
    except ValueError as exc:
        msg = str(exc)
        if msg.startswith("unknown_tickers:"):
            raise ShunyaError(
                "One or more tickers are not in the symbols table.",
                code=ErrorCode.UNIVERSE_UNKNOWN_TICKER,
                http_status=400,
                context={"detail": msg},
            ) from exc
        if msg.startswith("non_tradable_ticker:"):
            raise ShunyaError(
                "Only Alpaca-tradable symbols may be added (run shunya-timescale sync-reference).",
                code=ErrorCode.UNIVERSE_MEMBER_NOT_TRADABLE,
                http_status=400,
                context={"detail": msg},
            ) from exc
        raise ShunyaError(msg, code=ErrorCode.VALIDATION_ERROR, http_status=400) from exc
    fresh = universes_repo.get_universe(uid)
    mc = fresh.member_count if fresh else 0
    out = UniverseMembersMutationOut(changed=n, member_count=mc)
    return out


@router.delete("/{universe_id}/members", response_model=UniverseMembersMutationOut)
def remove_universe_members(
    universe_id: str,
    tickers: Annotated[list[str], Query(description="Repeat tickers= for each symbol to remove.")],
) -> UniverseMembersMutationOut:
    """Removes tickers passed as repeated query params."""
    uid = _require_uuid(universe_id)
    if universes_repo.get_universe(uid) is None:
        raise ShunyaError("Universe not found.", code=ErrorCode.UNIVERSE_NOT_FOUND, http_status=404)
    norm = [str(t).strip().upper() for t in tickers if str(t).strip()]
    n = universes_repo.remove_members(uid, norm)
    fresh = universes_repo.get_universe(uid)
    mc = fresh.member_count if fresh else 0
    out = UniverseMembersMutationOut(changed=n, member_count=mc)
    return out


@router.put("/{universe_id}/members", response_model=UniverseMembersMutationOut)
def replace_universe_members(
    universe_id: str, body: UniverseMembersReplaceRequest
) -> UniverseMembersMutationOut:
    """Replaces full membership and schedules universe.members_replaced."""
    uid = _require_uuid(universe_id)
    if universes_repo.get_universe(uid) is None:
        raise ShunyaError("Universe not found.", code=ErrorCode.UNIVERSE_NOT_FOUND, http_status=404)
    try:
        universes_repo.replace_members(uid, body.tickers)
    except ValueError as exc:
        msg = str(exc)
        if msg.startswith("unknown_tickers:"):
            raise ShunyaError(
                "One or more tickers are not in the symbols table.",
                code=ErrorCode.UNIVERSE_UNKNOWN_TICKER,
                http_status=400,
                context={"detail": msg},
            ) from exc
        if msg.startswith("non_tradable_ticker:"):
            raise ShunyaError(
                "Only Alpaca-tradable symbols may be members.",
                code=ErrorCode.UNIVERSE_MEMBER_NOT_TRADABLE,
                http_status=400,
                context={"detail": msg},
            ) from exc
        raise ShunyaError(msg, code=ErrorCode.VALIDATION_ERROR, http_status=400) from exc
    fresh = universes_repo.get_universe(uid)
    mc = fresh.member_count if fresh else 0
    out = UniverseMembersMutationOut(changed=len(body.tickers), member_count=mc)
    return out


@router.get("/{universe_id}/return-analytics", response_model=UniverseReturnAnalyticsOut)
async def get_universe_return_analytics(
    universe_id: str,
    period: str = Query("1y", description="Lookback (same values as instrument OHLCV ``period``)."),
    feed: Feed | None = Query(None, description="Stored bar feed (default SHUNYA_STORED_BAR_FEED)."),
    max_members: int = Query(500, ge=2, le=5000),
    n_pca_components: int = Query(5, ge=1, le=15),
) -> UniverseReturnAnalyticsOut:
    """Correlations, cross-sectional volatility, PCA, and cap-weight concentration from stored daily bars."""
    uid = _require_uuid(universe_id)
    if period not in ALLOWED_PERIODS:
        raise ShunyaError(
            "Invalid period.",
            code=ErrorCode.VALIDATION_ERROR,
            http_status=400,
            context={"allowed": sorted(ALLOWED_PERIODS)},
        )
    return await asyncio.to_thread(
        compute_universe_return_analytics,
        uid,
        period=period,
        feed=feed or market_data_settings().stored_feed,
        max_members=max_members,
        n_pca_components=n_pca_components,
    )


@router.get("/{universe_id}/summary", response_model=UniverseSummaryOut)
def universe_summary(universe_id: str) -> UniverseSummaryOut:
    """Returns sector/industry breakdown from the universe summary service."""
    uid = _require_uuid(universe_id)
    row = compute_universe_summary(uid)
    if row is None:
        raise ShunyaError("Universe not found.", code=ErrorCode.UNIVERSE_NOT_FOUND, http_status=404)
    return row
