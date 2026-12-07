"""Daily-bar coverage dashboard and per-ticker data summary routes."""

from __future__ import annotations

import asyncio
import logging
from typing import Literal

from fastapi import APIRouter, Query

from datetime import date

from api.coverage import require_coverage
from api.data_service import compute_data_summary
from api.db_dashboard import compute_data_dashboard
from api.schemas.models import (
    DashboardBucketParamLiteral,
    DataDashboardResponse,
    DataSummaryRequest,
    DataSummaryResponse,
)
from shunya.data.market_data.constants import stored_bar_feed
from shunya.errors import ErrorCode, ShunyaError

_log = logging.getLogger(__name__)

router = APIRouter(prefix="/data", tags=["data"])

@router.get(
    "/dashboard",
    response_model=DataDashboardResponse,
    summary="DB coverage heatmap and risk metrics",
    description=(
        "Daily bars from alpaca_bars_daily. Reference window is global MIN..MAX session for the feed. "
        "Completeness is the fraction of heatmap buckets with at least one bar. "
        "Bucket granularity defaults to auto (day → week → month) so columns stay under "
        "`max_buckets` (default 200); adjacent periods may be merged (OR). "
        "Optional env: SHUNYA_DASHBOARD_MAX_TICKERS caps symbols (alphabetical order)."
    ),
)
async def get_data_dashboard(
    feed: Literal["sip", "iex"] | None = Query(
        None, description="Stored bar feed (default SHUNYA_STORED_BAR_FEED)."
    ),
    bucket: DashboardBucketParamLiteral = Query(
        "auto",
        description="Coverage column granularity; auto picks day/week/month within max_buckets.",
    ),
    max_buckets: int = Query(
        200,
        ge=8,
        le=500,
        description="Maximum heatmap columns after compression.",
    ),
) -> DataDashboardResponse:
    """Builds Timescale coverage dashboard; maps failures to ShunyaError data codes."""
    try:
        return await asyncio.to_thread(
            compute_data_dashboard,
            feed=feed or stored_bar_feed(),
            bucket=bucket,
            max_buckets=max_buckets,
        )
    except ShunyaError:
        raise
    except ValueError as exc:
        raise ShunyaError(
            str(exc),
            code=ErrorCode.VALIDATION_ERROR,
            http_status=400,
        ) from exc
    except RuntimeError as exc:
        _log.warning("dashboard unavailable: %s", exc)
        raise ShunyaError(
            str(exc),
            code=ErrorCode.FIN_TS_TIMESCALE_UNAVAILABLE,
            http_status=503,
        ) from exc
    except ShunyaError:
        raise
    except Exception as exc:  # noqa: BLE001
        _log.exception("dashboard failed")
        raise ShunyaError(
            "dashboard computation failed",
            code=ErrorCode.DATA_DASHBOARD_FAILED,
            http_status=500,
        ) from exc


@router.post("", response_model=DataSummaryResponse)
async def post_data_summary(body: DataSummaryRequest) -> DataSummaryResponse:
    """Computes NaN and risk summary for the requested fin-ts window (DATA_INCOMPLETE when not stored)."""
    try:
        await asyncio.to_thread(
            require_coverage,
            body.ticker_list,
            date.fromisoformat(body.start_date[:10]),
            date.fromisoformat(body.end_date[:10]),
        )
        return await asyncio.to_thread(compute_data_summary, body)
    except ShunyaError:
        raise
    except ValueError as exc:
        raise ShunyaError(
            str(exc),
            code=ErrorCode.VALIDATION_ERROR,
            http_status=400,
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise ShunyaError(
            str(exc),
            code=ErrorCode.VALIDATION_ERROR,
            http_status=400,
        ) from exc
