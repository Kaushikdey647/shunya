"""Algorithm files: list them and run them. Writing happens in the algorithms folder, not over HTTP."""

from __future__ import annotations

from fastapi import APIRouter, status

from api.alpha_assist import run_alpha_backtest_review
from api.routers.backtests import enqueue_backtest
from api.schemas import (
    AlphaAssistBacktestReviewRequest,
    AlphaAssistBacktestReviewResponse,
    AlphaListOut,
    AlphaOut,
    BacktestJobOut,
)
from api.services import algorithms

router = APIRouter(prefix="/alphas", tags=["alphas"])


@router.get("", response_model=AlphaListOut)
def list_alphas() -> AlphaListOut:
    """Scans the algorithms folder; new, changed and broken files show up on the next call."""
    return algorithms.list_algorithms()


@router.get("/{alpha_id}", response_model=AlphaOut)
def get_alpha(alpha_id: str) -> AlphaOut:
    """One algorithm as its file is now, or its last stored version when the file is gone."""
    return algorithms.get_algorithm(alpha_id)


@router.post("/{alpha_id}/backtest", response_model=BacktestJobOut, status_code=status.HTTP_201_CREATED)
def run_backtest(alpha_id: str) -> BacktestJobOut:
    """Queues the backtest described by the file's ``CONFIG`` and ``BACKTEST``."""
    return enqueue_backtest(algorithms.backtest_request(algorithms.require_runnable(alpha_id)))


@router.post("/assist-backtest-review", response_model=AlphaAssistBacktestReviewResponse)
def assist_backtest_review(body: AlphaAssistBacktestReviewRequest) -> AlphaAssistBacktestReviewResponse:
    """AI review of a finished backtest."""
    return AlphaAssistBacktestReviewResponse(**run_alpha_backtest_review(**body.model_dump()))
