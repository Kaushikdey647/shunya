"""Pydantic rules for backtest and data-summary requests."""

from __future__ import annotations

from uuid import uuid4

import pytest

from api.schemas.models import BacktestCreate, DataSummaryRequest, FinTsRequest


def test_backtest_create_requires_tickers_without_index() -> None:
    with pytest.raises(ValueError, match="ticker_list"):
        BacktestCreate(
            alpha_id="00000000-0000-0000-0000-000000000000",
            fin_ts=FinTsRequest(
                start_date="2024-01-01",
                end_date="2024-02-01",
                ticker_list=[],
            ),
        )


def test_backtest_create_allows_empty_tickers_with_index_code() -> None:
    b = BacktestCreate(
        alpha_id="00000000-0000-0000-0000-000000000000",
        index_code="SP500",
        fin_ts=FinTsRequest(
            start_date="2024-01-01",
            end_date="2024-02-01",
            ticker_list=[],
        ),
    )
    assert b.index_code == "SP500"
    assert b.omit_index_members_missing_ohlcv is False


def test_backtest_create_partial_index_universe_flag() -> None:
    b = BacktestCreate(
        alpha_id="00000000-0000-0000-0000-000000000000",
        index_code="NASDAQ100",
        omit_index_members_missing_ohlcv=True,
        fin_ts=FinTsRequest(
            start_date="2020-01-01",
            end_date="2026-01-01",
            ticker_list=[],
        ),
    )
    assert b.omit_index_members_missing_ohlcv is True


def test_backtest_create_saved_universe_benchmark_optional() -> None:
    b = BacktestCreate(
        alpha_id="00000000-0000-0000-0000-000000000000",
        universe_id=str(uuid4()),
        fin_ts=FinTsRequest(
            start_date="2020-01-01",
            end_date="2026-01-01",
            ticker_list=[],
        ),
    )
    assert b.benchmark_ticker is None


def test_backtest_create_saved_universe_with_benchmark() -> None:
    uid = str(uuid4())
    b = BacktestCreate(
        alpha_id="00000000-0000-0000-0000-000000000000",
        universe_id=uid,
        benchmark_ticker="SPY",
        fin_ts=FinTsRequest(
            start_date="2020-01-01",
            end_date="2026-01-01",
            ticker_list=[],
        ),
    )
    assert b.universe_id == uid
    assert b.benchmark_ticker == "SPY"


def test_backtest_create_rejects_index_and_universe_together() -> None:
    uid = str(uuid4())
    with pytest.raises(ValueError, match="at most one"):
        BacktestCreate(
            alpha_id="00000000-0000-0000-0000-000000000000",
            index_code="SP500",
            universe_id=uid,
            benchmark_ticker="SPY",
            fin_ts=FinTsRequest(
                start_date="2020-01-01",
                end_date="2026-01-01",
                ticker_list=[],
            ),
        )


def test_data_summary_rejects_empty_tickers() -> None:
    with pytest.raises(ValueError, match="ticker_list"):
        DataSummaryRequest(
            start_date="2024-01-01",
            end_date="2024-02-01",
            ticker_list=[],
        )
