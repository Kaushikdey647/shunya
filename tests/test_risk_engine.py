"""Tests for :mod:`shunya.algorithm.risk_engine`."""

from __future__ import annotations

import pytest

from shunya.algorithm.risk_engine import PortfolioRiskEngine, RiskVetConfig


def test_gross_and_single_name_cap() -> None:
    cfg = RiskVetConfig(max_gross_fraction_of_equity=1.0, max_single_name_fraction=0.5)
    res = PortfolioRiskEngine(cfg).vet(
        {"AAA": 800.0, "BBB": 800.0},
        current_usd={"AAA": 0.0, "BBB": 0.0},
        equity_usd=1000.0,
        universe=["AAA", "BBB"],
    )
    assert res.gross_before == pytest.approx(1600.0)
    assert res.gross_after <= 1000.0 + 1e-6
    assert max(abs(v) for v in res.targets_vetted.values()) <= 500.0 + 1e-6
    assert res.flags == ["gross_cap"]  # 500 each after the gross cap already meets the name cap


def test_single_name_scales_whole_book() -> None:
    res = PortfolioRiskEngine(RiskVetConfig(max_single_name_fraction=0.1)).vet(
        {"A": 2000.0, "B": 500.0}, current_usd={}, equity_usd=10_000.0
    )
    assert res.targets_vetted == pytest.approx({"A": 1000.0, "B": 250.0})
    assert "single_name" in res.flags


def test_buying_power_scales_only_buys() -> None:
    res = PortfolioRiskEngine(RiskVetConfig(buying_power_buffer=0.5)).vet(
        {"X": 5000.0, "Y": 0.0},
        current_usd={"X": 0.0, "Y": 1000.0},
        equity_usd=100_000.0,
        universe=["X", "Y"],
        buying_power_usd=2000.0,
    )
    assert res.targets_vetted["X"] == pytest.approx(1000.0)
    assert res.targets_vetted["Y"] == pytest.approx(0.0)  # sells are untouched
    assert "buying_power" in res.flags


def test_non_positive_equity_skips_fraction_caps() -> None:
    res = PortfolioRiskEngine(RiskVetConfig(max_gross_fraction_of_equity=1.0)).vet(
        {"A": 100.0}, current_usd={}, equity_usd=0.0
    )
    assert res.targets_vetted == {"A": 100.0}
    assert "equity_non_positive:skipping_fraction_caps" in res.messages


def test_buying_power_buffer_range() -> None:
    with pytest.raises(ValueError, match="buying_power_buffer"):
        RiskVetConfig(buying_power_buffer=0.0)
