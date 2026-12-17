"""Tests for :mod:`shunya.algorithm.portfolio_manager`."""

from __future__ import annotations

import pytest

from shunya.algorithm.portfolio_manager import allocate_proportional_by_request, sum_target_maps


def test_sum_target_maps() -> None:
    s = sum_target_maps([{"A": 1.0}, {"A": 2.0, "B": 3.0}])
    assert s == {"A": 3.0, "B": 3.0}


def test_allocate_proportional_by_request_splits_signed_fill() -> None:
    out = allocate_proportional_by_request(1000.0, {"a": 600.0, "b": 400.0})
    assert out["a"] == pytest.approx(600.0)
    assert out["b"] == pytest.approx(400.0)
    assert sum(out.values()) == pytest.approx(1000.0)
    out2 = allocate_proportional_by_request(2000.0, {"a": 6000.0, "b": -4000.0})
    assert sum(out2.values()) == pytest.approx(2000.0)
    assert out2["a"] + out2["b"] == pytest.approx(2000.0)
