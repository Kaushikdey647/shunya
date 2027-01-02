"""What produced a result: library versions, compute backend and data settings.

The same source, config, data and environment give the same numbers: backtests have no random component, and models
train from fixed seeds.
"""

from __future__ import annotations

import platform
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import jax

from shunya.data.market_data.settings import market_data_settings
from shunya.enums import BarDataset, ExecutionMode

_PACKAGES = ("shunya-py", "jax", "jaxlib", "numpy", "pandas", "alpaca-py", "torch")


def _version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def run_environment(execution_mode: ExecutionMode) -> dict[str, Any]:
    """JSON-ready description stored with every backtest result."""
    return {
        "python": platform.python_version(),
        "packages": {name: _version(name) for name in _PACKAGES},
        "jax_backend": jax.default_backend(),
        "execution_mode": execution_mode.value,
        "bar_dataset": (BarDataset.PRECLOSE if execution_mode is ExecutionMode.CLOSE else BarDataset.DAILY).value,
        "bar_feed": market_data_settings().stored_feed.value,
        "price_basis": "split, dividend and spin-off adjusted, anchored at the last stored bar",
    }
