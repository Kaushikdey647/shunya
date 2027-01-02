"""Golden backtest: pins FinStrat + FinBT output on a fixed synthetic panel.

If a change moves these numbers on purpose, re-run with ``-s`` to print the new values and
update ``EXPECTED`` in the same commit, saying why in the message.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from shunya.algorithm.backtest_config import ConstraintsConfig, CostModel
from shunya.algorithm.finbt import FinBT
from shunya.algorithm.finstrat import FinStrat, FinStratParams

from tests.conftest import make_stub_fints

TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
SECTORS = {"AAA": "Tech", "BBB": "Tech", "CCC": "Energy", "DDD": "Energy", "EEE": "Health", "FFF": "Health"}

EXPECTED = {
    "end_value": 89849.9140625,
    "total_return_pct": -10.150085937499998,
    "max_drawdown_pct": 10.841546874999997,
    "avg_turnover_pct": 41.12501935618683,
    "n_trade_events": 390,
}


def _panel():
    dates = pd.bdate_range("2021-01-04", periods=80)
    fts = make_stub_fints(TICKERS, dates)
    rng = np.random.default_rng(7)
    for i, t in enumerate(TICKERS):
        rets = rng.normal(0.0004 * (i - 2), 0.015, len(dates))
        close = 100.0 * np.exp(np.cumsum(rets))
        open_ = close * np.exp(rng.normal(0.0, 0.004, len(dates)))
        sl = (t, slice(None))
        fts.df.loc[sl, "Close"] = close
        fts.df.loc[sl, "Open"] = open_
        fts.df.loc[sl, "High"] = np.maximum(open_, close) * 1.01
        fts.df.loc[sl, "Low"] = np.minimum(open_, close) * 0.99
        fts.df.loc[sl, "Volume"] = 1e6 * (1 + i)
        fts.df.loc[sl, "Sector"] = SECTORS[t]
    return fts


def _alpha(ctx):
    return -ctx.ts.delta(ctx.close, 5) / ctx.close


def _run():
    fs = FinStrat(_panel(), _alpha, FinStratParams(neutralization="group", decay=0.5, truncation=0.3, nan_policy="zero_fill"))
    bt = FinBT(
        fs,
        cash=100_000.0,
        costs=CostModel(commission=0.0005, slippage_frac=0.0002),
        constraints=ConstraintsConfig(turnover_budget_fraction=0.8),
        group_column="Sector",
    )
    out = bt.run().to_dict()
    m = out["metrics"]
    return {
        "end_value": m["end_value"],
        "total_return_pct": m["total_return_pct"],
        "max_drawdown_pct": m["max_drawdown_pct"],
        "avg_turnover_pct": m["avg_turnover_pct"],
        "n_trade_events": len(out["trade_events"]),
    }


def test_golden_backtest_metrics():
    got = _run()
    print(got)
    for key, want in EXPECTED.items():
        assert got[key] == pytest.approx(want, rel=1e-5)  # float32 kernels, key
