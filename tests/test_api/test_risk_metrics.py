from __future__ import annotations

import numpy as np
import pandas as pd

from api.risk_metrics import per_bar_return_stats_with_ppy


def test_per_bar_stats_flat_up() -> None:
    idx = pd.date_range("2024-01-02", periods=10, freq="B")
    close = pd.Series(np.linspace(100.0, 110.0, len(idx)), index=idx)
    ret, risk, sharpe, sortino, log_ret = per_bar_return_stats_with_ppy(close, 252.0)
    assert ret is not None and ret > 0
    assert log_ret is not None
    assert abs(log_ret - 100.0 * np.log(110.0 / 100.0)) < 1e-9
    assert risk is not None and risk >= 0
