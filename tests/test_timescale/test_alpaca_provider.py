"""TimescaleAlpacaProvider panel assembly and FinTs gap semantics (no database)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from shunya.data.adjustments import AdjustmentEvent
from shunya.data.fints import FinTs
from shunya.data.fints_config import FinTsConfig
from shunya.data.timescale.alpaca_provider import TimescaleAlpacaProvider, assemble_panel

CAL = pd.DatetimeIndex(pd.bdate_range("2024-01-02", "2024-01-09"))  # 6 sessions


def _bars(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(
        rows, columns=["ticker", "session_date", "Open", "High", "Low", "Close", "Volume", "VWAP", "TradeCount"]
    )


def _row(t: str, d: str, c: float, vol: float = 1000.0, vwap: float | None = None, n: int = 10) -> tuple:
    return (t, pd.Timestamp(d), c, c + 1, c - 1, c, vol, c + 0.25 if vwap is None else vwap, n)


def test_gap_keeps_calendar_and_other_symbols_dates() -> None:
    bars = _bars(
        [_row("AAA", d, 10.0) for d in CAL.strftime("%Y-%m-%d")]
        + [_row("BBB", d, 20.0) for d in CAL.strftime("%Y-%m-%d") if d != "2024-01-04"]  # BBB halted on the 4th
    )
    out = assemble_panel(bars, {}, {}, CAL, ["AAA", "BBB"])
    assert list(out.index) == list(CAL)  # no panel-wide date loss
    assert out[("AAA", "Close")].notna().all()
    assert out[("BBB", "Close")].isna().sum() == 1 and np.isnan(out.loc["2024-01-04", ("BBB", "Close")])
    assert out.columns.names == ["Ticker", None]


def test_carries_real_vwap_and_trade_count_and_omits_symbols_without_bars() -> None:
    bars = _bars([_row("AAA", "2024-01-02", 10.0, vwap=10.7, n=42)])
    out = assemble_panel(bars, {}, {}, CAL, ["AAA", "ZZZ"])
    assert out.loc["2024-01-02", ("AAA", "VWAP")] == 10.7  # not (H+L+C)/3
    assert out.loc["2024-01-02", ("AAA", "TradeCount")] == 42
    assert "ZZZ" not in out.columns.get_level_values(0)


def test_single_ticker_is_flat() -> None:
    out = assemble_panel(_bars([_row("AAA", "2024-01-02", 10.0)]), {}, {}, CAL, ["AAA"])
    assert list(out.columns) == ["Open", "High", "Low", "Close", "Volume", "VWAP", "TradeCount", "RawClose"]
    assert len(out) == len(CAL)


def test_adjusts_prices_volume_not_trade_count_and_ignores_future_events() -> None:
    bars = _bars([_row("AAA", d, 100.0, vol=1000.0, vwap=100.0, n=7) for d in ("2024-01-02", "2024-01-03", "2024-01-04")])
    split = AdjustmentEvent(date(2024, 1, 4), "forward_split", 0.25, 4.0)  # 4:1 effective on the 4th
    future = AdjustmentEvent(date(2024, 6, 1), "forward_split", 0.5, 2.0)  # after the last stored bar
    out = assemble_panel(bars, {"AAA": [split, future]}, {"AAA": date(2024, 1, 4)}, CAL, ["AAA"])
    assert out.loc["2024-01-02", "Close"] == 25.0 and out.loc["2024-01-02", "VWAP"] == 25.0
    assert out.loc["2024-01-02", "Volume"] == 4000.0 and out.loc["2024-01-02", "TradeCount"] == 7
    assert out.loc["2024-01-04", "Close"] == 100.0  # latest close never scaled


def test_partial_or_negative_rows_become_gaps() -> None:
    bad_close = _row("AAA", "2024-01-03", 10.0)
    bad_close = bad_close[:5] + (np.nan,) + bad_close[6:]  # Close NaN, others finite -> whole row NaN
    neg_vol = _row("AAA", "2024-01-04", 10.0, vol=-5.0)
    bars = _bars([_row("AAA", "2024-01-02", 10.0), bad_close, neg_vol])
    out = assemble_panel(bars, {}, {}, CAL, ["AAA"])
    assert out.loc["2024-01-02"].notna().all()
    assert out.loc[["2024-01-03", "2024-01-04"]].isna().all().all()


def test_dates_outside_calendar_are_kept() -> None:
    bars = _bars([_row("AAA", "2024-01-13", 10.0)])  # a Saturday the calendar does not know
    out = assemble_panel(bars, {}, {}, CAL, ["AAA"])
    assert pd.Timestamp("2024-01-13") in out.index and len(out) == len(CAL) + 1


def test_close_mode_panel_adjusts_fill_columns_and_uses_events_of_the_newest_bar() -> None:
    bars = _bars([_row("AAA", d, 100.0) for d in ("2024-01-02", "2024-01-03")])
    bars = bars.assign(FillClose=[104.0, np.nan], FillHigh=[106.0, np.nan], FillLow=[98.0, np.nan])
    split = AdjustmentEvent(date(2024, 1, 3), "forward_split", 0.5, 2.0)
    # The 3rd has only its pre-close bar so far: the last daily bar is the 2nd, yet the split already applies.
    out = assemble_panel(bars, {"AAA": [split]}, {"AAA": date(2024, 1, 2)}, CAL, ["AAA"])
    assert out.loc["2024-01-02", ["Close", "FillClose", "FillHigh", "FillLow"]].tolist() == [50.0, 52.0, 53.0, 49.0]
    assert out.loc["2024-01-02", "RawClose"] == 100.0
    assert out.loc["2024-01-03", "Close"] == 100.0 and np.isnan(out.loc["2024-01-03", "FillClose"])


def test_provider_rejects_unknown_feed() -> None:
    with pytest.raises(ValueError, match="feed"):
        TimescaleAlpacaProvider(dsn="postgresql://x/y", feed="bogus")


def test_fints_over_gappy_panel_keeps_every_calendar_date_and_nan_semantics() -> None:
    bars = _bars(
        [_row("AAA", d, 10.0 + i) for i, d in enumerate(CAL.strftime("%Y-%m-%d"))]
        + [_row("BBB", d, 20.0 + i) for i, d in enumerate(CAL.strftime("%Y-%m-%d")) if d != "2024-01-04"]
    )
    panel = assemble_panel(bars, {}, {}, CAL, ["AAA", "BBB"])

    class _Prov:
        def download(self, tickers, start, end, *, bar_index_policy=None):
            return panel

    fts = FinTs(
        FinTsConfig(
            start_date="2024-01-02",
            end_date="2024-01-09",
            ticker_list=["AAA", "BBB"],
            feature_mode="ohlcv_only",
        ),
        _Prov(),
    )
    for t in ("AAA", "BBB"):
        assert list(fts.df.loc[t].index) == list(CAL)
    gap = fts.df.loc[("BBB", pd.Timestamp("2024-01-04"))]
    assert gap[["Open", "Close", "Volume", "VWAP"]].isna().all()
    assert fts.df.loc[("BBB", pd.Timestamp("2024-01-03")), "VWAP"] == 21.25  # real VWAP, not the HLC proxy
    assert "TradeCount" in fts.df.columns


def test_fints_strict_ohlcv_rejects_partial_rows_but_not_gap_rows() -> None:
    idx = pd.DatetimeIndex(["2024-01-02", "2024-01-03"], name="Date")
    base = {"Open": [1.0, np.nan], "High": [1.0, np.nan], "Low": [1.0, np.nan], "Close": [1.0, np.nan], "Volume": [1.0, np.nan]}

    class _P:
        def __init__(self, df):
            self.df = df

        def download(self, *a, **k):
            return self.df

    FinTs(
        FinTsConfig(
            start_date="2024-01-02",
            end_date="2024-01-03",
            ticker_list=["AAA"],
            feature_mode="ohlcv_only",
        ),
        _P(pd.DataFrame(base, index=idx)),
    )
    partial = pd.DataFrame({**base, "Close": [1.0, 2.0], "Open": [1.0, np.nan]}, index=idx)
    with pytest.raises(ValueError, match="strict_ohlcv"):
        FinTs(
            FinTsConfig(
                start_date="2024-01-02",
                end_date="2024-01-03",
                ticker_list=["AAA"],
                feature_mode="ohlcv_only",
            ),
            _P(partial),
        )


def test_fints_requires_market_data() -> None:
    with pytest.raises(TypeError):
        FinTs(
            FinTsConfig(
                start_date="2024-01-02",
                end_date="2024-01-03",
                ticker_list=["AAA"],
            ),
        )  # no implicit network source
