"""Tests for fundamental-data attachment and alpha-context access."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pandas as pd

from shunya.algorithm.finstrat import FinStrat, FinStratParams
from shunya.data.fints import FinTs
from shunya.data.fints_config import FinTsConfig
from shunya.data.companyfacts_derive import derive_ratio_columns
from shunya.data.fundamentals import align_fundamental_panel_to_panel_index

from tests.conftest import make_stub_fints


class StaticMarketDataProvider:
    def __init__(self, frame: pd.DataFrame) -> None:
        self._frame = frame

    def download(
        self,
        ticker_list,
        start,
        end,
        *,
        bar_index_policy=None,
    ) -> pd.DataFrame:
        return self._frame.copy()


class StaticFundamentalDataProvider:
    def __init__(self, frame: pd.DataFrame) -> None:
        self._frame = frame

    def fetch(
        self,
        ticker_list,
        start,
        end,
        *,
        fields=None,
        quarterly=True,
    ) -> pd.DataFrame:
        if fields is None:
            return self._frame.copy()
        return self._frame.loc[:, list(fields)].copy()


def _make_raw_ohlcv(tickers: list[str], dates: list[str]) -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.to_datetime(dates), name="Date")
    cols = pd.MultiIndex.from_product(
        [tickers, ["Open", "High", "Low", "Close", "Volume"]],
    )
    data: dict[tuple[str, str], list[float]] = {}
    for ticker in tickers:
        data[(ticker, "Open")] = [100.0] * len(idx)
        data[(ticker, "High")] = [101.0] * len(idx)
        data[(ticker, "Low")] = [99.0] * len(idx)
        data[(ticker, "Close")] = [100.0] * len(idx)
        data[(ticker, "Volume")] = [1_000_000.0] * len(idx)
    return pd.DataFrame(data, index=idx, columns=cols)


def test_align_fundamental_panel_forward_fills_period_end_values() -> None:
    panel_index = pd.MultiIndex.from_product(
        [["AAA"], pd.DatetimeIndex(pd.to_datetime(["2020-03-30", "2020-03-31", "2020-04-01"]), name="Date")],
        names=["Ticker", "Date"],
    )
    periodic = pd.DataFrame(
        {"Revenue": [100.0, 120.0]},
        index=pd.MultiIndex.from_tuples(
            [
                ("AAA", pd.Timestamp("2019-12-31")),
                ("AAA", pd.Timestamp("2020-03-31")),
            ],
            names=["Ticker", "Date"],
        ),
    )

    aligned = align_fundamental_panel_to_panel_index(periodic, panel_index)

    assert float(aligned.loc[("AAA", pd.Timestamp("2020-03-30")), "Revenue"]) == 100.0
    assert float(aligned.loc[("AAA", pd.Timestamp("2020-03-31")), "Revenue"]) == 120.0
    assert float(aligned.loc[("AAA", pd.Timestamp("2020-04-01")), "Revenue"]) == 120.0


def test_fints_attaches_fundamentals_to_panel() -> None:
    tickers = ["AAA", "BBB"]
    dates = ["2020-03-30", "2020-03-31", "2020-04-01"]
    market = StaticMarketDataProvider(_make_raw_ohlcv(tickers, dates))
    periodic = pd.DataFrame(
        {
            "Revenue": [100.0, 120.0, 200.0, 210.0],
            "Return_On_Equity": [0.10, 0.15, 0.20, 0.22],
        },
        index=pd.MultiIndex.from_tuples(
            [
                ("AAA", pd.Timestamp("2019-12-31")),
                ("AAA", pd.Timestamp("2020-03-31")),
                ("BBB", pd.Timestamp("2019-12-31")),
                ("BBB", pd.Timestamp("2020-03-31")),
            ],
            names=["Ticker", "Date"],
        ),
    )
    fundamentals = StaticFundamentalDataProvider(periodic)

    fts = FinTs(
        FinTsConfig(
            start_date="2020-03-30",
            end_date="2020-04-01",
            ticker_list=tickers,
            attach_fundamentals=True,
            fundamental_fields=["Revenue", "Return_On_Equity"],
            feature_mode="ohlcv_only",
        ),
        market,
        fundamental_data=fundamentals,
    )

    assert fts.fundamental_feature_columns == ("Revenue", "Return_On_Equity")
    assert float(fts.df.loc[("AAA", pd.Timestamp("2020-03-30")), "Revenue"]) == 100.0
    assert float(fts.df.loc[("AAA", pd.Timestamp("2020-03-31")), "Revenue"]) == 120.0
    assert float(fts.df.loc[("BBB", pd.Timestamp("2020-04-01")), "Return_On_Equity"]) == 0.22


def test_context_exposes_fundamental_features_and_respects_signal_delay() -> None:
    tickers = ["AAA", "BBB"]
    dates = ["2020-01-02", "2020-01-03"]
    fts = make_stub_fints(tickers, dates, base_price=10.0)
    fts.df["Revenue"] = [100.0, 150.0, 200.0, 250.0]
    fts._fundamental_feature_columns = ("Revenue",)
    fts.align_universe(("Close", "Volume", "Revenue"), on_bad_ticker="drop")

    def alpha(ctx) -> jnp.ndarray:
        return ctx.fun.Revenue

    fs = FinStrat(
        fts,
        alpha,
        FinStratParams(signal_delay=1,
        neutralization="none"),
    )
    ctx = fs.panel_context()

    assert ctx.feature_names == ("Revenue",)
    assert ctx.features["Revenue"].shape == (2, 2)
    np.testing.assert_allclose(np.asarray(ctx.feature("Revenue").data), np.array([[100.0, 200.0], [150.0, 250.0]]))
    assert ctx.fun.Revenue is ctx.feature("Revenue")
    # With signal_delay=1, bar 2020-01-03 trades on 2020-01-02's revenue.
    np.testing.assert_allclose(fs.weights().weights[1], [1 / 3, 2 / 3], rtol=1e-6)


def test_feature_and_fun_accept_fundamental_name_aliases() -> None:
    tickers = ["AAA", "BBB"]
    dates = ["2020-01-02", "2020-01-03"]
    fts = make_stub_fints(tickers, dates, base_price=10.0)
    fts.df["Revenue"] = [100.0, 150.0, 200.0, 250.0]
    fts._fundamental_feature_columns = ("Revenue",)
    fts.align_universe(("Close", "Volume", "Revenue"), on_bad_ticker="drop")

    def alpha(ctx) -> jnp.ndarray:
        return ctx.feature("revenue")

    fs = FinStrat(fts, alpha, FinStratParams(signal_delay=1, neutralization="none"))
    ctx = fs.panel_context()
    np.testing.assert_allclose(np.asarray(ctx.fun.revenue.data), np.array([[100.0, 200.0], [150.0, 250.0]]))


def test_validate_fundamental_fields_accepts_aliases() -> None:
    from shunya.data.fundamentals import validate_fundamental_fields

    specs = validate_fundamental_fields(["revenue", "DEBT_TO_EQUITY"])
    assert [s.column for s in specs] == ["Revenue", "Debt_To_Equity"]


def test_alignment_carries_the_last_known_value_of_each_ticker() -> None:
    d = [pd.Timestamp(f"2024-01-0{k}") for k in range(1, 7)]
    periodic = pd.DataFrame(
        {"Revenue": [1.0, np.nan, 3.0, 9.0], "Net_Income": [np.nan, 5.0, np.nan, 8.0]},
        index=pd.MultiIndex.from_tuples([("A", d[0]), ("A", d[2]), ("A", d[4]), ("X", d[0])], names=["Ticker", "Date"]),
    )
    panel = pd.MultiIndex.from_tuples([("B", d[1]), ("A", d[1]), ("A", d[3]), ("A", d[5])], names=["Ticker", "Date"])
    out = align_fundamental_panel_to_panel_index(periodic, panel)
    assert out.index.equals(panel)
    np.testing.assert_array_equal(out["Revenue"], [np.nan, 1.0, 1.0, 3.0])
    np.testing.assert_array_equal(out["Net_Income"], [np.nan, np.nan, 5.0, 5.0])


def test_unknown_debt_is_not_zero_debt() -> None:
    panel = pd.DataFrame(
        {"Long_Term_Debt": [10.0, np.nan, np.nan], "Short_Term_Debt": [np.nan, 2.0, np.nan], "Total_Equity": [5.0, 4.0, 3.0]}
    )
    out = derive_ratio_columns(panel)
    np.testing.assert_array_equal(out["Total_Debt"], [10.0, 2.0, np.nan])
    np.testing.assert_array_equal(out["Debt_To_Equity"], [2.0, 0.5, np.nan])
