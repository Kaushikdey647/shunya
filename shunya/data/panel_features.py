"""Pure panel construction: provider-output checks, per-ticker features, classifications."""

from __future__ import annotations

from typing import List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from finta import TA

from ..enums import FeatureMode

# Longest warm-up among the default indicators in :func:`add_full_features` (SMA_200).
FULL_FEATURE_MIN_BARS = 200

_OHLCV = frozenset({"Open", "High", "Low", "Close", "Volume"})
_CLASSIFICATION_FALLBACKS = {"Sector": "UnknownSector", "Industry": "UnknownIndustry"}


def validate_provider_output(raw: pd.DataFrame) -> None:
    """Schema checks on ``MarketDataProvider.download`` output before feature engineering."""
    if not isinstance(raw, pd.DataFrame):
        raise TypeError(f"market_data.download(...) must return pandas.DataFrame, got {type(raw)!r}")
    if raw.empty:
        return
    try:
        pd.DatetimeIndex(pd.to_datetime(raw.index))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Provider output index must be DatetimeIndex-compatible.") from exc

    if not isinstance(raw.columns, pd.MultiIndex):
        missing = sorted(_OHLCV - set(raw.columns))
        if missing:
            raise ValueError(f"Provider output missing OHLCV columns: {missing}")
        return
    if raw.columns.nlevels < 2:
        raise ValueError(
            "Provider multi-ticker output must use MultiIndex columns with at least two levels: (Ticker, Field)."
        )
    tickers = raw.columns.get_level_values(0).unique().tolist()
    if not tickers:
        raise ValueError("Provider returned MultiIndex columns without tickers.")
    for t in tickers:
        missing = sorted(_OHLCV - set(raw[t].columns))
        if missing:
            raise ValueError(f"Provider output for ticker {t!r} missing OHLCV columns: {missing}")


def _with_vwap(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce ``VWAP`` to numeric; typical price ``(H+L+C)/3`` only when the provider has no VWAP."""
    df["VWAP"] = pd.to_numeric(df["VWAP"], errors="coerce") if "VWAP" in df.columns else (
        (df["High"] + df["Low"] + df["Close"]) / 3.0
    )
    return df


def add_full_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add VWAP plus the technical / stationary columns in :data:`shunya.utils.indicators.ENGINEERED_FEATURES` (in place)."""
    out = _with_vwap(df)
    out["SMA_50"] = TA.SMA(out, 50)
    out["SMA_200"] = TA.SMA(out, 200)
    out["RSI_14"] = TA.RSI(out, 14)
    macd = TA.MACD(out)
    out["MACD"] = macd["MACD"]
    out["MACD_Signal"] = macd["SIGNAL"]
    bbands = TA.BBANDS(out)
    out["BB_Upper"] = bbands["BB_UPPER"]
    out["BB_Lower"] = bbands["BB_LOWER"]
    out["ATR_14"] = TA.ATR(out, 14)

    out["Log_Ret"] = np.log(out["Close"] / out["Close"].shift(1))
    out["Dist_SMA50"] = (out["Close"] - out["SMA_50"]) / out["SMA_50"]
    out["Dist_SMA200"] = (out["Close"] - out["SMA_200"]) / out["SMA_200"]
    out["BB_Width"] = (out["BB_Upper"] - out["BB_Lower"]) / out["SMA_50"]
    out["BB_Position"] = (out["Close"] - out["BB_Lower"]) / (out["BB_Upper"] - out["BB_Lower"]).replace(0, np.nan)
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]
    out["ATR_Norm"] = out["ATR_14"] / out["Close"]
    out["Vol_Change"] = out["Volume"].pct_change().replace([np.inf, -np.inf], np.nan).fillna(0)
    return out


def featurize(df: pd.DataFrame, mode: FeatureMode) -> pd.DataFrame:
    """Per-ticker feature columns for ``mode`` (mutates ``df``; pass a copy)."""
    return _with_vwap(df) if mode is FeatureMode.OHLCV_ONLY else add_full_features(df)


def assemble_panel(
    raw: pd.DataFrame,
    tickers: Sequence[str],
    *,
    mode: FeatureMode,
    strict_provider_universe: bool,
) -> pd.DataFrame:
    """Featurize each ticker of a validated provider frame into a ``(Ticker, Date)`` panel.

    A single requested ticker with flat columns stays a flat ``Date``-indexed frame.
    """
    if raw.empty:
        return raw
    if not isinstance(raw.columns, pd.MultiIndex):
        if len(tickers) != 1:
            raise ValueError(
                "Multiple tickers were requested but the provider returned a "
                "single-level column index; check ticker symbols and dates."
            )
        return featurize(raw.copy(), mode)

    available = set(raw.columns.get_level_values(0))
    frames: List[pd.DataFrame] = []
    keys: List[str] = []
    for t in tickers:
        if t not in available:
            if strict_provider_universe:
                raise ValueError(
                    f"strict_provider_universe: ticker {t!r} missing from provider frame "
                    "(should have been caught in validate_core_ohlcv_coverage)."
                )
            continue
        frames.append(featurize(raw[t].copy(), mode))
        keys.append(t)
    if not frames:
        return pd.DataFrame()
    if len(frames) == 1 and len(tickers) == 1:
        return frames[0]
    out = pd.concat(frames, keys=keys, names=["Ticker", None])
    out.index = out.index.set_names(["Ticker", "Date"])
    return out


def check_feature_history(df: pd.DataFrame, mode: FeatureMode, require_history_bars: Optional[int]) -> None:
    """Raise when the shortest series is below the indicator warm-up for ``mode``."""
    if df.empty:
        return
    need = require_history_bars
    if need is None and mode is not FeatureMode.OHLCV_ONLY:
        need = FULL_FEATURE_MIN_BARS
    if need is None:
        return
    m = int(df.index.get_level_values(0).value_counts().min()) if isinstance(df.index, pd.MultiIndex) else len(df)
    if m < need:
        raise ValueError(
            f"insufficient_bars_for_features: minimum bars per series is {m}, "
            f"but feature_mode={mode!r} requires at least {need}. "
            "Widen the date range, use feature_mode='ohlcv_only', or set require_history_bars "
            "lower only if you accept meaningless rolling indicators."
        )


def attach_classifications(
    df: pd.DataFrame,
    class_map: Mapping[str, Mapping[str, str]],
    *,
    single_ticker: str = "",
) -> None:
    """Add ``Sector`` / ``Industry`` columns in place (``Unknown*`` when unmapped).

    ``single_ticker`` names the symbol of a flat (non-MultiIndex) frame.
    """
    if df.empty:
        return
    tickers = (
        df.index.get_level_values(0) if isinstance(df.index, pd.MultiIndex) else [single_ticker] * len(df)
    )
    for col, fallback in _CLASSIFICATION_FALLBACKS.items():
        df[col] = [str(class_map.get(str(t), {}).get(col) or fallback) for t in tickers]
