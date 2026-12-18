"""Engineered feature column names added by :func:`shunya.data.panel_features.add_full_features`."""

from __future__ import annotations

OHLCV_FEATURES: tuple[str, ...] = ("Open", "High", "Low", "Close", "Volume")

ENGINEERED_FEATURES: tuple[str, ...] = (
    "VWAP",
    "SMA_50",
    "SMA_200",
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "BB_Upper",
    "BB_Lower",
    "ATR_14",
    "Log_Ret",
    "Dist_SMA50",
    "Dist_SMA200",
    "BB_Width",
    "BB_Position",
    "MACD_Hist",
    "ATR_Norm",
    "Vol_Change",
)

STRATEGY_FEATURES: tuple[str, ...] = OHLCV_FEATURES + ENGINEERED_FEATURES
