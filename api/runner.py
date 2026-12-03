"""Run backtests through the Backtrader engine and serialize results."""
from __future__ import annotations

import re
from typing import Any, Optional

import numpy as np
import pandas as pd
from pydantic import ValidationError

from shunya.adapters.backtrader_engine import BacktraderBacktestEngine
from shunya.algorithm.finstrat import FinStrat
from shunya.ports.backtest_engine import BacktestEngine

from api.fin_ts_factory import build_fin_ts
from api.resolver import resolve_alpha_for_backtest
from api.result_tune_filter import apply_tune_only_to_finbt_results
from api.schemas.models import BacktestCreate, FinStratConfig, FinTsRequest
from api.serializer import (
    equity_curve_to_records,
    result_summary_from_metrics,
    serialize_backtest_result,
)
from api.tunable_config import get_effective_tunables
from shunya.schemas import merge_finstrat_runtime_dict

_FUN_IN_ALPHA_SOURCE = re.compile(r"\b(?:ctx\.)?fun\.")

_default_backtest_engine: BacktestEngine = BacktraderBacktestEngine()


def _backtest_fin_ts_auto_fundamentals(body: BacktestCreate, source_code: str | None) -> BacktestCreate:
    """
    When inline alpha references ``fun.*`` / ``ctx.fun.*`` but the request left fundamentals
    off, attach quarterly/statement fundamentals so :class:`~shunya.algorithm.alpha_context.AlphaContext`
    exposes those columns.
    """
    if not (source_code or "").strip():
        return body
    if _FUN_IN_ALPHA_SOURCE.search(source_code) is None:
        return body
    ft = body.fin_ts
    if ft.attach_fundamentals or ft.attach_fundamentals_annual:
        return body
    return body.model_copy(
        update={"fin_ts": ft.model_copy(update={"attach_fundamentals": True})}
    )


def _merge_finstrat(stored: dict[str, Any], override: Optional[FinStratConfig]) -> dict[str, Any]:
    """Merge stored finstrat dict with optional request override via ``merge_finstrat_runtime_dict``."""
    return merge_finstrat_runtime_dict(stored, override)


def _benchmark_equity_curve_records(
    strategy_equity: pd.DataFrame,
    bench_close: pd.Series,
) -> list[dict[str, Any]]:
    """Buy-and-hold benchmark equity in dollars, aligned to each strategy bar (forward-filled closes)."""
    if strategy_equity.empty or "Equity" not in strategy_equity.columns:
        return []
    idx = strategy_equity.index.sort_values()
    eq = strategy_equity["Equity"].astype(float).reindex(idx)
    b_sorted = bench_close.astype(float).sort_index()
    if b_sorted.empty:
        return []
    aligned = b_sorted.reindex(b_sorted.index.union(idx)).sort_index().ffill().reindex(idx)
    valid = aligned.notna() & np.isfinite(aligned.to_numpy()) & (aligned > 0) & eq.notna() & np.isfinite(eq.to_numpy())
    if not bool(valid.any()):
        return []
    first_ts = aligned[valid].index[0]
    base_b = float(aligned.loc[first_ts])
    base_e = float(eq.loc[first_ts])
    if base_b <= 0 or not np.isfinite(base_b) or not np.isfinite(base_e):
        return []
    bench_equity = (aligned / base_b) * base_e
    bench_equity = bench_equity.where(np.isfinite(bench_equity.to_numpy()))
    out_df = pd.DataFrame({"Equity": bench_equity}, index=idx)
    out_df.index.name = strategy_equity.index.name or "Date"
    return equity_curve_to_records(out_df)


def _ticker_benchmark_close(bench_ticker: str, fin_ts_request_dict: dict[str, Any]) -> pd.Series:
    """Close series of an explicit benchmark ticker through the same provider routing as the strategy."""
    req = FinTsRequest.model_validate({**fin_ts_request_dict, "ticker_list": [bench_ticker]})
    df = build_fin_ts(req).df
    if df.empty or "Close" not in df.columns:
        return pd.Series(dtype=float)
    if isinstance(df.index, pd.MultiIndex):
        return df.xs(bench_ticker, level=0)["Close"].astype(float).sort_index()
    return df["Close"].astype(float).sort_index()


def _universe_benchmark_close(fin_ts: FinTsRequest) -> tuple[pd.Series, dict[str, Any]]:
    """Cap-weighted total-return level of the backtest's own members (stored bars + SEC shares)."""
    from shunya.data.timescale.benchmark import cap_weighted_benchmark

    return cap_weighted_benchmark(list(fin_ts.ticker_list), fin_ts.start_date, fin_ts.end_date)


def _benchmark_block(
    bench_close: pd.Series,
    strategy_equity: pd.DataFrame,
) -> dict[str, Any]:
    """Build benchmark correlation and optional buy-and-hold equity curve vs strategy bars."""
    bench_close = bench_close.dropna()
    if bench_close.empty:
        return {"error": "empty_benchmark_panel"}
    br = bench_close.pct_change().dropna().replace([np.inf, -np.inf], np.nan).dropna()
    if strategy_equity.empty or "Equity" not in strategy_equity.columns:
        return {"error": "no_strategy_equity"}
    eq = strategy_equity["Equity"].astype(float)
    sr = eq.pct_change().dropna().replace([np.inf, -np.inf], np.nan).dropna()
    joined = pd.DataFrame({"strat": sr, "bench": br}).dropna()
    cor: float | None
    if len(joined) >= 3:
        c = float(joined["strat"].corr(joined["bench"]))
        cor = c if np.isfinite(c) else None
    else:
        cor = None

    bench_tr_pct: float | None = (
        float((bench_close.iloc[-1] / bench_close.iloc[0] - 1.0) * 100.0)
        if len(bench_close) >= 2 and float(bench_close.iloc[0]) > 0
        else None
    )

    curve = _benchmark_equity_curve_records(strategy_equity, bench_close)

    out: dict[str, Any] = {
        "correlation": cor,
        "n_overlap": int(len(joined)),
        "benchmark_total_return_pct": bench_tr_pct,
    }
    if curve:
        out["benchmark_equity_curve"] = curve
    return out


def _benchmark_result(body: BacktestCreate, strategy_equity: pd.DataFrame) -> dict[str, Any]:
    """Explicit ``benchmark_ticker`` when set, else the cap-weighted universe benchmark."""
    if body.benchmark_ticker:
        close = _ticker_benchmark_close(body.benchmark_ticker, body.fin_ts.model_dump(mode="json"))
        meta: dict[str, Any] = {"kind": "ticker", "ticker": body.benchmark_ticker, "label": body.benchmark_ticker}
    else:
        close, stats = _universe_benchmark_close(body.fin_ts)
        meta = {
            "kind": "cap_weighted_universe",
            "label": f"Cap-weighted universe ({stats.get('n_members_with_shares', 0)}/{stats.get('n_members', 0)} with shares)",
            "coverage": stats,
        }
    return {**meta, **_benchmark_block(close, strategy_equity)}


def run_backtest_job(
    alpha_import_ref: str | None,
    source_code: str | None,
    finstrat_stored: dict[str, Any],
    body: BacktestCreate,
    *,
    engine: BacktestEngine | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve alpha, run the engine, apply tune filter, serialize, and attach optional benchmark block."""
    tun = get_effective_tunables()
    body = _backtest_fin_ts_auto_fundamentals(body, source_code)
    algo = resolve_alpha_for_backtest(alpha_import_ref, source_code)
    fts = build_fin_ts(body.fin_ts)
    fs_kw = _merge_finstrat(finstrat_stored, body.finstrat_override)
    fs = FinStrat(fts, algo, **fs_kw)
    bt_kw = body.finbt.model_dump(mode="json", exclude_none=True)
    eng = engine or _default_backtest_engine
    out = eng.run_backtest(fs, fts, finbt_kwargs=bt_kw)
    out = apply_tune_only_to_finbt_results(
        out, include_test=body.include_test_period_in_results
    )
    serialized = serialize_backtest_result(
        out,
        max_target_history=tun.max_target_history_points,
        max_group_exposure_history=tun.max_group_exposure_history_points,
        max_exposure_history=tun.max_exposure_history_points,
        max_trade_events=tun.max_trade_events,
    )
    try:
        serialized["benchmark"] = _benchmark_result(body, out["equity_curve"])
    except Exception as exc:  # noqa: BLE001
        serialized["benchmark"] = {"error": str(exc)}
    summary = result_summary_from_metrics(serialized["metrics"])
    return serialized, summary


def run_backtest_from_payload(
    request_dict: dict[str, Any],
    alpha_import_ref: str | None,
    source_code: str | None,
    finstrat_stored: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate stored request JSON as ``BacktestCreate`` then delegate to ``run_backtest_job``."""
    try:
        body = BacktestCreate.model_validate(request_dict)
    except ValidationError as exc:
        raise ValueError(f"invalid stored request: {exc}") from exc
    return run_backtest_job(alpha_import_ref, source_code, finstrat_stored, body)
