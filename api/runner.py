"""Run backtests through the FinBT engine and serialize results."""
from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from pydantic import ValidationError

from shunya.adapters.finbt_engine import FinBTBacktestEngine
from shunya.algorithm.backtest_analytics import compute_ff_single_factor
from shunya.algorithm.finstrat import FinStrat
from shunya.algorithm.inline_alpha import resolve_alpha_from_source
from shunya.data.market_data.settings import market_data_settings
from shunya.data.timescale.factors import load_factors
from shunya.data.timescale.liquidity import monthly_members
from shunya.db.engine import connect
from shunya.enums import ExecutionMode
from shunya.ports.backtest_engine import BacktestEngine
from shunya.run_info import run_environment

from api.fin_ts_factory import build_fin_ts
from api.backtest_windows import BACKTEST_TEST_START
from api.schemas import BacktestCreate, FinTsRequest
from api.serializer import (
    equity_curve_to_records,
    result_summary_from_metrics,
    serialize_backtest_result,
)
from api.tunable_config import get_effective_tunables
from shunya.ml.spec import ModelSpec
from shunya.schemas import finstrat_params

if TYPE_CHECKING:
    from shunya.ml.model import Model

_FUN_IN_ALPHA_SOURCE = re.compile(r"\b(?:ctx\.)?fun\.")

_default_backtest_engine: BacktestEngine = FinBTBacktestEngine()


def _backtest_fin_ts_auto_fundamentals(body: BacktestCreate, source_code: str) -> BacktestCreate:
    """
    When inline alpha references ``fun.*`` / ``ctx.fun.*`` but the request left fundamentals
    off, attach quarterly/statement fundamentals so :class:`~shunya.algorithm.alpha_context.AlphaContext`
    exposes those columns.
    """
    if _FUN_IN_ALPHA_SOURCE.search(source_code) is None:
        return body
    ft = body.fin_ts
    if ft.attach_fundamentals or ft.attach_fundamentals_annual:
        return body
    return body.model_copy(
        update={"fin_ts": ft.model_copy(update={"attach_fundamentals": True})}
    )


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
    req = FinTsRequest.model_validate({
            **fin_ts_request_dict,
            "ticker_list": [bench_ticker],
            "execution_mode": "open",  # official closes, whatever bars the signal uses
            "feature_mode": "ohlcv_only",
            "attach_fundamentals": False,
        })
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


def _factor_block(equity: pd.DataFrame) -> dict[str, Any]:
    """Single-factor regressions on the stored Fama-French factors."""
    if equity.empty:
        return {"factors": {}, "error": "empty_equity"}
    return compute_ff_single_factor(equity, load_factors(equity.index[0].date(), equity.index[-1].date()))


def _benchmark_block(
    bench_close: pd.Series,
    strategy_equity: pd.DataFrame,
) -> dict[str, Any]:
    """Benchmark return, correlation and buy-and-hold curve over the strategy's reported bars.

    The benchmark is close-to-close total return on the strategy's own dates (a missing close carries the
    last one), so warm-up and hidden test bars never enter the comparison.
    """
    if strategy_equity.empty or "Equity" not in strategy_equity.columns:
        return {"error": "no_strategy_equity"}
    eq = strategy_equity["Equity"].astype(float).sort_index()
    bench_close = bench_close.dropna().sort_index()
    bench_close = bench_close.reindex(bench_close.index.union(eq.index)).ffill().reindex(eq.index).dropna()
    if bench_close.empty:
        return {"error": "empty_benchmark_panel"}
    br = bench_close.pct_change().dropna().replace([np.inf, -np.inf], np.nan).dropna()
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
    if bench_tr_pct is not None:
        out["excess_return_pct"] = float((eq.iloc[-1] / eq.loc[bench_close.index[0]] - 1.0) * 100.0) - bench_tr_pct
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
        if not stats.get("n_members_with_shares"):
            return {**meta, "error": "no member has SEC shares outstanding; load them with ingest-companyfacts or set benchmark_ticker"}
    return {**meta, **_benchmark_block(close, strategy_equity)}


def _tier_membership(body: BacktestCreate, mode: ExecutionMode) -> pd.DataFrame:
    """Members of the request's tier per month."""
    assert body.tier is not None
    if mode is ExecutionMode.CLOSE:
        raise ValueError('a tier needs "execution_mode": "open": pre-close bars are stored for few stocks only')
    with connect() as conn:
        members = monthly_members(
            conn,
            date.fromisoformat(body.fin_ts.start_date),
            date.fromisoformat(body.fin_ts.end_date),
            body.tier,
            feed=market_data_settings().stored_feed,
        )
    if members.empty:
        raise ValueError(f"no stored bars to pick the {body.tier.value} members from; run ingest-bars first")
    return members


def _model_window(body: BacktestCreate) -> BacktestCreate:
    """A hidden test period is not even loaded, so nothing about it can reach a model or its report."""
    if body.include_test_period_in_results or body.fin_ts.end_date <= BACKTEST_TEST_START:
        return body
    return body.model_copy(update={"fin_ts": body.fin_ts.model_copy(update={"end_date": BACKTEST_TEST_START})})


def _model_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Headline numbers of a training report."""
    return {k: report[k] for k in ("ic", "ic_t", "accuracy", "test_loss", "valid_loss")} | {
        "parameters": report["architecture"]["parameters"],
        "equal_weight_sharpe": report["equal_weight"]["sharpe_ratio"],
    }


def run_backtest_job(
    source_code: str,
    finstrat_stored: dict[str, Any],
    body: BacktestCreate,
    *,
    engine: BacktestEngine | None = None,
    model: Model | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve alpha, run the engine, hide the test period, serialize, and attach optional benchmark block.

    A ``model`` takes the place of the source code: it trains itself when the strategy asks for its scores.
    """
    tun = get_effective_tunables()
    body = _backtest_fin_ts_auto_fundamentals(body, source_code)
    algo = model or resolve_alpha_from_source(source_code)
    if model is not None:
        body = _model_window(body)
    params = finstrat_params(finstrat_stored, body.finstrat_override)
    # The strategy declares its execution mode; the panel follows.
    body = body.model_copy(update={"fin_ts": body.fin_ts.model_copy(update={"execution_mode": params.execution_mode})})
    members = None
    if body.tier is not None:
        members = _tier_membership(body, params.execution_mode)
        body = body.model_copy(update={"fin_ts": body.fin_ts.model_copy(update={"ticker_list": list(members.columns)})})
    fts = build_fin_ts(body.fin_ts)
    fs = FinStrat(fts, algo, params, members=members)
    eng = engine or _default_backtest_engine
    out = eng.run_backtest(
        fs,
        fts,
        config=body.finbt,
        start=body.report_start.isoformat() if body.report_start else None,
        end=None if body.include_test_period_in_results else BACKTEST_TEST_START,
    )
    out["ff_single_factor"] = _factor_block(out["equity_curve"])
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
    serialized["environment"] = run_environment(params.execution_mode)
    summary = result_summary_from_metrics(serialized["metrics"])
    if "excess_return_pct" in serialized["benchmark"]:
        summary["excess_return_pct"] = serialized["benchmark"]["excess_return_pct"]
    if model is not None and model.report is not None:
        serialized["training"] = model.report
        summary |= _model_summary(model.report)
    return serialized, summary


def run_backtest_from_payload(
    request_dict: dict[str, Any],
    source_code: str,
    finstrat_stored: dict[str, Any],
    *,
    model: dict[str, Any] | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate the stored request, build the model if the job trains one, and run it."""
    try:
        body = BacktestCreate.model_validate(request_dict)
    except ValidationError as exc:
        raise ValueError(f"invalid stored request: {exc}") from exc
    if model is None:
        return run_backtest_job(source_code, finstrat_stored, body)
    trained = ModelSpec.model_validate(model).build()
    if log is not None:
        trained.log = log
    return run_backtest_job(source_code, finstrat_stored, body, model=trained)
