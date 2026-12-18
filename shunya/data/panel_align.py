"""Pure panel alignment (common calendar, ticker survival) and QA diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..utils import indicators as _indicators


@dataclass(frozen=True)
class PanelAlignReport:
    """Result of :meth:`finTs.align_universe`: common trading calendar and ticker survival."""

    calendar: pd.DatetimeIndex
    kept_tickers: Tuple[str, ...]
    dropped_tickers: Tuple[str, ...]
    drop_reasons: Tuple[Tuple[str, str], ...]  # (ticker, reason)

    def as_dict(self) -> Dict[str, Union[List[str], Dict[str, str], int, None]]:
        """Serialize calendar bounds, kept/dropped tickers, and drop reasons for APIs."""
        nb = int(len(self.calendar))
        return {
            "calendar_start": str(self.calendar.min()) if nb else None,
            "calendar_end": str(self.calendar.max()) if nb else None,
            "n_days": nb,
            "n_bars": nb,
            "kept_tickers": list(self.kept_tickers),
            "dropped_tickers": list(self.dropped_tickers),
            "drop_reasons": dict(self.drop_reasons),
        }


@dataclass(frozen=True)
class PanelQADiagnostics:
    """Panel QA counters from :func:`qa_diagnostics`."""

    duplicate_rows: int
    missing_ticker_dates: int
    stale_days_from_last_date: int
    invalid_ohlcv_rows: int
    warnings: Tuple[str, ...]

    def as_dict(self) -> Dict[str, Union[int, List[str]]]:
        """Export duplicate/missing/stale/invalid OHLCV counts and warning strings."""
        return {
            "duplicate_rows": self.duplicate_rows,
            "missing_ticker_dates": self.missing_ticker_dates,
            "stale_days_from_last_date": self.stale_days_from_last_date,
            "invalid_ohlcv_rows": self.invalid_ohlcv_rows,
            "warnings": list(self.warnings),
        }


def _dates_in(sub: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp) -> set:
    idx = pd.DatetimeIndex(pd.to_datetime(sub.index))
    return set(idx[(idx >= t0) & (idx <= t1)])


def _first_defect(sub: pd.DataFrame, calendar: pd.DatetimeIndex, req: Sequence[str]) -> Optional[str]:
    """Reason for the earliest calendar date where ``sub`` is missing, duplicated or non-finite in ``req``."""
    on_cal = sub[sub.index.isin(calendar)]
    # (date, priority, reason): at one date a missing row wins over a duplicate, which wins over NaN.
    defects = [(d, 0, f"missing row for date {d!s}") for d in calendar.difference(on_cal.index)]
    dup = on_cal.index.duplicated(keep=False)
    defects += [(d, 1, "duplicate index row") for d in on_cal.index[dup]]
    single = on_cal[~dup]
    finite = np.isfinite(single[list(req)].to_numpy(dtype=float)).all(axis=1)
    defects += [(d, 2, "non-finite required column value") for d in single.index[~finite]]
    return min(defects)[2] if defects else None


def align_panel(
    df: pd.DataFrame,
    tickers: Sequence[str],
    required_columns: Sequence[str],
    *,
    t0: pd.Timestamp,
    t1: pd.Timestamp,
    reference_ticker: Optional[str] = None,
    on_bad_ticker: Literal["drop", "raise"] = "drop",
) -> Tuple[pd.DataFrame, PanelAlignReport]:
    """
    Keep tickers with finite ``required_columns`` on every date of the common calendar
    (intersection of each ticker's dates in ``[t0, t1]``, optionally clipped to
    ``reference_ticker``'s dates). Returns the reindexed ``(Ticker, Date)`` frame and the report.
    """
    if not isinstance(df.index, pd.MultiIndex):
        raise ValueError("align_universe requires MultiIndex (Ticker, Date) data.")
    if tuple(df.index.names) != ("Ticker", "Date"):
        raise ValueError(f"Expected index names ('Ticker', 'Date'), got {tuple(df.index.names)!r}")
    req = list(required_columns)
    missing_cols = [c for c in req if c not in df.columns]
    if missing_cols:
        raise KeyError(f"required_columns missing from dataframe: {missing_cols}")

    level_tickers = set(df.index.get_level_values(0))
    candidates = [t for t in tickers if t in level_tickers]
    subs = {t: df.xs(t, level="Ticker").sort_index() for t in candidates}
    ref_dates: Optional[set] = None
    if reference_ticker is not None:
        if reference_ticker not in level_tickers:
            raise KeyError(f"reference_ticker {reference_ticker!r} not in panel index")
        ref_dates = _dates_in(df.xs(reference_ticker, level="Ticker"), t0, t1)

    if not candidates:
        empty = pd.DatetimeIndex([])
        return df.iloc[0:0], PanelAlignReport(empty, (), (), ())
    date_sets = [_dates_in(subs[t], t0, t1) & ref_dates if ref_dates is not None else _dates_in(subs[t], t0, t1)
                 for t in candidates]
    calendar = pd.DatetimeIndex(sorted(set.intersection(*date_sets)))
    if len(calendar) == 0:
        raise ValueError("Empty calendar after intersecting ticker date sets; widen dates or tickers.")

    kept: List[str] = []
    reasons: List[Tuple[str, str]] = []
    for t in candidates:
        reason = _first_defect(subs[t], calendar, req)
        if reason is None:
            kept.append(t)
        else:
            reasons.append((t, reason))
    dropped = [t for t, _ in reasons]
    if on_bad_ticker == "raise" and dropped:
        msg = "; ".join(f"{t}: {r}" for t, r in reasons)
        raise ValueError(f"align_universe: bad tickers with on_bad_ticker='raise': {msg}")
    if len(kept) < 2:
        raise ValueError(f"Need at least two tickers after alignment; kept={kept}, dropped={dropped}")

    # Kept tickers have no duplicates on the calendar; off-calendar ones would still break reindex.
    src = df[df.index.get_level_values(0).isin(kept)]
    src = src[~src.index.duplicated()]
    aligned = src.reindex(pd.MultiIndex.from_product([kept, calendar], names=["Ticker", "Date"]))
    na_block = aligned[req].isna().any(axis=1)
    if bool(na_block.any()):
        raise ValueError(f"align_universe: unexpected NaNs after reindex at {aligned.index[na_block].tolist()[:5]!r}")
    return aligned.sort_index(), PanelAlignReport(calendar, tuple(kept), tuple(dropped), tuple(reasons))


def _all_nan_warnings(df: pd.DataFrame, limit: int = 8) -> List[str]:
    """Engineered feature columns that are entirely NaN (per ticker for panels), capped at ``limit``."""
    out: List[str] = []
    for col in _indicators.ENGINEERED_FEATURES:
        if col not in df.columns:
            continue
        if isinstance(df.index, pd.MultiIndex):
            for t in df.index.get_level_values(0).unique():
                s = df.xs(t, level=0)[col]
                if len(s) and bool(s.isna().all()):
                    out.append(f"engineered_all_nan ticker={t!r} column={col!r}")
        elif len(df[col]) and bool(df[col].isna().all()):
            out.append(f"engineered_all_nan column={col!r}")
        if len(out) >= limit:
            break
    return out[:limit]


def qa_diagnostics(df: pd.DataFrame, *, as_of: Optional[pd.Timestamp] = None, max_stale_days: int = 7) -> PanelQADiagnostics:
    """Duplicate / missing / stale / invalid-OHLCV counters and warnings for a non-empty panel."""
    duplicate_rows = int(df.index.duplicated().sum())
    if isinstance(df.index, pd.MultiIndex):
        raw_dates = pd.DatetimeIndex(pd.to_datetime(df.index.get_level_values("Date")))
        expected = df.index.get_level_values("Ticker").nunique() * raw_dates.normalize().nunique()
        missing_ticker_dates = max(expected - len(df.index), 0)
    else:
        raw_dates = pd.DatetimeIndex(pd.to_datetime(df.index))
        missing_ticker_dates = 0
    last_ts = pd.Timestamp(raw_dates.max())
    ref = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    stale_days = max(0, int((ref.normalize() - last_ts.normalize()).days))

    invalid_ohlcv_rows = 0
    required = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
    if required:
        chk = df[required]
        bad = (~np.isfinite(chk.to_numpy(dtype=float))).any(axis=1)
        if "Volume" in chk.columns:
            bad |= chk["Volume"].to_numpy(dtype=float) < 0
        if "High" in chk.columns and "Low" in chk.columns:
            bad |= chk["High"].to_numpy(dtype=float) < chk["Low"].to_numpy(dtype=float)
        invalid_ohlcv_rows = int(bad.sum())

    warnings: List[str] = []
    if duplicate_rows > 0:
        warnings.append(f"duplicate_rows={duplicate_rows}")
    if missing_ticker_dates > 0:
        warnings.append(f"missing_ticker_dates={missing_ticker_dates}")
    if (ref - last_ts) > pd.Timedelta(days=max_stale_days):
        warnings.append(f"stale_days_exceeds_limit ref_minus_last={ref - last_ts} limit_days={max_stale_days}")
    if invalid_ohlcv_rows > 0:
        warnings.append(f"invalid_ohlcv_rows={invalid_ohlcv_rows}")
    warnings += _all_nan_warnings(df)
    return PanelQADiagnostics(duplicate_rows, missing_ticker_dates, stale_days, invalid_ohlcv_rows, tuple(warnings))
