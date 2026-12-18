"""
Daily-bar index policy and US-equities trading calendar.

Shunya runs on daily bars only (one bar per trading session, labelled at midnight in the
policy timezone). Weekly/monthly views are resampled from daily bars by their callers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd

DailyAnchor = Literal["timezone", "utc"]
US_EQUITIES_SESSION_SECONDS = 6.5 * 60.0 * 60.0


@dataclass(frozen=True)
class BarIndexPolicy:
    """
    How provider timestamps are converted before panels are built.

    Default targets **America/New_York** (US equities session clock). Providers
    emit UTC-aware instants; converting to this zone before normalizing to midnight
    keeps session labels stable across DST.

    **Naive input:** if the index has no timezone, timestamps are treated as wall-clock
    values already in ``timezone`` (useful for tests and pre-localized CSVs).

    For migration from older Shunya (always UTC-naive indices), use
    ``BarIndexPolicy(timezone=\"UTC\", daily_anchor=\"utc\")``.
    """

    timezone: str = "America/New_York"
    naive: bool = True
    daily_anchor: DailyAnchor = "timezone"

    def __post_init__(self) -> None:
        try:
            ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, TypeError) as exc:
            raise ValueError(
                f"BarIndexPolicy.timezone must be a valid IANA name, got {self.timezone!r}"
            ) from exc
        if self.daily_anchor not in ("timezone", "utc"):
            raise ValueError(
                f"BarIndexPolicy.daily_anchor must be 'timezone' or 'utc', got {self.daily_anchor!r}"
            )


def default_bar_index_policy() -> BarIndexPolicy:
    """Default: NY session clock, naive index, daily bars anchored to that zone."""
    return BarIndexPolicy()


def _maybe_strip_tz(idx: pd.DatetimeIndex, *, naive: bool) -> pd.DatetimeIndex:
    if not naive or idx.tz is None:
        return idx
    return idx.tz_localize(None)


def _normalize_history_index_core(idx: pd.DatetimeIndex, policy: BarIndexPolicy) -> pd.DatetimeIndex:
    if idx.tz is not None:
        idx = idx.tz_convert("UTC" if policy.daily_anchor == "utc" else policy.timezone)
    # Naive wall clock: interpret as already in ``policy.timezone``.
    return _maybe_strip_tz(idx.normalize(), naive=policy.naive)


def _to_policy_zone(ts: pd.Timestamp, policy: BarIndexPolicy) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        return t.tz_localize(policy.timezone)
    return t.tz_convert(policy.timezone)


def _from_policy_zone(ts: pd.Timestamp, policy: BarIndexPolicy) -> pd.Timestamp:
    if policy.naive:
        return pd.Timestamp(ts.tz_localize(None))
    return pd.Timestamp(ts)


def build_trading_calendar(
    start: pd.Timestamp | str,
    end: pd.Timestamp | str,
    *,
    policy: BarIndexPolicy | None = None,
) -> pd.DatetimeIndex:
    """Business-day (Mon-Fri) calendar for ``[start, end]`` at midnight in the policy timezone."""
    pol = policy if policy is not None else default_bar_index_policy()
    s_loc = _to_policy_zone(pd.Timestamp(start), pol)
    e_loc = _to_policy_zone(pd.Timestamp(end), pol)
    if s_loc > e_loc:
        return pd.DatetimeIndex([], name="Date")

    bdays = pd.date_range(s_loc.normalize(), e_loc.normalize(), freq="B", tz=pol.timezone)
    if len(bdays) == 0:
        return pd.DatetimeIndex([], name="Date")
    out = pd.DatetimeIndex([_from_policy_zone(d.normalize(), pol) for d in bdays], name="Date")
    return out.sort_values()


def timestamp_is_on_trading_grid(
    ts: pd.Timestamp | str,
    *,
    policy: BarIndexPolicy | None = None,
) -> bool:
    """True when ``ts`` is a weekday at midnight in the policy timezone."""
    pol = policy if policy is not None else default_bar_index_policy()
    t = _to_policy_zone(pd.Timestamp(ts), pol)
    if t.weekday() >= 5:
        return False
    return bool(t.hour == 0 and t.minute == 0 and t.second == 0 and t.microsecond == 0)


def trading_time_distance(
    start: pd.Timestamp | str,
    end: pd.Timestamp | str,
    *,
    policy: BarIndexPolicy | None = None,
) -> tuple[int, float]:
    """
    Return ``(bar_steps, trading_seconds)`` between two bar timestamps.

    Both timestamps must lie on the trading calendar; each session counts
    :data:`US_EQUITIES_SESSION_SECONDS`.
    """
    pol = policy if policy is not None else default_bar_index_policy()
    t0 = pd.Timestamp(start)
    t1 = pd.Timestamp(end)
    sign = 1
    if t1 < t0:
        t0, t1 = t1, t0
        sign = -1
    cal = build_trading_calendar(t0, t1, policy=pol)
    pos0 = int(cal.searchsorted(t0, side="left"))
    pos1 = int(cal.searchsorted(t1, side="left"))
    if pos0 >= len(cal) or cal[pos0] != t0:
        raise ValueError(f"start timestamp {t0!s} is not on trading grid")
    if pos1 >= len(cal) or cal[pos1] != t1:
        raise ValueError(f"end timestamp {t1!s} is not on trading grid")
    bars = (pos1 - pos0) * sign
    seconds = float(abs(pos1 - pos0) * US_EQUITIES_SESSION_SECONDS)
    return bars, float(sign) * seconds


def normalize_history_index(
    df: pd.DataFrame,
    *,
    policy: BarIndexPolicy | None = None,
) -> pd.DataFrame:
    """
    Normalize provider output index to daily session labels under :class:`BarIndexPolicy`.

    Converts tz-aware indices to ``policy.timezone`` (or UTC when ``daily_anchor='utc'``),
    normalizes to midnight and optionally strips to naive. Naive indices are treated as
    wall-clock values in ``policy.timezone``.
    """
    pol = policy if policy is not None else default_bar_index_policy()
    if df.empty:
        out = df.copy()
        out.index.name = "Date"
        return out
    idx = pd.DatetimeIndex(pd.to_datetime(df.index))
    out = df.copy()
    out.index = _normalize_history_index_core(idx, pol)
    out.index.name = "Date"
    return out.sort_index()
