"""Date value types shared by data loaders, panels and decision helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Union

import pandas as pd

DateLike = Union[str, date, datetime, pd.Timestamp]
"""Anything :class:`pandas.Timestamp` accepts as a calendar date or instant."""


def to_session_date(x: DateLike) -> pd.Timestamp:
    """Parse ``x`` and normalize to midnight. A timezone on ``x`` is kept (no conversion)."""
    return pd.Timestamp(x).normalize()


@dataclass(frozen=True)
class DateRange:
    """Session-date window with ``start <= end``, validated once. Callers define end inclusivity."""

    start: pd.Timestamp
    end: pd.Timestamp

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", to_session_date(self.start))
        object.__setattr__(self, "end", to_session_date(self.end))
        if self.start > self.end:
            raise ValueError(f"DateRange start {self.start.date()} is after end {self.end.date()}")

    @classmethod
    def of(cls, start: DateLike, end: DateLike) -> DateRange:
        """Build from any :data:`DateLike` pair."""
        return cls(pd.Timestamp(start), pd.Timestamp(end))
