"""Response schemas for the live runner API (hosted ``/live`` and the local bridge)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict

from shunya.enums import BookStatus, ControlState, KillLevel, OrderSide, RunStatus, SleeveStatus


class IdOut(BaseModel):
    """Id of a created row."""

    id: str


class ResumeOut(BaseModel):
    """Control state after a resume."""

    state: ControlState


class VersionOut(BaseModel):
    """Strategy version metadata (no source)."""

    id: str
    name: str
    finstrat_config: Dict[str, Any]
    constraints: Dict[str, Any]
    n_tickers: int
    lookback_days: int
    created_at: datetime


class AuditOut(BaseModel):
    """Kill / resume / sleeve audit row."""

    ts: datetime
    actor: str
    action: str
    detail: Dict[str, Any]


class SleeveOut(BaseModel):
    """Sleeve with its strategy version's id and name."""

    id: str
    book_id: str
    version_id: str
    name: str
    weight: float
    status: SleeveStatus
    ramp_days: int
    runs_completed: int


class BookOut(BaseModel):
    """Book row (``sleeves`` only on the list route)."""

    id: str
    name: str
    status: BookStatus
    capital_fraction: float
    risk_config: Dict[str, Any]
    hwm_equity: Optional[float] = None
    last_equity: Optional[float] = None
    sleeves: Optional[List[SleeveOut]] = None


class SleevePatchOut(BaseModel):
    """Echo of the applied sleeve patch."""

    id: str
    weight: Optional[float] = None
    status: Optional[SleeveStatus] = None
    ramp_days: Optional[int] = None


class RunOut(BaseModel):
    """One book's cycle for a session."""

    id: str
    book_id: str
    session_date: date
    signal_date: date
    status: RunStatus
    error: Optional[str] = None
    equity: Optional[float] = None
    detail: Dict[str, Any]
    created_at: Optional[datetime] = None


class TargetOut(BaseModel):
    """Per-sleeve target for a run."""

    sleeve_id: str
    symbol: str
    target_usd: float
    target_shares: float
    prev_shares: float


class OrderOut(BaseModel):
    """Persisted broker order."""

    run_id: str
    client_order_id: str
    symbol: str
    side: OrderSide
    qty: int
    status: str
    alpaca_id: Optional[str] = None
    filled_qty: float
    filled_avg_price: Optional[float] = None
    error: Optional[str] = None


class RunDetailOut(RunOut):
    """Run with sleeve targets and orders."""

    targets: List[TargetOut]
    orders: List[OrderOut]


class KillOut(BaseModel):
    """Kill-switch outcome (hosted) plus how the bridge reached it."""

    model_config = ConfigDict(extra="allow")  # engage_kill adds step keys (flag_set, orders_cancelled, ...)

    route: Optional[str] = None
    level: Optional[KillLevel] = None
    hosted_error: Optional[str] = None
    warning: Optional[str] = None
    orders_cancelled: Optional[int] = None
    positions_closed: Optional[int] = None


class DeployOut(BaseModel):
    """Deployed version (and sleeve when attached)."""

    version_id: str
    n_tickers: int
    sleeve_id: Optional[str] = None
