"""Response schemas for the live runner API (hosted ``/live`` and the local bridge)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from shunya.enums import BookStatus, ControlState, ExecutionMode, KillLevel, OrderSide, RunStatus, SleeveStatus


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
    finstrat_config: dict[str, Any]
    constraints: dict[str, Any]
    n_tickers: int
    lookback_days: int
    created_at: datetime


class AuditOut(BaseModel):
    """Kill / resume / sleeve audit row."""

    ts: datetime
    actor: str
    action: str
    detail: dict[str, Any]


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
    risk_config: dict[str, Any]
    hwm_equity: float | None = None
    last_equity: float | None = None
    sleeves: list[SleeveOut] | None = None


class SleevePatchOut(BaseModel):
    """Echo of the applied sleeve patch."""

    id: str
    weight: float | None = None
    status: SleeveStatus | None = None
    ramp_days: int | None = None


class RunOut(BaseModel):
    """One book's cycle for a session."""

    id: str
    book_id: str
    mode: ExecutionMode = ExecutionMode.OPEN
    session_date: date
    signal_date: date
    status: RunStatus
    error: str | None = None
    equity: float | None = None
    detail: dict[str, Any]
    created_at: datetime | None = None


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
    alpaca_id: str | None = None
    filled_qty: float
    filled_avg_price: float | None = None
    signal_price: float | None = Field(default=None, description="Price the order was sized on.")
    error: str | None = None


class RunDetailOut(RunOut):
    """Run with sleeve targets and orders."""

    targets: list[TargetOut]
    orders: list[OrderOut]


class TradeOut(BaseModel):
    """One fill from Alpaca; the order fields are empty for trades outside a run."""

    id: str
    filled_at: datetime
    symbol: str
    side: str
    qty: float
    price: float
    alpaca_order_id: str
    client_order_id: str | None = None
    run_id: str | None = None
    signal_price: float | None = None
    slippage_bps: float | None = Field(default=None, description="Cost against the signal price; positive is worse.")


class FillMismatchOut(BaseModel):
    """An order whose recorded quantity differs from Alpaca's fills."""

    client_order_id: str
    symbol: str
    recorded_qty: float
    alpaca_qty: float


class TradeLogOut(BaseModel):
    """Trade log, newest first, with the result of the check."""

    trades: list[TradeOut]
    mismatches: list[FillMismatchOut]


class KillOut(BaseModel):
    """Kill-switch outcome (hosted) plus how the bridge reached it."""

    model_config = ConfigDict(extra="allow")  # engage_kill adds step keys (flag_set, orders_cancelled, ...)

    route: str | None = None
    level: KillLevel | None = None
    hosted_error: str | None = None
    warning: str | None = None
    orders_cancelled: int | None = None
    positions_closed: int | None = None


class DeployOut(BaseModel):
    """Deployed version (and sleeve when attached)."""

    version_id: str
    n_tickers: int
    sleeve_id: str | None = None
