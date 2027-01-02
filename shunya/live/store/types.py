"""Row dataclasses and mappers for the live Postgres store."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, TypedDict
from collections.abc import Mapping
from uuid import UUID

from sqlalchemy import literal
from sqlalchemy.dialects.postgresql import JSONB

from shunya.enums import BookStatus, ControlState, ExecutionMode, KillLevel, OrderSide, RunStatus, SleeveStatus


@dataclass(frozen=True)
class Control:
    """Kill-switch state (singleton row)."""

    state: ControlState
    level: KillLevel | None = None
    reason: str | None = None
    actor: str | None = None
    updated_at: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "state", ControlState(self.state))
        if self.level is not None:
            object.__setattr__(self, "level", KillLevel(self.level))

    @property
    def halted(self) -> bool:
        """True unless the switch is explicitly armed."""
        return self.state is not ControlState.ARMED


@dataclass(frozen=True)
class StrategyVersion:
    """Frozen alpha snapshot run by a sleeve."""

    id: str
    name: str
    alpha_source: str
    finstrat_config: dict[str, Any]
    tickers: list[str]
    lookback_days: int
    constraints: dict[str, Any] = field(default_factory=dict)

    @property
    def execution_mode(self) -> ExecutionMode:
        """Auction this strategy trades in, as declared by its FinStrat config."""
        return ExecutionMode(self.finstrat_config.get("execution_mode", ExecutionMode.OPEN))

    @property
    def long_only(self) -> bool:
        """Buy only. Snapshots from before shorting was supported do not say, and must not start to short."""
        return bool(self.finstrat_config.get("long_only", True))


@dataclass(frozen=True)
class Sleeve:
    """One strategy version's capital slot inside a book."""

    id: str
    book_id: str
    version: StrategyVersion
    weight: float
    status: SleeveStatus
    ramp_days: int
    runs_completed: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", SleeveStatus(self.status))


@dataclass(frozen=True)
class Book:
    """Set of sleeves traded in one Alpaca account."""

    id: str
    name: str
    status: BookStatus
    capital_fraction: float
    risk_config: dict[str, Any] = field(default_factory=dict)
    hwm_equity: float | None = None
    last_equity: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", BookStatus(self.status))


@dataclass(frozen=True)
class Run:
    """One book's trading cycle for one auction (``mode``) of ``session_date``."""

    id: str
    book_id: str
    session_date: date
    signal_date: date
    status: RunStatus
    error: str | None = None
    equity: float | None = None
    detail: dict[str, Any] = field(default_factory=dict)
    created_at: datetime | None = None
    mode: ExecutionMode = ExecutionMode.OPEN

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", RunStatus(self.status))
        object.__setattr__(self, "mode", ExecutionMode(self.mode))


@dataclass(frozen=True)
class OrderRow:
    """Persisted broker order for a run."""

    run_id: str
    client_order_id: str
    symbol: str
    side: OrderSide
    qty: int
    status: str  # Alpaca order status, stored verbatim
    alpaca_id: str | None = None
    filled_qty: float = 0.0
    filled_avg_price: float | None = None
    error: str | None = None
    signal_price: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "side", OrderSide(self.side))


class TradeRow(TypedDict):
    """``list_trades`` row: one fill with the order it belongs to (``None`` for trades outside a run)."""

    id: str
    filled_at: datetime
    symbol: str
    side: str
    qty: float
    price: float
    alpaca_order_id: str
    client_order_id: str | None
    run_id: str | None
    signal_price: float | None


class FillMismatch(TypedDict):
    """``fill_mismatches`` row: our recorded quantity against the sum of Alpaca's fills."""

    client_order_id: str
    symbol: str
    recorded_qty: float
    alpaca_qty: float


class VersionMeta(TypedDict):
    """``list_versions`` row (no alpha source)."""

    id: str
    name: str
    finstrat_config: dict[str, Any]
    constraints: dict[str, Any]
    n_tickers: int
    lookback_days: int
    created_at: datetime


class AuditRow(TypedDict):
    """``list_audit`` row."""

    ts: datetime
    actor: str
    action: str
    detail: dict[str, Any]


class Heartbeat(TypedDict, total=False):
    """``get_heartbeat`` row; empty before the first tick."""

    last_tick_at: datetime | None
    last_result: str | None


class SleeveTargetRow(TypedDict):
    """``list_sleeve_targets`` row."""

    sleeve_id: str
    symbol: str
    target_usd: float
    target_shares: float
    prev_shares: float


class SnapshotRow(TypedDict):
    """``list_snapshots`` row."""

    sleeve_id: str
    session_date: date
    market_value: float


def version_from_row(r: Mapping[str, Any]) -> StrategyVersion:
    """Map a joined sleeve/version SQL row to :class:`StrategyVersion`."""
    return StrategyVersion(
        id=str(r["v_id"]),
        name=r["v_name"],
        alpha_source=r["alpha_source"],
        finstrat_config=dict(r["finstrat_config"] or {}),
        tickers=list(r["tickers"]),
        lookback_days=int(r["lookback_days"]),
        constraints=dict(r["constraints"] or {}),
    )


def book_from_row(r: Mapping[str, Any]) -> Book:
    """Map a ``live_books`` row to :class:`Book`."""
    return Book(
        id=str(r["id"]),
        name=r["name"],
        status=r["status"],
        capital_fraction=float(r["capital_fraction"]),
        risk_config=dict(r["risk_config"] or {}),
        hwm_equity=r["hwm_equity"],
        last_equity=r["last_equity"],
    )


def run_from_row(r: Mapping[str, Any]) -> Run:
    """Map a ``live_runs`` row to :class:`Run`."""
    return Run(
        id=str(r["id"]),
        book_id=str(r["book_id"]),
        session_date=r["session_date"],
        signal_date=r["signal_date"],
        status=r["status"],
        error=r["error"],
        equity=r["equity"],
        detail=dict(r["detail"] or {}),
        created_at=r["created_at"],
        mode=r["mode"],
    )


def order_from_row(r: Mapping[str, Any]) -> OrderRow:
    """Map a ``live_orders`` row to :class:`OrderRow`."""
    return OrderRow(
        run_id=str(r["run_id"]),
        client_order_id=r["client_order_id"],
        symbol=r["symbol"],
        side=r["side"],
        qty=int(r["qty"]),
        status=r["status"],
        alpaca_id=r["alpaca_id"],
        filled_qty=float(r["filled_qty"]),
        filled_avg_price=r["filled_avg_price"],
        error=r["error"],
        signal_price=r["signal_price"],
    )


def as_uuid(v: str | UUID) -> UUID:
    """Ids arrive as strings from the runner and API."""
    return v if isinstance(v, UUID) else UUID(str(v))


def merge_jsonb(col: Any, patch: Mapping[str, Any]) -> Any:
    """``col || patch`` for a JSONB column."""
    return col.op("||")(literal(dict(patch), JSONB))
