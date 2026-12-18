"""Postgres persistence for the live daily runner (``live_*`` tables)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Mapping, Optional, Sequence
from uuid import UUID

from sqlalchemy import Integer, and_, delete, func, literal, or_, select, update
from sqlalchemy.dialects.postgresql import JSONB, insert

from shunya.db.engine import connect, database_url
from shunya.db.models import (
    LiveAudit,
    LiveBook,
    LiveControl,
    LiveHeartbeat,
    LiveOrder,
    LiveRun,
    LiveSleeve,
    LiveSleevePosition,
    LiveSleeveSnapshot,
    LiveSleeveTarget,
    LiveStrategyVersion as V,
)
from shunya.enums import BookStatus, ControlState, KillLevel, OrderSide, RunStatus, SleeveStatus

@dataclass(frozen=True)
class Control:
    """Kill-switch state (singleton row)."""

    state: ControlState
    level: Optional[KillLevel] = None
    reason: Optional[str] = None
    actor: Optional[str] = None
    updated_at: Optional[datetime] = None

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
    finstrat_config: Dict[str, Any]
    tickers: List[str]
    lookback_days: int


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
    risk_config: Dict[str, Any] = field(default_factory=dict)
    hwm_equity: Optional[float] = None
    last_equity: Optional[float] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", BookStatus(self.status))


@dataclass(frozen=True)
class Run:
    """One book's trading cycle for one session date."""

    id: str
    book_id: str
    session_date: date
    signal_date: date
    status: RunStatus
    error: Optional[str] = None
    equity: Optional[float] = None
    detail: Dict[str, Any] = field(default_factory=dict)
    created_at: Optional[datetime] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", RunStatus(self.status))


@dataclass(frozen=True)
class OrderRow:
    """Persisted broker order for a run."""

    run_id: str
    client_order_id: str
    symbol: str
    side: OrderSide
    qty: int
    status: str  # Alpaca order status, stored verbatim
    alpaca_id: Optional[str] = None
    filled_qty: float = 0.0
    filled_avg_price: Optional[float] = None
    error: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "side", OrderSide(self.side))


def _version(r: Mapping[str, Any]) -> StrategyVersion:
    return StrategyVersion(
        id=str(r["v_id"]),
        name=r["v_name"],
        alpha_source=r["alpha_source"],
        finstrat_config=dict(r["finstrat_config"] or {}),
        tickers=list(r["tickers"]),
        lookback_days=int(r["lookback_days"]),
    )


def _book(r: Mapping[str, Any]) -> Book:
    return Book(
        id=str(r["id"]),
        name=r["name"],
        status=r["status"],
        capital_fraction=float(r["capital_fraction"]),
        risk_config=dict(r["risk_config"] or {}),
        hwm_equity=r["hwm_equity"],
        last_equity=r["last_equity"],
    )


def _run(r: Mapping[str, Any]) -> Run:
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
    )


def _order(r: Mapping[str, Any]) -> OrderRow:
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
    )


def _uuid(v: str | UUID) -> UUID:
    """Ids arrive as strings from the runner and API."""
    return v if isinstance(v, UUID) else UUID(str(v))


def _merge(col: Any, patch: Mapping[str, Any]) -> Any:
    """``col || patch`` for a JSONB column."""
    return col.op("||")(literal(dict(patch), JSONB))


_SLEEVE_SELECT = select(
    LiveSleeve.id,
    LiveSleeve.book_id,
    LiveSleeve.weight,
    LiveSleeve.status,
    LiveSleeve.ramp_days,
    LiveSleeve.runs_completed,
    V.id.label("v_id"),
    V.name.label("v_name"),
    V.alpha_source,
    V.finstrat_config,
    V.tickers,
    V.lookback_days,
).join(V, V.id == LiveSleeve.version_id)


class PostgresLiveStore:
    """One short transaction per call on the shared engine (daily cadence)."""

    def __init__(self, dsn: str | None = None) -> None:
        self._dsn = dsn or database_url()

    def _execute(self, stmt: Any, params: Any = None) -> List[Any]:
        """Run ``stmt`` in its own transaction; rows as mappings (empty for statements without rows)."""
        with connect(self._dsn) as conn:
            res = conn.execute(stmt, params)
            return list(res.mappings()) if res.returns_rows else []

    def _first(self, stmt: Any) -> Optional[Any]:
        """First row of ``stmt`` as a mapping, or ``None``."""
        rows = self._execute(stmt)
        return rows[0] if rows else None

    # --- control / audit / heartbeat -------------------------------------------------

    def get_control(self) -> Control:
        """Read the kill-switch row."""
        C = LiveControl
        r = self._first(select(C.state, C.level, C.reason, C.actor, C.updated_at).where(C.id == 1))
        if r is None:
            return Control(state=ControlState.HALTED, reason="live_control row missing")
        return Control(**r)

    def set_control(self, *, state: ControlState, level: Optional[KillLevel], reason: Optional[str], actor: str) -> None:
        """Upsert the kill-switch row."""
        stmt = insert(LiveControl).values(id=1, state=state, level=level, reason=reason, actor=actor, updated_at=func.now())
        self._execute(
            stmt.on_conflict_do_update(
                index_elements=[LiveControl.id],
                set_={c: stmt.excluded[c] for c in ("state", "level", "reason", "actor")} | {"updated_at": func.now()},
            )
        )

    def audit(self, actor: str, action: str, detail: Mapping[str, Any] | None = None) -> None:
        """Append an audit row."""
        self._execute(insert(LiveAudit).values(actor=actor, action=action, detail=dict(detail or {})))

    def list_audit(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Most recent audit rows first."""
        A = LiveAudit
        return [dict(r) for r in self._execute(select(A.ts, A.actor, A.action, A.detail).order_by(A.id.desc()).limit(limit))]

    def write_heartbeat(self, result: str) -> None:
        """Record the latest tick time and outcome."""
        self._execute(
            update(LiveHeartbeat).where(LiveHeartbeat.id == 1).values(last_tick_at=func.now(), last_result=result)
        )

    def get_heartbeat(self) -> Dict[str, Any]:
        """Latest tick time and outcome."""
        H = LiveHeartbeat
        return dict(self._first(select(H.last_tick_at, H.last_result).where(H.id == 1)) or {})

    # --- strategy versions / books / sleeves -----------------------------------------

    def create_version(
        self,
        *,
        name: str,
        alpha_source: str,
        finstrat_config: Mapping[str, Any],
        tickers: Sequence[str],
        lookback_days: int,
    ) -> str:
        """Insert a frozen strategy snapshot; return its id."""
        stmt = insert(V).values(
            name=name,
            alpha_source=alpha_source,
            finstrat_config=dict(finstrat_config),
            tickers=list(tickers),
            lookback_days=lookback_days,
        )
        return str(self._execute(stmt.returning(V.id))[0]["id"])

    def list_versions(self) -> List[Dict[str, Any]]:
        """Version metadata (no source) newest first."""
        stmt = select(
            V.id, V.name, V.finstrat_config, func.cardinality(V.tickers).label("n_tickers"), V.lookback_days, V.created_at
        ).order_by(V.created_at.desc())
        return [dict(r, id=str(r["id"])) for r in self._execute(stmt)]

    def create_book(
        self, *, name: str, capital_fraction: float, risk_config: Mapping[str, Any], status: BookStatus = BookStatus.ACTIVE
    ) -> str:
        """Insert a book; return its id."""
        stmt = insert(LiveBook).values(
            name=name, capital_fraction=capital_fraction, risk_config=dict(risk_config), status=status
        )
        return str(self._execute(stmt.returning(LiveBook.id))[0]["id"])

    def update_book(self, book_id: str, **fields: Any) -> None:
        """Patch ``status``, ``capital_fraction``, ``risk_config``, ``name``."""
        allowed = {"status", "capital_fraction", "risk_config", "name"}
        values = {k: v for k, v in fields.items() if k in allowed and v is not None}
        if values:
            self._execute(
                update(LiveBook).where(LiveBook.id == _uuid(book_id)).values(**values, updated_at=func.now())
            )

    def update_book_equity(self, book_id: str, *, equity: float, hwm: float) -> None:
        """Store latest equity and high-water mark."""
        self._execute(
            update(LiveBook)
            .where(LiveBook.id == _uuid(book_id))
            .values(last_equity=equity, hwm_equity=hwm, updated_at=func.now())
        )

    def list_books(self, *, active_only: bool = False) -> List[Book]:
        """All books (or only active)."""
        stmt = select(LiveBook.__table__).order_by(LiveBook.created_at)
        if active_only:
            stmt = stmt.where(LiveBook.status == BookStatus.ACTIVE)
        return [_book(r) for r in self._execute(stmt)]

    def get_book(self, book_id: str) -> Optional[Book]:
        """One book or ``None``."""
        r = self._first(select(LiveBook.__table__).where(LiveBook.id == _uuid(book_id)))
        return _book(r) if r else None

    def create_sleeve(self, *, book_id: str, version_id: str, weight: float, ramp_days: int = 1) -> str:
        """Attach a strategy version to a book; return sleeve id."""
        stmt = insert(LiveSleeve).values(
            book_id=_uuid(book_id), version_id=_uuid(version_id), weight=weight, ramp_days=ramp_days
        )
        return str(self._execute(stmt.returning(LiveSleeve.id))[0]["id"])

    def update_sleeve(self, sleeve_id: str, **fields: Any) -> None:
        """Patch ``weight``, ``status``, ``ramp_days``."""
        allowed = {"weight", "status", "ramp_days"}
        values = {k: v for k, v in fields.items() if k in allowed and v is not None}
        if values:
            self._execute(
                update(LiveSleeve).where(LiveSleeve.id == _uuid(sleeve_id)).values(**values, updated_at=func.now())
            )

    def increment_sleeve_runs(self, sleeve_ids: Sequence[str]) -> None:
        """Bump ramp counters after a submitted run."""
        if not sleeve_ids:
            return
        self._execute(
            update(LiveSleeve)
            .where(LiveSleeve.id.in_([_uuid(s) for s in sleeve_ids]))
            .values(runs_completed=LiveSleeve.runs_completed + 1)
        )

    def list_sleeves(self, book_id: str) -> List[Sleeve]:
        """Sleeves of a book (excluding retired)."""
        stmt = _SLEEVE_SELECT.where(
            LiveSleeve.book_id == _uuid(book_id), LiveSleeve.status != SleeveStatus.RETIRED
        ).order_by(LiveSleeve.created_at)
        return [
            Sleeve(
                id=str(r["id"]),
                book_id=str(r["book_id"]),
                version=_version(r),
                weight=float(r["weight"]),
                status=r["status"],
                ramp_days=int(r["ramp_days"]),
                runs_completed=int(r["runs_completed"]),
            )
            for r in self._execute(stmt)
        ]

    # --- runs ---------------------------------------------------------------------------

    def claim_run(self, *, book_id: str, session_date: date, signal_date: date) -> Optional[str]:
        """Insert a ``running`` row; ``None`` when this book/session is already claimed.

        A ``failed`` run is re-claimed (max 3 attempts), as is a ``running`` row untouched for
        30 minutes (crashed process). Re-submission is safe: deltas net out working orders and
        client order ids are deterministic per book/session/symbol.
        """
        R = LiveRun
        attempts = func.coalesce(R.detail["attempts"].astext.cast(Integer), 1)
        stmt = insert(R).values(
            book_id=_uuid(book_id),
            session_date=session_date,
            signal_date=signal_date,
            status=RunStatus.RUNNING,
            detail={"attempts": 1},
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=[R.book_id, R.session_date],
            set_={
                "status": RunStatus.RUNNING,
                "error": None,
                "detail": R.detail.op("||")(func.jsonb_build_object("attempts", attempts + 1)),
                "updated_at": func.now(),
            },
            where=or_(
                and_(R.status == RunStatus.FAILED, attempts < 3),
                and_(R.status == RunStatus.RUNNING, R.updated_at < func.now() - timedelta(minutes=30)),
            ),
        )
        r = self._first(stmt.returning(R.id))
        return str(r["id"]) if r else None

    def claim_reconcile(self, run_id: str) -> bool:
        """Atomically move ``submitted`` → ``reconciling``."""
        R = LiveRun
        stmt = (
            update(R)
            .where(R.id == _uuid(run_id), R.status == RunStatus.SUBMITTED)
            .values(status=RunStatus.RECONCILING, updated_at=func.now())
            .returning(R.id)
        )
        return self._first(stmt) is not None

    def update_run(
        self,
        run_id: str,
        *,
        status: RunStatus,
        error: Optional[str] = None,
        equity: Optional[float] = None,
        detail: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Set status and merge ``detail``."""
        R = LiveRun
        values: Dict[str, Any] = {"status": status, "detail": _merge(R.detail, detail or {}), "updated_at": func.now()}
        if error is not None:
            values["error"] = error
        if equity is not None:
            values["equity"] = equity
        self._execute(update(R).where(R.id == _uuid(run_id)).values(**values))

    def get_run(self, run_id: str) -> Optional[Run]:
        """One run or ``None``."""
        r = self._first(select(LiveRun.__table__).where(LiveRun.id == _uuid(run_id)))
        return _run(r) if r else None

    def list_runs(self, *, book_id: Optional[str] = None, status: Optional[RunStatus] = None, limit: int = 30) -> List[Run]:
        """Newest first, optional filters."""
        R = LiveRun
        stmt = select(R.__table__).order_by(R.session_date.desc(), R.created_at.desc()).limit(limit)
        if book_id:
            stmt = stmt.where(R.book_id == _uuid(book_id))
        if status:
            stmt = stmt.where(R.status == status)
        return [_run(r) for r in self._execute(stmt)]

    # --- targets / orders ---------------------------------------------------------------

    def save_sleeve_targets(self, run_id: str, rows: Sequence[Mapping[str, Any]]) -> None:
        """Rows: ``sleeve_id, symbol, target_usd, target_shares, prev_shares``."""
        if not rows:
            return
        stmt = insert(LiveSleeveTarget)
        stmt = stmt.on_conflict_do_update(
            index_elements=[LiveSleeveTarget.run_id, LiveSleeveTarget.sleeve_id, LiveSleeveTarget.symbol],
            set_={c: stmt.excluded[c] for c in ("target_usd", "target_shares", "prev_shares")},
        )
        params = [
            {
                "run_id": _uuid(run_id),
                "sleeve_id": _uuid(r["sleeve_id"]),
                "symbol": r["symbol"],
                "target_usd": r["target_usd"],
                "target_shares": r["target_shares"],
                "prev_shares": r["prev_shares"],
            }
            for r in rows
        ]
        self._execute(stmt, params)

    def list_sleeve_targets(self, run_id: str) -> List[Dict[str, Any]]:
        """All sleeve target rows for a run."""
        T = LiveSleeveTarget
        stmt = (
            select(T.sleeve_id, T.symbol, T.target_usd, T.target_shares, T.prev_shares)
            .where(T.run_id == _uuid(run_id))
            .order_by(T.symbol)
        )
        return [dict(r, sleeve_id=str(r["sleeve_id"])) for r in self._execute(stmt)]

    def upsert_order(self, o: OrderRow) -> None:
        """Insert or update by ``client_order_id``."""
        O = LiveOrder
        stmt = insert(O).values(
            run_id=_uuid(o.run_id),
            client_order_id=o.client_order_id,
            symbol=o.symbol,
            side=o.side,
            qty=o.qty,
            alpaca_id=o.alpaca_id,
            status=o.status,
            filled_qty=o.filled_qty,
            filled_avg_price=o.filled_avg_price,
            error=o.error,
        )
        self._execute(
            stmt.on_conflict_do_update(
                index_elements=[O.client_order_id],
                set_={
                    "alpaca_id": func.coalesce(stmt.excluded.alpaca_id, O.alpaca_id),
                    **{c: stmt.excluded[c] for c in ("status", "filled_qty", "filled_avg_price", "error")},
                    "updated_at": func.now(),
                },
            )
        )

    def list_orders(self, run_id: str) -> List[OrderRow]:
        """Orders of a run."""
        return [
            _order(r)
            for r in self._execute(select(LiveOrder.__table__).where(LiveOrder.run_id == _uuid(run_id)).order_by(LiveOrder.symbol))
        ]

    # --- sleeve ledger ------------------------------------------------------------------

    def get_sleeve_positions(self, book_id: str) -> Dict[str, Dict[str, float]]:
        """``sleeve_id -> symbol -> shares`` for a book."""
        P = LiveSleevePosition
        stmt = (
            select(P.sleeve_id, P.symbol, P.shares)
            .join(LiveSleeve, LiveSleeve.id == P.sleeve_id)
            .where(LiveSleeve.book_id == _uuid(book_id))
        )
        out: Dict[str, Dict[str, float]] = {}
        for r in self._execute(stmt):
            out.setdefault(str(r["sleeve_id"]), {})[r["symbol"]] = float(r["shares"])
        return out

    def set_sleeve_positions(self, sleeve_id: str, shares: Mapping[str, float]) -> None:
        """Replace a sleeve's ledger (zero rows dropped)."""
        P, sid = LiveSleevePosition, _uuid(sleeve_id)
        rows = [{"sleeve_id": sid, "symbol": s, "shares": float(q)} for s, q in shares.items() if abs(float(q)) > 1e-9]
        with connect(self._dsn) as conn:
            conn.execute(delete(P).where(P.sleeve_id == sid))
            if rows:
                conn.execute(insert(P), rows)

    def save_snapshot(self, sleeve_id: str, session_date: date, market_value: float) -> None:
        """Upsert a sleeve's end-of-run market value."""
        N = LiveSleeveSnapshot
        stmt = insert(N).values(sleeve_id=_uuid(sleeve_id), session_date=session_date, market_value=market_value)
        self._execute(
            stmt.on_conflict_do_update(
                index_elements=[N.sleeve_id, N.session_date], set_={"market_value": stmt.excluded.market_value}
            )
        )

    def list_snapshots(self, book_id: str, limit: int = 120) -> List[Dict[str, Any]]:
        """Sleeve market-value history for a book."""
        N = LiveSleeveSnapshot
        stmt = (
            select(N.sleeve_id, N.session_date, N.market_value)
            .join(LiveSleeve, LiveSleeve.id == N.sleeve_id)
            .where(LiveSleeve.book_id == _uuid(book_id))
            .order_by(N.session_date.desc())
            .limit(limit)
        )
        return [dict(r, sleeve_id=str(r["sleeve_id"])) for r in self._execute(stmt)]
